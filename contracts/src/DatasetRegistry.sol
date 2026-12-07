// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/**
 * @title DatasetRegistry
 * @notice Append-only registry of dataset roots with a bonded, time-boxed
 *         challenge window.
 *
 * @dev Lifecycle of a registration:
 *
 *    registerDataset{value: bond}(root, challengeDuration)
 *        -> state: registered, NOT finalized. Claims are blocked.
 *    [challenge window elapses with no invalidation]
 *    finalizeDataset(datasetId)
 *        -> state: finalized. Bond refunded to the submitter. Claims allowed.
 *    invalidateDataset(datasetId, recipient)          (owner only)
 *        -> state: invalidated. Bond forfeited. Claims blocked permanently.
 *
 *   A root is payable **only** when `finalized && !invalidated`. Anything else
 *   returns false from `isValidDataset`, which is what the escrow gates on.
 *
 * ## What this contract does and does not do
 *
 * - It does collect a bonded challenge deposit (`minChallengeBond`) and does
 *   enforce a minimum dispute window (`minChallengeDuration`). The bond is
 *   refunded on finalization and forfeited on invalidation, so a spammer pays a
 *   real cost per abandoned registration.
 * - Adjudication is **centralized**: `invalidateDataset` is `onlyOwner`. This
 *   contract is *not* a decentralized dispute court and the docs must not imply
 *   that it is. It is a timelock + skin-in-the-game gate that makes the cheap
 *   attacks (register-and-run, front-run a settlement) uneconomic and leaves
 *   the expensive attack (a malicious owner) visible and attributable.
 * - Roots are immutable per registration. There is no `updateRoot`: a mutable
 *   root would let one key silently change what an already-funded escrow pays
 *   out against. A corrected dataset must be registered as a new record.
 */
contract DatasetRegistry is Ownable, ReentrancyGuard {
    struct DatasetRecord {
        bytes32 root;
        address submitter;
        uint256 registeredAt;
        uint256 challengeDeadline;
        uint256 bondAmount;
        bool invalidated;
        bool finalized;
    }

    /// @notice Minimum challenge window a submitter must offer. Immutable.
    uint256 public immutable minChallengeDuration;
    /// @notice Minimum ETH bond required to register. Immutable.
    uint256 public immutable minChallengeBond;

    mapping(bytes32 => DatasetRecord) public datasets;

    /// @dev Blocks re-registering the exact same (root, submitter) pair. Without
    ///      this a submitter could register a root, wait out the window, take
    ///      the bond refund, and repeat forever at gas cost only — unbounded
    ///      registry growth and an unbounded pile of "valid" ids for one root.
    mapping(bytes32 => mapping(address => bool)) private _rootSeenForSubmitter;

    event DatasetRegistered(
        bytes32 indexed datasetId,
        bytes32 indexed root,
        address indexed submitter,
        uint256 challengeDeadline,
        uint256 bondAmount
    );
    event DatasetFinalized(bytes32 indexed datasetId, address indexed finalizer);
    event DatasetInvalidated(
        bytes32 indexed datasetId,
        address indexed resolver,
        address indexed bondRecipient
    );
    event BondRefunded(bytes32 indexed datasetId, address indexed submitter, uint256 amount);
    event BondForfeited(bytes32 indexed datasetId, address indexed recipient, uint256 amount);

    error InvalidRoot();
    error ChallengeDurationTooShort();
    error InsufficientBond();
    error DatasetAlreadyExists();
    error DatasetNotFound();
    error ChallengeWindowActive();
    error AlreadyFinalized();
    error AlreadyInvalidated();
    error TransferFailed();
    error ZeroAddress();

    constructor(
        uint256 _minChallengeDuration,
        uint256 _minChallengeBond,
        address initialOwner
    ) Ownable(initialOwner) {
        if (initialOwner == address(0)) revert ZeroAddress();
        minChallengeDuration = _minChallengeDuration;
        minChallengeBond = _minChallengeBond;
    }

    /**
     * @notice Register a dataset root, posting `msg.value` as a challenge bond.
     * @param root               Keccak payout root produced by the Rust bridge.
     * @param challengeDuration  Seconds the root must survive before it can be
     *                           finalized. Must be >= `minChallengeDuration`.
     * @return datasetId         Identifier to pass to `VerifiableDataEscrow`.
     *
     * @dev `datasetId` binds (root, submitter, timestamp), so two parties
     *      claiming the same root get distinct ids and neither can squat the
     *      other's settlement. The escrow also pins `root`, so an unrelated
     *      registration of the same bytes cannot redirect this escrow's funds.
     */
    function registerDataset(
        bytes32 root,
        uint256 challengeDuration
    ) external payable nonReentrant returns (bytes32 datasetId) {
        if (root == bytes32(0)) revert InvalidRoot();
        if (challengeDuration < minChallengeDuration) revert ChallengeDurationTooShort();
        if (msg.value < minChallengeBond) revert InsufficientBond();
        if (_rootSeenForSubmitter[root][msg.sender]) revert DatasetAlreadyExists();

        datasetId = keccak256(abi.encodePacked(root, msg.sender, block.timestamp));
        if (datasets[datasetId].registeredAt != 0) revert DatasetAlreadyExists();

        uint256 deadline = block.timestamp + challengeDuration;

        datasets[datasetId] = DatasetRecord({
            root: root,
            submitter: msg.sender,
            registeredAt: block.timestamp,
            challengeDeadline: deadline,
            bondAmount: msg.value,
            invalidated: false,
            finalized: false
        });
        _rootSeenForSubmitter[root][msg.sender] = true;

        emit DatasetRegistered(datasetId, root, msg.sender, deadline, msg.value);
    }

    /**
     * @notice Finalize a registration once its challenge window has elapsed
     *         without an upheld dispute. Refunds the bond. Callable by anyone:
     *         finalization is a public good, not a privilege, so a settlement
     *         never depends on the submitter being online.
     */
    function finalizeDataset(bytes32 datasetId) external nonReentrant {
        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.invalidated) revert AlreadyInvalidated();
        if (record.finalized) revert AlreadyFinalized();
        if (block.timestamp < record.challengeDeadline) revert ChallengeWindowActive();

        record.finalized = true;
        emit DatasetFinalized(datasetId, msg.sender);

        // CEI: state is already final before the external call.
        uint256 bond = record.bondAmount;
        if (bond != 0) {
            record.bondAmount = 0;
            address submitter = record.submitter;
            (bool ok, ) = payable(submitter).call{value: bond}("");
            if (!ok) revert TransferFailed();
            emit BondRefunded(datasetId, submitter, bond);
        }
    }

    /**
     * @notice Invalidate a fraudulent registration and forfeit its bond.
     * @dev Owner-only adjudication. Also works on an already-finalized record:
     *      fraud discovered after payout must be able to stop further claims.
     *      `bondRecipient == address(0)` sends the forfeited bond to `owner()`.
     */
    function invalidateDataset(
        bytes32 datasetId,
        address bondRecipient
    ) external onlyOwner nonReentrant {
        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.invalidated) revert AlreadyInvalidated();

        record.invalidated = true;

        address recipient = bondRecipient == address(0) ? owner() : bondRecipient;
        emit DatasetInvalidated(datasetId, msg.sender, recipient);

        uint256 bond = record.bondAmount;
        if (bond != 0) {
            record.bondAmount = 0;
            (bool ok, ) = payable(recipient).call{value: bond}("");
            if (!ok) revert TransferFailed();
            emit BondForfeited(datasetId, recipient, bond);
        }
    }

    /**
     * @notice Gate used by `VerifiableDataEscrow.claim`.
     * @return True iff the record exists, is finalized, is not invalidated, and
     *         its committed root matches `expectedRoot`.
     */
    function isValidDataset(
        bytes32 datasetId,
        bytes32 expectedRoot
    ) public view returns (bool) {
        DatasetRecord storage record = datasets[datasetId];
        return
            record.registeredAt != 0 &&
            record.finalized &&
            !record.invalidated &&
            record.root == expectedRoot;
    }
}
