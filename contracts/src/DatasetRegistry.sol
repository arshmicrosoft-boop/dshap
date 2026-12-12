// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/**
 * @title DatasetRegistry
 * @notice Append-only registry of dataset roots with a bonded, two-step
 *         challenge window.
 *
 * @dev Lifecycle of a registration:
 *
 *    registerDataset{value: bond}(root, challengeDuration)
 *        -> state: Registered, challenge window open. Claims blocked.
 *    [challenge window elapses]
 *    finalizeDataset(datasetId)              (anyone)
 *        -> state: Finalized. Bond refunded to submitter. Claims allowed.
 *    challengeDataset(datasetId, reason)     (anyone, posts counter-bond)
 *        -> state: Challenged. Challenger's bond escrowed.
 *    resolveChallenge(datasetId, upheld)     (disputeResolver)
 *        -> upheld:   state Invalidated. Submitter's bond forfeited to challenger.
 *        -> rejected: state Finalized.   Challenger's bond forfeited to submitter.
 *    abandonChallenge(datasetId)             (challenger, after the deadline)
 *        -> state Finalized. Both bonds refunded, because no adjudication ever
 *           arrived. Without this the resolver's silence would lock both bonds
 *           and leave the dataset permanently unpayable.
 *
 * A root is payable **only** when `finalized && !invalidated && !challenged`.
 * Anything else returns false from `isValidDataset`, which is what the escrow
 * gates on.
 *
 * ## What this contract does and does not do
 *
 * - It collects a bonded challenge deposit (`minChallengeBond`) at registration
 *   and a matching counter-bond from any challenger. Bonds are skin in the game:
 *   refunded on finalization, forfeited to the prevailing party on dispute.
 * - Adjudication is delegated to a configurable `disputeResolver` (defaulting
 *   to the owner). This is *not* a fully decentralized dispute court; it is a
 *   timelock + two-party bond gate that prevents a single key from silently
 *   rugging submitters or challengers without an on-chain challenge record.
 * - Roots are immutable per registration. A corrected dataset must be registered
 *   as a new record.
 */
contract DatasetRegistry is Ownable, ReentrancyGuard {
    enum RecordState { Registered, Challenged, Finalized, Invalidated }

    struct DatasetRecord {
        bytes32 root;
        address submitter;
        uint256 registeredAt;
        uint256 challengeDeadline;
        uint256 bondAmount;
        RecordState state;
        address challenger;
        uint256 challengerBond;
    }

    uint256 public immutable minChallengeDuration;
    uint256 public immutable minChallengeBond;
    address public immutable disputeResolver;

    mapping(bytes32 => DatasetRecord) public datasets;
    mapping(bytes32 => mapping(address => bool)) private _rootSeenForSubmitter;

    event DatasetRegistered(
        bytes32 indexed datasetId,
        bytes32 indexed root,
        address indexed submitter,
        uint256 challengeDeadline,
        uint256 bondAmount
    );
    event DatasetChallenged(
        bytes32 indexed datasetId,
        address indexed challenger,
        bytes32 reason,
        uint256 challengeDeadline
    );
    event DatasetResolved(
        bytes32 indexed datasetId,
        address indexed resolver,
        bool indexed upheld
    );
    event DatasetFinalized(bytes32 indexed datasetId, address indexed finalizer);
    event ChallengeAbandoned(bytes32 indexed datasetId, address indexed challenger);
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
    error AlreadyChallenged();
    error ChallengeWindowClosed();
    error NotChallenged();
    error OnlyResolver();
    error NotChallenger();
    error ResolutionWindowActive();
    error TransferFailed();
    error ZeroAddress();

    constructor(
        uint256 _minChallengeDuration,
        uint256 _minChallengeBond,
        address initialOwner,
        address _disputeResolver
    ) Ownable(initialOwner) {
        if (initialOwner == address(0)) revert ZeroAddress();
        disputeResolver = _disputeResolver == address(0) ? owner() : _disputeResolver;
        if (disputeResolver == address(0)) revert ZeroAddress();
        minChallengeDuration = _minChallengeDuration;
        minChallengeBond = _minChallengeBond;
    }

    /**
     * @notice Register a dataset root, posting `msg.value` as a challenge bond.
     * @dev `datasetId` binds (root, submitter, timestamp). Roots are immutable
     *      per registration.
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
            state: RecordState.Registered,
            challenger: address(0),
            challengerBond: 0
        });
        _rootSeenForSubmitter[root][msg.sender] = true;

        emit DatasetRegistered(datasetId, root, msg.sender, deadline, msg.value);
    }

    /**
     * @notice Open a bonded challenge against a registration during its window.
     * @dev Posts a counter-bond equal to `minChallengeBond`. If no challenge is
     *      opened before the deadline, anyone may `finalizeDataset`. If a
     *      challenge is opened, only `disputeResolver` may `resolveChallenge`.
     */
    function challengeDataset(bytes32 datasetId, bytes32 reason)
        external payable nonReentrant
    {
        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.state != RecordState.Registered) revert AlreadyChallenged();
        if (block.timestamp > record.challengeDeadline) revert ChallengeWindowClosed();
        if (msg.value != minChallengeBond) revert InsufficientBond();

        record.state = RecordState.Challenged;
        record.challenger = msg.sender;
        record.challengerBond = msg.value;
        record.challengeDeadline = block.timestamp + minChallengeDuration;

        emit DatasetChallenged(datasetId, msg.sender, reason, record.challengeDeadline);
    }

    /**
     * @notice Finalize an unchallenged registration once its window has elapsed.
     * @dev Public good: callable by anyone. Refunds the submitter's bond.
     */
    function finalizeDataset(bytes32 datasetId) external nonReentrant {
        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.state != RecordState.Registered) revert AlreadyFinalized();
        if (block.timestamp < record.challengeDeadline) revert ChallengeWindowActive();

        record.state = RecordState.Finalized;
        emit DatasetFinalized(datasetId, msg.sender);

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
     * @notice Resolve an open challenge (disputeResolver only).
     * @param upheld If true, the challenge is upheld: the submitter's bond is
     *               forfeited to the challenger and the dataset is invalidated.
     *               If false, the challenge is rejected: the challenger's bond
     *               is forfeited to the submitter and the dataset is finalized.
     */
    function resolveChallenge(bytes32 datasetId, bool upheld)
        external nonReentrant
    {
        if (msg.sender != disputeResolver) revert OnlyResolver();

        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.state != RecordState.Challenged) revert NotChallenged();

        if (upheld) {
            record.state = RecordState.Invalidated;
            emit DatasetResolved(datasetId, msg.sender, true);

            // An invalidated root is no longer a duplicate: the submitter forfeited
            // the bond and the record is dead. Keeping the "seen" flag would ban the
            // root for that submitter forever, which also blocks a corrected
            // re-registration of the same content.
            delete _rootSeenForSubmitter[record.root][record.submitter];

            // Submitter's bond is forfeited to the challenger.
            uint256 submitterBond = record.bondAmount;
            if (submitterBond != 0) {
                record.bondAmount = 0;
                address challenger = record.challenger;
                (bool ok, ) = payable(challenger).call{value: submitterBond}("");
                if (!ok) revert TransferFailed();
                emit BondForfeited(datasetId, challenger, submitterBond);
            }

            // Challenger's own bond is refunded (they were right).
            uint256 challengerBond = record.challengerBond;
            if (challengerBond != 0) {
                record.challengerBond = 0;
                address challenger = record.challenger;
                (bool ok, ) = payable(challenger).call{value: challengerBond}("");
                if (!ok) revert TransferFailed();
            }
        } else {
            record.state = RecordState.Finalized;
            record.challengeDeadline = 0;
            emit DatasetResolved(datasetId, msg.sender, false);

            // Challenger's bond is forfeited to the submitter (they were wrong).
            uint256 challengerBond = record.challengerBond;
            if (challengerBond != 0) {
                record.challengerBond = 0;
                address submitter = record.submitter;
                (bool ok, ) = payable(submitter).call{value: challengerBond}("");
                if (!ok) revert TransferFailed();
                emit BondForfeited(datasetId, submitter, challengerBond);
            }

            // Submitter's own bond is refunded.
            uint256 submitterBond = record.bondAmount;
            if (submitterBond != 0) {
                record.bondAmount = 0;
                address submitter = record.submitter;
                (bool ok, ) = payable(submitter).call{value: submitterBond}("");
                if (!ok) revert TransferFailed();
                emit BondRefunded(datasetId, submitter, submitterBond);
            }
        }
    }

    /**
     * @notice Withdraw a challenge that the resolver never adjudicated.
     *
     * @dev `challengeDataset` re-uses `challengeDeadline` as the *resolution*
     *      deadline. If the resolver stays silent past it, this contract has no
     *      other way to release the funds: the submitter's bond and the
     *      challenger's counter-bond would both sit in the contract forever and
     *      the record would remain `Challenged`, which makes `isValidDataset`
     *      false and reverts every legitimate claim on that dataset.
     *
     *      Only the challenger may withdraw (the submitter must not be able to
     *      cancel a challenge against itself), and only after the deadline. Both
     *      bonds are refunded -- the outcome is neutral, because nobody
     *      adjudicated -- and the record returns to `Finalized`.
     *
     *      Griefing cost is unchanged: opening a challenge already costs
     *      `minChallengeBond` and already blocks claims for
     *      `minChallengeDuration`. Abandoning only returns what was posted.
     */
    function abandonChallenge(bytes32 datasetId) external nonReentrant {
        DatasetRecord storage record = datasets[datasetId];
        if (record.registeredAt == 0) revert DatasetNotFound();
        if (record.state != RecordState.Challenged) revert NotChallenged();
        if (msg.sender != record.challenger) revert NotChallenger();
        if (block.timestamp <= record.challengeDeadline) revert ResolutionWindowActive();

        record.state = RecordState.Finalized;
        record.challengeDeadline = 0;
        emit ChallengeAbandoned(datasetId, msg.sender);

        uint256 challengerBond = record.challengerBond;
        record.challengerBond = 0;
        uint256 submitterBond = record.bondAmount;
        record.bondAmount = 0;

        if (submitterBond != 0) {
            address submitter = record.submitter;
            (bool ok, ) = payable(submitter).call{value: submitterBond}("");
            if (!ok) revert TransferFailed();
            emit BondRefunded(datasetId, submitter, submitterBond);
        }
        if (challengerBond != 0) {
            address challenger = record.challenger;
            (bool ok, ) = payable(challenger).call{value: challengerBond}("");
            if (!ok) revert TransferFailed();
            emit BondRefunded(datasetId, challenger, challengerBond);
        }
    }

    /**
     * @notice Gate used by `VerifiableDataEscrow.claim`.
     * @return True iff the record exists, is finalized, is not invalidated, is
     *         not under an active challenge, and its committed root matches
     *         `expectedRoot`.
     */
    function isValidDataset(
        bytes32 datasetId,
        bytes32 expectedRoot
    ) public view returns (bool) {
        DatasetRecord storage record = datasets[datasetId];
        return
            record.state == RecordState.Finalized &&
            record.root == expectedRoot;
    }

    /**
     * @notice Administrative accessor for the dispute resolver.
     */
    function getDisputeResolver() external view returns (address) {
        return disputeResolver;
    }
}
