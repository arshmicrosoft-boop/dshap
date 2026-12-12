// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {SafeERC20} from "@openzeppelin/contracts/token/ERC20/utils/SafeERC20.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";
import {IUltraVerifier} from "./IUltraVerifier.sol";

/**
 * @title AnonymousClaimEscrow
 * @notice Anonymous-claim escrow: contributors prove membership in the
 *         committed tree without revealing which leaf they own.
 *
 * @dev Separate from `VerifiableDataEscrow` on purpose. The payout escrow pays
 *      a *named* leaf (the tree proves `account`); this one proves
 *      *non-disclosure* — the nullifier proves "some leaf I own, once", and the
 *      recipient is committed inside the leaf so a proof cannot be replayed to
 *      redirect someone else's payout.
 *
 *      Nullifier: Poseidon(secret, datasetId), computed client-side.
 *      Requires a deployed verifier for `zk/src/main.nr`.
 *
 *      Public input layout (5 x bytes32):
 *        [0] datasetMerkleRoot
 *        [1] datasetId
 *        [2] nullifierHash
 *        [3] recipient (left-padded)
 *        [4] shapleyBps (left-padded)
 *
 * ## Status: prototype, not a substitute for the named-claim escrow
 *
 * This contract has **no** dataset-registry gate, no expiry, and no sweep: it
 * is a proof-of-concept for the anonymous path and the circuit in `zk/` has not
 * been audited. Do not treat it as production settlement. It is preserved (and
 * now tested against a mock verifier) so the documented nullifier design is
 * not silently deleted in favour of the proof-gated subclass.
 *
 * Funding is capped at `totalPool`: `deposit()` refuses anything above the
 * remaining budget, because payouts are computed from the immutable `totalPool`
 * and this contract has no sweep, so a donation above it could never leave and
 * would be locked permanently. Rounding dust from
 * `totalPool * bps / TOTAL_SHAPLEY_BPS` (at most a few wei per claim) stays in
 * the contract by design.
 *
 * What *was* fixed here relative to the first draft:
 *  - `SafeERC20` instead of raw `transfer` (USDT/BNB return `void`).
 *  - `nonReentrant` on every state-changing entry point.
 *  - An aggregate `totalClaimedBps` cap, so even a buggy or malicious verifier
 *    cannot pay out more than `totalPool`.
 *  - Removed `computeNullifier`, which returned `keccak256(...)` under a name
 *    that promised Poseidon. Any client that trusted it would compute a
 *    nullifier the circuit does not recognise.
 */
contract AnonymousClaimEscrow is ReentrancyGuard {
    using SafeERC20 for IERC20;

    uint256 public constant TOTAL_SHAPLEY_BPS = 10_000;

    IUltraVerifier public immutable verifier;
    IERC20 public immutable rewardToken;
    bytes32 public immutable datasetMerkleRoot;
    bytes32 public immutable datasetId;
    uint256 public immutable totalPool;

    /// @notice Sum of `shapleyBps` across all successful anonymous claims.
    uint256 public totalClaimedBps;

    /// @notice Sum of every `deposit()`, so funding cannot exceed `totalPool`.
    uint256 public totalDeposited;

    /// @notice nullifierHash => spent. Prevents anonymous double-claiming.
    mapping(bytes32 => bool) public nullifierSpent;

    event AnonymousRewardClaimed(
        bytes32 indexed nullifierHash,
        address indexed recipient,
        uint256 payout,
        uint256 shapleyBps
    );
    event Deposited(address indexed from, uint256 amount);

    error AlreadySpent();
    error InvalidShapleyBps();
    error ZeroAddress();
    error ZeroPool();
    error InvalidProof();
    error ExceedsTotalBps();
    error ZeroPayout();
    error ExceedsTotalPool(uint256 requested, uint256 remaining);

    constructor(
        address _verifier,
        address _rewardToken,
        bytes32 _merkleRoot,
        bytes32 _datasetId,
        uint256 _totalPool
    ) {
        if (_verifier == address(0) || _rewardToken == address(0)) revert ZeroAddress();
        if (_totalPool == 0) revert ZeroPool();
        verifier = IUltraVerifier(_verifier);
        rewardToken = IERC20(_rewardToken);
        datasetMerkleRoot = _merkleRoot;
        datasetId = _datasetId;
        totalPool = _totalPool;
    }

    /**
     * @notice Claim a payout anonymously.
     * @param zkProof       Encoded proof for the Noir circuit.
     * @param nullifierHash Poseidon(secret, datasetId), computed client-side.
     * @param recipient     Payout address; must equal the leaf's committed recipient.
     * @param shapleyBps    Contributor's Shapley value in basis points.
     */
    function claimAnonymous(
        bytes calldata zkProof,
        bytes32 nullifierHash,
        address recipient,
        uint256 shapleyBps
    ) external nonReentrant {
        if (nullifierSpent[nullifierHash]) revert AlreadySpent();
        if (shapleyBps == 0 || shapleyBps > TOTAL_SHAPLEY_BPS) revert InvalidShapleyBps();
        if (recipient == address(0)) revert ZeroAddress();

        bytes32[] memory publicInputs = new bytes32[](5);
        publicInputs[0] = datasetMerkleRoot;
        publicInputs[1] = datasetId;
        publicInputs[2] = nullifierHash;
        publicInputs[3] = bytes32(uint256(uint160(recipient)));
        publicInputs[4] = bytes32(shapleyBps);

        if (!verifier.verify(zkProof, publicInputs)) revert InvalidProof();

        // CEI: mark the nullifier and account for the bps before any transfer.
        nullifierSpent[nullifierHash] = true;
        totalClaimedBps += shapleyBps;
        if (totalClaimedBps > TOTAL_SHAPLEY_BPS) revert ExceedsTotalBps();

        uint256 payout = (totalPool * shapleyBps) / TOTAL_SHAPLEY_BPS;
        if (payout == 0) revert ZeroPayout();

        rewardToken.safeTransfer(recipient, payout);
        emit AnonymousRewardClaimed(nullifierHash, recipient, payout, shapleyBps);
    }

    /// @notice Fund the escrow. Anyone may donate, up to the immutable budget.
    /// @dev Deposits beyond `totalPool` are rejected rather than accepted and
    ///      stranded: payouts are `totalPool * bps / 10000`, so tokens above the
    ///      budget could never be claimed and this contract has no sweep.
    function deposit(uint256 amount) external nonReentrant {
        if (amount == 0) revert ZeroPool();
        uint256 remaining = totalPool - totalDeposited;
        if (amount > remaining) revert ExceedsTotalPool(amount, remaining);
        totalDeposited += amount;
        rewardToken.safeTransferFrom(msg.sender, address(this), amount);
        emit Deposited(msg.sender, amount);
    }
}
