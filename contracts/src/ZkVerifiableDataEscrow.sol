// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/token/ERC20/IERC20.sol";

/**
 * @title ZkVerifiableDataEscrow
 * @dev Zero-knowledge anonymous claim escrow for dshap Shapley payouts.
 *
 * Contributors prove membership in the committed Merkle tree without revealing
 * which dataset row or leaf they contributed. Uses a deterministic nullifier
 * (Poseidon(secret, datasetId)) to prevent double-claiming anonymously. The
 * recipient is committed INSIDE the leaf commitment
 * (Poseidon(secret, datasetId, shapleyBps, recipient)), so a proof cannot be
 * replayed to redirect payout to a different address.
 *
 * Recipient binding trades claim-time flexibility for MEV safety: the payout
 * address is fixed when the coordinator commits leaves, which is the standard
 * deposit-address model.
 *
 * Requires a deployed UltraPLONK / Groth16 verifier contract for the Noir
 * circuit defined in zk/src/main.nr.
 *
 * Public input layout (5 x bytes32):
 *   [0] datasetMerkleRoot
 *   [1] datasetId
 *   [2] nullifierHash
 *   [3] recipient (left-padded to bytes32)
 *   [4] shapleyBps (left-padded to bytes32)
 */
contract ZkVerifiableDataEscrow {
    IUltraVerifier public immutable verifier;
    IERC20 public immutable rewardToken;
    bytes32 public immutable datasetMerkleRoot;
    bytes32 public immutable datasetId;
    uint256 public immutable totalPool;
    uint256 public constant TOTAL_SHAPLEY_BPS = 10_000;

    /// Maps nullifierHash => already claimed (prevents double-spend anonymously)
    mapping(bytes32 => bool) public nullifierSpent;

    event AnonymousRewardClaimed(
        bytes32 indexed nullifierHash,
        address indexed recipient,
        uint256 payout,
        uint256 shapleyBps
    );

    /**
     * @dev Construct the ZK escrow.
     * @param _verifier    Address of the deployed Noir circuit verifier
     * @param _rewardToken ERC-20 reward token address
     * @param _merkleRoot  Committed dataset Merkle root (from dshap Rust engine)
     * @param _datasetId   Dataset identifier (bytes32)
     * @param _totalPool   Total tokens to distribute (smallest unit, e.g. wei)
     */
    constructor(
        address _verifier,
        address _rewardToken,
        bytes32 _merkleRoot,
        bytes32 _datasetId,
        uint256 _totalPool
    ) {
        require(_verifier != address(0), "verifier cannot be zero");
        require(_rewardToken != address(0), "token cannot be zero");
        require(_totalPool > 0, "pool must be positive");
        verifier = IUltraVerifier(_verifier);
        rewardToken = IERC20(_rewardToken);
        datasetMerkleRoot = _merkleRoot;
        datasetId = _datasetId;
        totalPool = _totalPool;
    }

    /**
     * @dev Claim a Shapley reward anonymously using a ZK proof.
     *
     * The proof attests to knowledge of a secret whose leaf commitment is inside
     * datasetMerkleRoot, without revealing which leaf. The nullifier prevents
     * double-claiming; the recipient binding prevents MEV front-running.
     *
     * @param zkProof      Encoded ZK proof (Groth16 / UltraPLONK calldata)
     * @param nullifierHash Poseidon(contributor_secret, datasetId)
     * @param recipient     Address that receives the payout
     * @param shapleyBps    Contributor's Shapley value in basis points
     */
    function claimAnonymous(
        bytes calldata zkProof,
        bytes32 nullifierHash,
        address recipient,
        uint256 shapleyBps
    ) external {
        require(
            !nullifierSpent[nullifierHash],
            "nullifier already spent"
        );
        require(
            shapleyBps > 0 && shapleyBps <= TOTAL_SHAPLEY_BPS,
            "invalid shapley bps"
        );
        require(recipient != address(0), "recipient cannot be zero");

        // Build public inputs matching Noir circuit signature (5 x bytes32)
        bytes32[] memory publicInputs = new bytes32[](5);
        publicInputs[0] = datasetMerkleRoot;
        publicInputs[1] = datasetId;
        publicInputs[2] = nullifierHash;
        publicInputs[3] = bytes32(uint256(uint160(recipient)));
        publicInputs[4] = bytes32(shapleyBps);

        require(verifier.verify(zkProof, publicInputs), "invalid ZK proof");

        nullifierSpent[nullifierHash] = true;

        // Hamilton apportionment: payout = totalPool × shapleyBps / 10000
        uint256 payout = (totalPool * shapleyBps) / TOTAL_SHAPLEY_BPS;
        require(payout > 0, "payout is zero");

        require(
            rewardToken.transfer(recipient, payout),
            "token transfer failed"
        );

        emit AnonymousRewardClaimed(nullifierHash, recipient, payout, shapleyBps);
    }

    /**
     * @dev Deposit reward tokens into escrow (callable by dataset owner).
     */
    function deposit(uint256 amount) external {
        require(amount > 0, "amount must be positive");
        require(
            rewardToken.transferFrom(msg.sender, address(this), amount),
            "token transfer failed"
        );
    }

    /**
     * @dev Compute the expected nullifier hash (off-chain helper).
     * This must match Poseidon(contributor_secret, datasetId) computed client-side.
     */
    function computeNullifier(
        bytes32 contributorSecretHash,
        bytes32 datasetIdParam
    ) public pure returns (bytes32) {
        // Note: Solidity does not have Poseidon natively. This is a placeholder;
        // the actual nullifier must be computed client-side (e.g., in Noir/Python)
        // and passed as public input. Solidity cannot verify Poseidon cheaply.
        return keccak256(abi.encodePacked(contributorSecretHash, datasetIdParam));
    }
}

/**
 * @title IUltraVerifier
 * @dev Interface for the Noir circuit verifier (Groth16 or UltraPLONK).
 */
interface IUltraVerifier {
    function verify(bytes calldata _proof, bytes32[] calldata _publicInputs)
        external
        view
        returns (bool);
}
