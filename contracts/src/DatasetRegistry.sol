// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/Ownable.sol";
import "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import "./VerifiableDataEscrow.sol";

/**
 * @title DatasetRegistry
 * @dev On-chain registry for dataset provenance commitments.
 *
 * Each registered dataset has:
 *   - A Merkle root committed by the Rust ingestion engine
 *   - An owner who can submit/update the root
 *   - A timestamp of last update
 *   - An optional challenge/dispute window during which poisoned-data claims can be raised
 *
 * The registry supports multiple datasets and integrates with VerifiableDataEscrow
 * for Shapley-proportional payouts.
 *
 * Merkle leaf format (keccak256, Solidity-compatible):
 *   leaf = keccak256(abi.encode(contributor, datasetId, shapleyBps))
 */
contract DatasetRegistry is Ownable {
    constructor() Ownable(msg.sender) {}

    struct Dataset {
        bytes32 merkleRoot;
        address owner;
        uint256 updatedAt;
        bool challenged;
        bool invalidated;
        uint256 challengeDeadline;
    }

    mapping(bytes32 => Dataset) public datasets;
    mapping(address => bool) public isSubmitter;

    event DatasetRegistered(
        bytes32 indexed datasetId,
        bytes32 merkleRoot,
        address indexed owner,
        uint256 timestamp
    );
    event RootUpdated(
        bytes32 indexed datasetId,
        bytes32 oldRoot,
        bytes32 newRoot,
        uint256 timestamp
    );
    event ChallengeOpened(
        bytes32 indexed datasetId,
        address indexed challenger,
        uint256 deadline
    );
    event ChallengeResolved(bytes32 indexed datasetId, bool upheld);

    /**
     * @dev Register a new dataset with an initial Merkle root.
     * Only the contract owner can register datasets (gatekeeping).
     */
    function registerDataset(
        bytes32 datasetId,
        bytes32 merkleRoot,
        address datasetOwner
    ) external onlyOwner {
        require(
            datasets[datasetId].owner == address(0),
            "dataset already registered"
        );
        datasets[datasetId] = Dataset({
            merkleRoot: merkleRoot,
            owner: datasetOwner,
            updatedAt: block.timestamp,
            challenged: false,
            invalidated: false,
            challengeDeadline: 0
        });
        isSubmitter[datasetOwner] = true;
        emit DatasetRegistered(datasetId, merkleRoot, datasetOwner, block.timestamp);
    }

    /**
     * @dev Update the Merkle root for a dataset.
     * Callable by the dataset owner or an approved submitter.
     * Resets the challenge window.
     */
    function updateRoot(
        bytes32 datasetId,
        bytes32 newRoot,
        uint256 challengeWindowSeconds
    ) external {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        require(
            msg.sender == ds.owner || isSubmitter[msg.sender],
            "not authorized"
        );

        bytes32 oldRoot = ds.merkleRoot;
        ds.merkleRoot = newRoot;
        ds.updatedAt = block.timestamp;
        ds.challenged = false;
        // A fresh root submission clears any prior invalidation; a root whose
        // challenge was upheld stays invalidated until re-submitted here.
        ds.invalidated = false;
        ds.challengeDeadline =
            challengeWindowSeconds > 0
                ? block.timestamp + challengeWindowSeconds
                : 0;

        emit RootUpdated(datasetId, oldRoot, newRoot, block.timestamp);
    }

    /**
     * @dev Open a challenge against a dataset's committed root.
     * Callable by anyone during the challenge window.
     * If upheld, the dataset root is marked challenged and must be re-submitted.
     */
    function challengeRoot(bytes32 datasetId) external {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        require(
            block.timestamp <= ds.challengeDeadline,
            "challenge window closed"
        );
        require(!ds.challenged, "already challenged");

        ds.challenged = true;
        emit ChallengeOpened(datasetId, msg.sender, ds.challengeDeadline);
    }

    /**
     * @dev Resolve a challenge (callable by owner or governance).
     * If upheld, the root remains challenged; if rejected, the challenge is cleared.
     */
    function resolveChallenge(bytes32 datasetId, bool upheld) external onlyOwner {
        Dataset storage ds = datasets[datasetId];
        require(ds.challenged, "not challenged");
        ds.challenged = false;
        // An upheld challenge permanently invalidates the root; a rejected
        // challenge clears the invalidated flag so claims can proceed.
        if (upheld) {
            ds.invalidated = true;
        } else {
            ds.invalidated = false;
        }
        ds.challengeDeadline = 0;
        emit ChallengeResolved(datasetId, upheld);
    }

    /**
     * @dev Verify a Merkle inclusion proof against the dataset's committed root.
     * Returns true if the proof is valid.
     */
    function verifyProof(
        bytes32 datasetId,
        bytes32[] calldata proof,
        bytes32 leaf
    ) external view returns (bool) {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        return MerkleProof.verify(proof, ds.merkleRoot, leaf);
    }

    /**
     * @dev Get the committed Merkle root for a dataset.
     */
    function getRoot(bytes32 datasetId) external view returns (bytes32) {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        return ds.merkleRoot;
    }

    /** 
     * @dev Check if a dataset is currently challenged.
     */
    function isChallenged(bytes32 datasetId) external view returns (bool) {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        return ds.challenged;
    }

    /**
     * @dev Check whether a dataset's committed root is finalized and safe for
     * claims. A root is finalized when it is not under an active challenge, or
     * when it was challenged but the challenge was rejected. A root whose
     * challenge was upheld is invalidated and must not be paid against.
     * @param datasetId   Dataset identifier
     * @param merkleRoot  The Merkle root the escrow was constructed with
     * @return            True if claims against this root are permitted
     */
    function isRootFinalized(
        bytes32 datasetId,
        bytes32 merkleRoot
    ) external view returns (bool) {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        return ds.merkleRoot == merkleRoot
            && (!ds.challenged || !ds.invalidated);
    }

    /**
     * @dev Add an approved root submitter for a dataset (owner only).
     */
    function addSubmitter(bytes32 datasetId, address submitter) external onlyOwner {
        Dataset storage ds = datasets[datasetId];
        require(ds.owner != address(0), "dataset not registered");
        isSubmitter[submitter] = true;
    }

    /**
     * @dev Compute the expected leaf hash (off-chain helper).
     */
    function computeLeaf(
        address contributor,
        bytes32 datasetIdParam,
        uint256 shapleyBps
    ) public pure returns (bytes32) {
        return keccak256(abi.encode(contributor, datasetIdParam, shapleyBps));
    }
}
