// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import "@openzeppelin/contracts/token/ERC20/IERC20.sol";

/**
 * @title VerifiableDataEscrow
 * @dev On-chain settlement for Data Shapley payouts.
 *
 * The Rust engine computes Shapley values off-chain and commits a Merkle root
 * where each leaf is:
 *   leaf = keccak256(abi.encode(contributor, datasetId, cumulativeShapleyBps))
 *
 * Contributors claim rewards by presenting a Merkle inclusion proof. The
 * contract verifies the proof against the committed root and pays out
 * proportionally from the escrowed token pool.
 *
 * The Merkle root is immutable after construction: any change to the valuation
 * requires a new escrow contract. This guarantees that payouts cannot be
 * altered after commitment.
 */
contract VerifiableDataEscrow {
    bytes32 public immutable datasetMerkleRoot;
    bytes32 public immutable datasetId;
    IERC20 public immutable rewardToken;
    uint256 public immutable totalPool;
    uint256 public immutable totalShapleyBps;
    /// @dev Deployer, authorized to sweep unclaimed rewards.
    address public immutable owner;

    mapping(address => bool) public hasClaimed;

    event RewardClaimed(address indexed contributor, uint256 amount, uint256 shapleyBps);
    event Deposit(address indexed from, uint256 amount);
    event Withdraw(address indexed to, uint256 amount);

    /**
     * @dev Construct the escrow with a committed Merkle root.
     * @param _root          Merkle root of Shapley commitments (from Rust engine)
     * @param _datasetId     Identifier for the dataset being valued
     * @param _token         ERC20 reward token
     * @param _totalPool     Total token amount deposited for distribution
     * @param _totalShapleyBps Sum of all Shapley basis points (must equal 10000)
     */
    constructor(
        bytes32 _root,
        bytes32 _datasetId,
        address _token,
        uint256 _totalPool,
        uint256 _totalShapleyBps
    ) {
        require(_totalPool > 0, "pool must be positive");
        require(_totalShapleyBps > 0, "total Shapley bps must be positive");
        datasetMerkleRoot = _root;
        datasetId = _datasetId;
        rewardToken = IERC20(_token);
        totalPool = _totalPool;
        totalShapleyBps = _totalShapleyBps;
        owner = msg.sender;
    }

    /**
     * @dev Deposit reward tokens into the escrow. Callable by the dataset owner.
     */
    function deposit(uint256 amount) external {
        require(amount > 0, "amount must be positive");
        require(
            rewardToken.transferFrom(msg.sender, address(this), amount),
            "token transfer failed"
        );
        emit Deposit(msg.sender, amount);
    }

    /**
     * @dev Claim a proportional reward using a Merkle inclusion proof.
     * @param proof          Merkle inclusion proof for the contributor's leaf
     * @param contributor    The contributor's address
     * @param datasetIdParam Dataset identifier (must match constructor)
     * @param shapleyBps     Contributor's Shapley value in basis points
     */
    function claim(
        bytes32[] calldata proof,
        address contributor,
        bytes32 datasetIdParam,
        uint256 shapleyBps
    ) external {
        require(!hasClaimed[contributor], "already claimed");
        require(shapleyBps > 0, "shapley bps must be positive");
        require(shapleyBps <= totalShapleyBps, "shapley bps exceeds total");
        require(datasetIdParam == datasetId, "dataset id mismatch");

        // Leaf: keccak256(abi.encode(contributor, datasetId, shapleyBps))
        bytes32 leaf = keccak256(
            abi.encode(contributor, datasetIdParam, shapleyBps)
        );

        require(
            MerkleProof.verify(proof, datasetMerkleRoot, leaf),
            "invalid merkle proof"
        );

        hasClaimed[contributor] = true;

        // Payout = totalPool * shapleyBps / totalShapleyBps
        uint256 payout = (totalPool * shapleyBps) / totalShapleyBps;
        require(payout > 0, "payout is zero");

        require(
            rewardToken.transfer(contributor, payout),
            "token transfer failed"
        );

        emit RewardClaimed(contributor, payout, shapleyBps);
    }

    /**
     * @dev Withdraw unclaimed tokens. Restricted to the deployer so escrowed
     * rewards cannot be drained by an arbitrary caller.
     */
    function withdrawUnclaimed() external {
        require(msg.sender == owner, "not owner");
        uint256 balance = rewardToken.balanceOf(address(this));
        require(balance > 0, "nothing to withdraw");
        require(
            rewardToken.transfer(msg.sender, balance),
            "token transfer failed"
        );
        emit Withdraw(msg.sender, balance);
    }

    /**
     * @dev Compute the expected leaf hash for a contributor (off-chain helper).
     */
    function computeLeaf(
        address contributor,
        bytes32 datasetIdParam,
        uint256 shapleyBps
    ) public pure returns (bytes32) {
        return keccak256(abi.encode(contributor, datasetIdParam, shapleyBps));
    }
}
