// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Script} from "forge-std/Script.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";
import {VerifiableDataEscrow} from "../src/VerifiableDataEscrow.sol";
import {AnonymousClaimEscrow} from "../src/AnonymousClaimEscrow.sol";
import {MockERC20} from "../test/mocks/MockERC20.sol";
import {IUltraVerifier} from "../src/IUltraVerifier.sol";

/**
 * @title DeployArbitrumSepolia
 * @dev Deterministic deployment script for `dshap` on Arbitrum Sepolia (chain ID 421614).
 *
 * Deploys the full settlement pipeline:
 *   1. `DatasetRegistry` — bonded challenge window, time-boxed finalization
 *   2. `MockERC20` — test reward token (18 decimals)
 *   3. `VerifiableDataEscrow` — named-claim Merkle escrow
 *   4. `AnonymousClaimEscrow` — Poseidon-nullifier anonymous-claim escrow
 *
 * All constructor parameters are read from environment variables with
 * production-calibrated defaults for Arbitrum Sepolia.
 *
 * Usage:
 *   PRIVATE_KEY=0x... \
 *   ARBISCAN_API_KEY=0x... \
 *   forge script script/DeployArbitrumSepolia.s.sol:DeployArbitrumSepolia \
 *     --rpc-url https://sepolia-rollup.arbitrum.io/rpc \
 *     --broadcast --verify -vvv
 *
 * Environment variables:
 *   PRIVATE_KEY             Deployer private key (required)
 *   MIN_CHALLENGE_DURATION  Challenge window in seconds (default: 1 day)
 *   MIN_CHALLENGE_BOND      Challenge bond in wei (default: 0.01 ETH)
 *   TOKEN_NAME              Reward token name (default: "dshap Reward")
 *   TOKEN_SYMBOL            Reward token symbol (default: "DSHAP")
 *   TOTAL_SUPPLY            Initial token supply (default: 10_000_000 tokens)
 *   VERIFIER_ADDRESS        IUltraVerifier address for ZK gates (optional)
 *   EXPIRY_OFFSET_SECONDS   Seconds from now for escrow expiry (default: 30 days)
 *   GRACE_PERIOD_SECONDS    Seconds after expiry before sweep (default: 3 days)
 */
contract DeployArbitrumSepolia is Script {
    // Production-calibrated defaults for Arbitrum Sepolia.
    uint256 internal constant DEFAULT_MIN_CHALLENGE_DURATION = 1 days;
    uint256 internal constant DEFAULT_MIN_CHALLENGE_BOND = 0.01 ether;
    string internal constant DEFAULT_TOKEN_NAME = "dshap Reward";
    string internal constant DEFAULT_TOKEN_SYMBOL = "DSHAP";
    uint256 internal constant DEFAULT_TOKEN_SUPPLY = 10_000_000 * 1e18;
    uint256 internal constant DEFAULT_EXPIRY_OFFSET = 30 days;
    uint256 internal constant DEFAULT_GRACE_PERIOD = 3 days;

    function run() external {
        // --- Configuration ---------------------------------------------------
        uint256 deployerPrivateKey = vm.envUint("PRIVATE_KEY");
        if (deployerPrivateKey == 0) {
            revert("PRIVATE_KEY environment variable is required");
        }

        address deployer = vm.addr(deployerPrivateKey);

        uint256 minChallengeDuration =
            vm.envOr("MIN_CHALLENGE_DURATION", DEFAULT_MIN_CHALLENGE_DURATION);
        uint256 minChallengeBond =
            vm.envOr("MIN_CHALLENGE_BOND", DEFAULT_MIN_CHALLENGE_BOND);

        string memory tokenName = vm.envString("TOKEN_NAME");
        if (bytes(tokenName).length == 0) {
            tokenName = DEFAULT_TOKEN_NAME;
        }
        string memory tokenSymbol = vm.envString("TOKEN_SYMBOL");
        if (bytes(tokenSymbol).length == 0) {
            tokenSymbol = DEFAULT_TOKEN_SYMBOL;
        }
        uint256 tokenSupply =
            vm.envOr("TOTAL_SUPPLY", DEFAULT_TOKEN_SUPPLY);
        address verifier = vm.envOr("VERIFIER_ADDRESS", address(0));
        uint256 expiryOffset =
            vm.envOr("EXPIRY_OFFSET_SECONDS", DEFAULT_EXPIRY_OFFSET);
        uint256 gracePeriod =
            vm.envOr("GRACE_PERIOD_SECONDS", DEFAULT_GRACE_PERIOD);

        // --- Deploy ----------------------------------------------------------
        vm.startBroadcast(deployerPrivateKey);

        // 1. DatasetRegistry — bonded challenge window
        DatasetRegistry registry = new DatasetRegistry(
            minChallengeDuration,
            minChallengeBond,
            deployer,
            deployer // disputeResolver defaults to deployer
        );

        // 2. MockERC20 — test reward token
        MockERC20 token = new MockERC20(tokenName, tokenSymbol, 18);

        // Mint initial liquidity to deployer
        token.mint(deployer, tokenSupply);

        // 3. VerifiableDataEscrow — named-claim Merkle escrow
        // Constructor args are filled at settlement time by the Python orchestrator;
        // here we deploy a reference template. The orchestrator deploys the
        // per-dataset escrow with the committed payout root and budget.
        VerifiableDataEscrow escrowTemplate = new VerifiableDataEscrow(
            address(registry),
            bytes32(0),   // datasetId — set per dataset by orchestrator
            bytes32(0),   // datasetRoot — set per dataset by orchestrator
            bytes32(0),   // payoutRoot — set per dataset by orchestrator
            address(token),
            0,            // totalBudget — set per dataset by orchestrator
            0,            // expiryTimestamp — set per dataset by orchestrator
            0,            // gracePeriod — set per dataset by orchestrator
            deployer      // depositor
        );

        // 4. AnonymousClaimEscrow — Poseidon-nullifier anonymous-claim escrow
        AnonymousClaimEscrow anonymousEscrow = new AnonymousClaimEscrow(
            verifier,     // may be address(0) if no verifier deployed yet
            address(token),
            bytes32(0),   // datasetMerkleRoot — set per dataset by orchestrator
            bytes32(0),   // datasetId — set per dataset by orchestrator
            0             // totalPool — set per dataset by orchestrator
        );

        vm.stopBroadcast();
    }
}
