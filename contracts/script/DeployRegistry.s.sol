// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Script} from "forge-std/Script.sol";
import "forge-std/console2.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";

/**
 * @title DeployRegistry
 * @dev Deploys `DatasetRegistry` on any EVM chain.
 *
 * Usage:
 *   PRIVATE_KEY=0x... \
 *   MIN_CHALLENGE_DURATION=86400 \
 *   MIN_CHALLENGE_BOND=10000000000000000 \
 *   forge script script/DeployRegistry.s.sol:DeployRegistry \
 *     --rpc-url $RPC_URL --broadcast
 *
 * `MIN_CHALLENGE_DURATION` is seconds, `MIN_CHALLENGE_BOND` is wei. Both are
 * immutable once deployed: they define how long a root must sit exposed before
 * it can be paid against, and what a spammer pays to register one. Changing
 * them requires a new registry, which is deliberate — a mutable bond floor is a
 * mutable security parameter.
 */
contract DeployRegistry is Script {
    function run() external returns (DatasetRegistry registry) {
        uint256 deployerPrivateKey = vm.envUint("PRIVATE_KEY");
        uint256 minChallengeDuration = vm.envOr("MIN_CHALLENGE_DURATION", uint256(1 days));
        uint256 minChallengeBond = vm.envOr("MIN_CHALLENGE_BOND", uint256(0.01 ether));

        address deployer = vm.addr(deployerPrivateKey);

        vm.startBroadcast(deployerPrivateKey);
        registry = new DatasetRegistry(minChallengeDuration, minChallengeBond, deployer, deployer);
        vm.stopBroadcast();

        console2.log("Deployer:", deployer);
        console2.log("Min challenge duration (s):", minChallengeDuration);
        console2.log("Min challenge bond (wei):", minChallengeBond);
        console2.log("DatasetRegistry:", address(registry));
    }
}
