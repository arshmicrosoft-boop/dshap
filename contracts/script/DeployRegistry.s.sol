// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Script.sol";
import "../src/DatasetRegistry.sol";

/**
 * @title DeployRegistry
 * @dev Deploys the DatasetRegistry contract on Arbitrum Sepolia (or any EVM).
 *
 * Usage:
 *   PRIVATE_KEY=0x... forge script script/DeployRegistry.s.sol:DeployRegistry \
 *     --rpc-url https://sepolia-rollup.arbitrum.io/rpc \
 *     --broadcast --verify
 */
contract DeployRegistry is Script {
    function run() external {
        uint256 deployerPrivateKey = vm.envUint("PRIVATE_KEY");
        vm.startBroadcast(deployerPrivateKey);

        DatasetRegistry registry = new DatasetRegistry();

        console.log("Deployer:", vm.addr(deployerPrivateKey));
        console.log("DatasetRegistry deployed at:", address(registry));

        vm.stopBroadcast();
    }
}
