// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/token/ERC20/ERC20.sol";

/// @dev ERC-20 that burns a percentage of every transfer between non-zero
///      addresses, standing in for the fee-on-transfer tokens (and, in effect,
///      rebasing tokens) that break "transferFrom(X) delivers X" assumptions.
///      Used to prove `VerifiableDataEscrow.deposit()` checks the received
///      balance instead of trusting the requested amount.
contract FeeOnTransferERC20 is ERC20 {
    uint256 public immutable feeBps;

    constructor(string memory name_, string memory symbol_, uint256 feeBps_) ERC20(name_, symbol_) {
        require(feeBps_ < 10_000, "fee too high");
        feeBps = feeBps_;
    }

    function mint(address to, uint256 amount) external {
        _mint(to, amount);
    }

    function _update(address from, address to, uint256 value) internal override {
        // Mint, burn and the fee leg itself are not taxed.
        if (from == address(0) || to == address(0) || feeBps == 0) {
            super._update(from, to, value);
            return;
        }
        uint256 fee = (value * feeBps) / 10_000;
        super._update(from, address(0), fee);
        super._update(from, to, value - fee);
    }
}
