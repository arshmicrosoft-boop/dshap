// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";

/**
 * @dev ERC-20 that calls back into an arbitrary target from inside `_update`,
 *      i.e. while the recipient's `transfer` has not returned yet. Used to prove
 *      that the escrow's reentrancy guard and CEI ordering actually hold.
 *
 *      The callback is one-shot (`attackArmed` is cleared first) so a re-entered
 *      transfer cannot recurse forever and blow the test's gas limit instead of
 *      exercising the guard.
 */
contract ReentrantERC20 is ERC20 {
    address public armedFrom;
    address public attackTarget;
    bytes public attackPayload;

    bool public attackArmed;
    bool public reentryAttempted;
    bool public reentrySucceeded;

    constructor() ERC20("Reentrant", "REENT") {}

    function mint(address to, uint256 amount) external {
        _mint(to, amount);
    }

    function arm(address from, address target, bytes calldata payload) external {
        armedFrom = from;
        attackTarget = target;
        attackPayload = payload;
        attackArmed = true;
    }

    function _update(address from, address to, uint256 value) internal override {
        super._update(from, to, value);

        if (attackArmed && from == armedFrom) {
            attackArmed = false;
            reentryAttempted = true;
            (bool ok, ) = attackTarget.call(attackPayload);
            reentrySucceeded = ok;
        }
    }
}
