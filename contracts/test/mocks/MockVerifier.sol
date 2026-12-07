// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {IUltraVerifier} from "../../src/IUltraVerifier.sol";

/**
 * @dev Test double for a Noir verifier. Either always accepts, always rejects,
 *      or accepts only an exact public-input vector — the last mode is what
 *      lets a test assert that the *contract* builds the right inputs, which is
 *      the part that actually lives on-chain.
 */
contract MockVerifier is IUltraVerifier {
    bool public shouldVerify = true;
    bytes32[] private _expected;

    function setShouldVerify(bool value) external {
        shouldVerify = value;
    }

    function setExpectedInputs(bytes32[] calldata inputs) external {
        delete _expected;
        for (uint256 i = 0; i < inputs.length; i++) {
            _expected.push(inputs[i]);
        }
    }

    function expectedInputsLength() external view returns (uint256) {
        return _expected.length;
    }

    function expectedInputAt(uint256 i) external view returns (bytes32) {
        return _expected[i];
    }

    function verify(
        bytes calldata,
        bytes32[] calldata publicInputs
    ) external view returns (bool) {
        if (!shouldVerify) return false;
        uint256 n = _expected.length;
        if (n == 0) return true;
        if (publicInputs.length != n) return false;
        for (uint256 i = 0; i < n; i++) {
            if (publicInputs[i] != _expected[i]) return false;
        }
        return true;
    }
}
