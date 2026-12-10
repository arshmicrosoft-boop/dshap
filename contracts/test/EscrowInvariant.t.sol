// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";
import {VerifiableDataEscrow} from "../src/VerifiableDataEscrow.sol";
import {MockERC20} from "./mocks/MockERC20.sol";
import {OzMerkle} from "./utils/OzMerkle.sol";

/**
 * @dev Drives the escrow with arbitrary claim / warp sequences so the invariant
 *      runner sees more than one call path.
 */
contract EscrowHandler is Test {
    VerifiableDataEscrow public immutable escrow;
    IERC20 public immutable token;
    uint256 public immutable budget;

    address[] internal accounts;
    uint256[] internal bpsValues;
    bytes32[] internal leaves;

    constructor(
        VerifiableDataEscrow escrow_,
        IERC20 token_,
        uint256 budget_,
        address[] memory accounts_,
        uint256[] memory bps_
    ) {
        escrow = escrow_;
        token = token_;
        budget = budget_;
        for (uint256 i = 0; i < accounts_.length; i++) {
            accounts.push(accounts_[i]);
            bpsValues.push(bps_[i]);
            leaves.push(OzMerkle.computeLeaf(i, accounts_[i], bps_[i]));
        }
    }

    function leafCount() external view returns (uint256) {
        return leaves.length;
    }

    function claimAt(uint256 rawIndex) external {
        uint256 index = rawIndex % leaves.length;
        bytes32[] memory proof = OzMerkle.proof(leaves, index);
        // Failures are expected (double claims, expired window); the invariant
        // must hold either way.
        try escrow.claim(index, accounts[index], bpsValues[index], proof) {} catch {}
    }

    function warp(uint256 secondsForward) external {
        vm.warp(block.timestamp + (secondsForward % 40 days));
    }

    function sweep() external {
        try escrow.sweepUnclaimed(address(this)) {} catch {}
    }
}

contract EscrowInvariantTest is Test {
    // The vendored forge-std (pulled in transitively by openzeppelin-contracts)
    // predates `StdInvariant.sol`. Forge discovers handlers by calling
    // `targetContracts()` on the test contract, so declaring it here is enough —
    // no need to vendor a newer forge-std just for this.
    address[] private _targets;

    function targetContracts() public view returns (address[] memory) {
        return _targets;
    }

    function _targetContract(address target) internal {
        _targets.push(target);
    }

    MockERC20 internal token;
    DatasetRegistry internal registry;
    VerifiableDataEscrow internal escrow;
    EscrowHandler internal handler;

    uint256 internal constant BUDGET = 10_000 ether;
    bytes32 internal datasetRoot = keccak256("invariant-root");
    bytes32 internal datasetId;

    address[] internal accounts;
    uint256[] internal bpsValues;

    function setUp() public {
        token = new MockERC20("Reward", "RWD", 18);

        address depositor = address(0xD0D);
        token.mint(depositor, BUDGET);

        accounts.push(address(0x101));
        accounts.push(address(0x102));
        accounts.push(address(0x103));
        accounts.push(address(0x104));
        bpsValues.push(4000);
        bpsValues.push(3000);
        bpsValues.push(2000);
        bpsValues.push(1000);

        bytes32[] memory leaves = new bytes32[](accounts.length);
        for (uint256 i = 0; i < accounts.length; i++) {
            leaves[i] = OzMerkle.computeLeaf(i, accounts[i], bpsValues[i]);
        }

        registry = new DatasetRegistry(1 days, 0.1 ether, address(this), address(this));
        // Use an EOA submitter: finalizeDataset refunds the bond via
        // .call{value}, which reverts on a contract without receive()/fallback.
        address submitter = address(0x1234);
        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        datasetId = registry.registerDataset{value: 0.1 ether}(datasetRoot, 1 days);
        vm.warp(block.timestamp + 1 days);
        registry.finalizeDataset(datasetId);

        escrow = new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            OzMerkle.root(leaves),
            address(token),
            BUDGET,
            block.timestamp + 30 days,
            3 days,
            depositor,
            address(0)
        );

        vm.startPrank(depositor);
        token.approve(address(escrow), BUDGET);
        escrow.deposit();
        vm.stopPrank();

        handler = new EscrowHandler(escrow, token, BUDGET, accounts, bpsValues);
        _targetContract(address(handler));
    }

    /// @notice Solvency + conservation: every token is either still escrowed or
    ///         has been paid out. Stray donations would break this, which is why
    ///         the tests never donate.
    function invariant_tokens_are_conserved() public {
        assertEq(
            token.balanceOf(address(escrow)) + escrow.totalClaimedAmount(),
            BUDGET,
            "escrow balance + paid out != budget"
        );
    }

    /// @notice Claims can never collectively exceed 100% of the budget.
    function invariant_claimed_bps_bounded() public {
        assertLe(escrow.totalClaimedBps(), 10_000, "claimed bps exceeded 100%");
    }

    /// @notice Nothing can be paid out before the dataset is finalized or after
    ///         the dataset is invalidated.
    function invariant_payouts_only_from_valid_datasets() public {
        if (!registry.isValidDataset(datasetId, datasetRoot)) {
            assertEq(escrow.totalClaimedAmount(), 0, "paid out against an invalid dataset");
        }
    }
}
