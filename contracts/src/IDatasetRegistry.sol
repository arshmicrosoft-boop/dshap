// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

/**
 * @title IDatasetRegistry
 * @notice Minimal interface the escrow depends on, so `VerifiableDataEscrow`
 *         does not have to import the concrete `DatasetRegistry` (which would
 *         create an import cycle).
 */
interface IDatasetRegistry {
    /**
     * @notice True only when `datasetId` is a registered, **finalized** and
     *         **not invalidated** dataset whose committed root equals
     *         `expectedRoot`.
     *
     * @dev Deliberately non-reverting. An unknown dataset returns `false`
     *      rather than raising, so a bad `datasetId` on an escrow surfaces as
     *      `InvalidDataset()` at the claim site instead of an opaque
     *      `"dataset not registered"` revert from three frames down.
     *
     *      Finalization matters: a root that is still inside its challenge
     *      window is *not* payable. Without that check an escrow could pay out
     *      against a root that is later invalidated for fraud.
     */
    function isValidDataset(
        bytes32 datasetId,
        bytes32 expectedRoot
    ) external view returns (bool);
}
