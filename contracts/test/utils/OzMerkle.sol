// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

/**
 * @title OzMerkle
 * @notice Reference Merkle tree used by the tests, and the spec the Rust bridge
 *         must match byte-for-byte.
 *
 * @dev The tree is the one `MerkleProof.verify` understands:
 *  - internal nodes are `keccak256(min(a,b) || max(a,b))` (sorted pair, no
 *    domain prefix),
 *  - an odd node at the end of a level is **promoted unchanged** to the next
 *    level rather than hashed with itself, so its inclusion proof is simply one
 *    element shorter.
 *
 * Leaves are double-hashed:
 *   leaf = keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))
 */
library OzMerkle {
    function computeLeaf(
        uint256 index,
        address account,
        uint256 bps
    ) internal pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))));
    }

    function hashPair(bytes32 a, bytes32 b) internal pure returns (bytes32) {
        return a < b ? keccak256(abi.encodePacked(a, b)) : keccak256(abi.encodePacked(b, a));
    }

    /// @dev All levels of the tree, leaf level first, single-node root last.
    function build(bytes32[] memory leaves) internal pure returns (bytes32[][] memory) {
        require(leaves.length > 0, "OzMerkle: no leaves");
        uint256 depth = 1;
        uint256 n = leaves.length;
        while (n > 1) {
            n = (n + 1) / 2;
            depth++;
        }

        bytes32[][] memory levels = new bytes32[][](depth);
        levels[0] = leaves;

        for (uint256 d = 0; d + 1 < depth; d++) {
            bytes32[] memory cur = levels[d];
            uint256 nextLen = (cur.length + 1) / 2;
            bytes32[] memory next = new bytes32[](nextLen);
            for (uint256 i = 0; i < nextLen; i++) {
                uint256 left = 2 * i;
                uint256 right = left + 1;
                next[i] = right < cur.length ? hashPair(cur[left], cur[right]) : cur[left];
            }
            levels[d + 1] = next;
        }

        return levels;
    }

    function root(bytes32[] memory leaves) internal pure returns (bytes32) {
        bytes32[][] memory levels = build(leaves);
        return levels[levels.length - 1][0];
    }

    function proof(
        bytes32[] memory leaves,
        uint256 index
    ) internal pure returns (bytes32[] memory) {
        require(index < leaves.length, "OzMerkle: index out of range");
        bytes32[][] memory levels = build(leaves);

        bytes32[] memory scratch = new bytes32[](levels.length);
        uint256 count = 0;
        uint256 idx = index;

        for (uint256 d = 0; d + 1 < levels.length; d++) {
            bytes32[] memory cur = levels[d];
            uint256 sibling = idx % 2 == 0 ? idx + 1 : idx - 1;
            // Promoted node: it has no sibling at this level.
            if (sibling < cur.length) {
                scratch[count++] = cur[sibling];
            }
            idx /= 2;
        }

        bytes32[] memory out = new bytes32[](count);
        for (uint256 i = 0; i < count; i++) {
            out[i] = scratch[i];
        }
        return out;
    }
}
