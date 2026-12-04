"""Smoke tests for the dshap PyO3 bindings."""

import pytest


def test_compute_merkle_root(dshap):
    hashes = ["ab" * 32, "cd" * 32, "ef" * 32]
    root = dshap.compute_merkle_root(hashes)
    assert isinstance(root, str)
    assert len(root) == 64


def test_generate_and_verify_merkle_proof(dshap):
    hashes = ["ab" * 32, "cd" * 32, "ef" * 32, "ff" * 32]
    root = dshap.compute_merkle_root(hashes)

    for i in range(len(hashes)):
        proof = dshap.generate_merkle_proof(hashes, i)
        assert proof.row_sha256 == hashes[i]
        assert proof.root == root
        assert dshap.verify_merkle_proof(hashes[i], proof, root) is True

    # Wrong row hash should fail
    proof = dshap.generate_merkle_proof(hashes, 0)
    assert dshap.verify_merkle_proof("00" * 32, proof, root) is False


def test_build_merkle_tree(dshap):
    pairs = [("row-000002", "22" * 32), ("row-000000", "00" * 32), ("row-000001", "11" * 32)]
    root, ids = dshap.build_merkle_tree(pairs)
    assert ids == ["row-000000", "row-000001", "row-000002"]
    assert isinstance(root, str)
    assert len(root) == 64


def test_hash_file_lines(tmp_path, dshap):
    p = tmp_path / "test.txt"
    p.write_text("alpha\nbeta\ngamma\n")
    result = dshap.hash_file_lines(str(p))
    assert len(result) == 3
    assert result[0][0] == 0
    assert len(result[0][1]) == 64


def test_sha256_hex(dshap):
    h = dshap.sha256_hex(b"hello")
    assert isinstance(h, str)
    assert len(h) == 64


def test_blake3_hex(dshap):
    h = dshap.blake3_hex(b"hello")
    assert isinstance(h, str)
    assert len(h) == 64


def test_knn_shapley_additive_branch(dshap):
    # N=3 < K=9: additive branch
    train = [0.0] * 6  # 3 rows, dim=2
    train_labels = [0, 1, 0]
    queries = [0.0] * 4  # 2 queries, dim=2
    query_labels = [0, 1]
    result = dshap.knn_shapley(
        train, train_labels, 3, 2,
        queries, query_labels, 2, 2,
        9,  # k > n
    )
    assert result.branch == "additive"
    assert result.n == 3
    assert result.n_queries == 2
    # Each row gets 1/(2*9) = 1/18
    expected = 1.0 / 18.0
    for v in result.phi:
        assert abs(v - expected) < 1e-12


def test_knn_ratio_vector(dshap):
    result = dshap.knn_ratio_vector(5, 2)
    expected = [0.5, 0.5, 1.0 / 3.0, 0.25]
    assert len(result) == 4
    for e, g in zip(expected, result):
        assert abs(e - g) < 1e-15


@pytest.fixture
def dshap():
    import dshap_python
    return dshap_python
