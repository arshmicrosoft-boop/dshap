"""
End-to-end provenance pipeline example.

Demonstrates the complete flow:
1. Stream a dataset through the Rust engine with checkpointed Merkle roots
2. Build a Shapley-weighted escrow plan from values.json + manifest.json
3. Deploy + fund a VerifiableDataEscrow on-chain
4. Contributor claims reward with Merkle proof

Run:
    python examples/provenance_pipeline.py
"""

import json
import os
import tempfile

import dshap_python as dshap


def main():
    print("=" * 60)
    print("dshap Provenance Pipeline - End-to-End Demo")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Create a sample dataset
    # ------------------------------------------------------------------
    print("\n[1] Creating sample dataset...")
    tmp = tempfile.mkdtemp()
    dataset_path = os.path.join(tmp, "data.jsonl")
    with open(dataset_path, "w") as f:
        for i in range(100):
            f.write(json.dumps({"row_id": i, "feature": i * 0.1, "label": i % 2}) + "\n")
    print(f"   Wrote 100 rows to {dataset_path}")

    # ------------------------------------------------------------------
    # Step 2: Stream ingest with checkpointed Merkle roots
    # ------------------------------------------------------------------
    print("\n[2] Streaming ingestion with checkpointed Merkle roots...")
    root, count = dshap.streaming_ingest(
        dataset_path,
        records_per_chunk=25,
        solidity_compatible=True,  # keccak256 for Solidity compat
    )
    print(f"   Processed {count} records")
    print(f"   Merkle root: {root}")
    print(f"   Checkpoint written to {dataset_path}.ckpt")

    # Resume - should be a no-op (all already processed)
    root2, count2 = dshap.streaming_ingest(
        dataset_path,
        records_per_chunk=25,
        solidity_compatible=True,
    )
    assert root == root2, "Resume should produce identical root"
    assert count == count2, "Resume should produce identical count"
    print(f"   Resume: root={root2}, count={count2} (identical, no re-hashing)")

    # ------------------------------------------------------------------
    # Step 3: Simulate values.json + manifest.json (from dshap-engine)
    # ------------------------------------------------------------------
    print("\n[3] Simulating dshap-engine valuation output...")
    values_path = os.path.join(tmp, "values.json")
    manifest_path = os.path.join(tmp, "manifest.json")

    # 3 rows with Shapley values
    rows = []
    for i in range(3):
        rows.append({
            "row_id": f"row-{i:06d}",
            "row_sha256": f"{i:064x}",
            "phi": [0.5, 1.5, 0.0][i],
            "stderr": 0.01,
        })

    values = {
        "schema": "dshap.values/1",
        "rows": rows,
        "metadata": {"run": {"estimator": "knn", "seed": 0}},
    }
    with open(values_path, "w") as f:
        json.dump(values, f, indent=2)

    manifest = {
        "schema": "dshap.manifest/1",
        "data": {"merkle_root": "00" * 32, "row_count": 3},
        "policy": "shift",
        "totals": {"phi_sum": 2.0, "value_destroyed": 0.0, "payout_bps": 10000},
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"   Wrote values.json and manifest.json to {tmp}")

    # ------------------------------------------------------------------
    # Step 4: Build escrow plan (off-chain bridge)
    # ------------------------------------------------------------------
    print("\n[4] Building escrow plan from valuation output...")
    plan_json = dshap.build_escrow_plan_py(
        values_path,
        manifest_path,
        dataset_id="dataset-provenance-1",
        token="0x" + "ab" * 20,
        total_pool=1_000_000_000_000_000_000,  # 1e18 wei
    )
    plan = json.loads(plan_json)
    print(f"   Merkle root: {plan['merkle_root']}")
    print(f"   Dataset ID:  {plan['dataset_id']}")
    print(f"   Total pool:  {plan['total_pool']} wei")
    print(f"   Total bps:   {plan['total_shapley_bps']}")
    print(f"   Entries:     {len(plan['entries'])}")
    for entry in plan["entries"]:
        print(
            f"     {entry['contributor'][:16]}... "
            f"bps={entry['shapley_bps']} "
            f"leaf={entry['leaf_hash'][:16]}... "
            f"proof_steps={len(entry['proof'])}"
        )

    # ------------------------------------------------------------------
    # Step 5: Verify a Merkle proof (off-chain check)
    # ------------------------------------------------------------------
    print("\n[5] Verifying Merkle inclusion proof (off-chain)...")
    entry = plan["entries"][0]
    proof_obj = type("Proof", (), {
        "row_sha256": entry["leaf_hash"],
        "steps": [
            type("Step", (), {"side": s["side"], "hash": s["hash"]})()
            for s in entry["proof"]
        ],
        "root": plan["merkle_root"],
    })()
    valid = dshap.verify_merkle_proof(entry["leaf_hash"], proof_obj, plan["merkle_root"])
    assert valid, "Merkle proof should verify"
    print(f"   Proof valid: {valid}")

    # ------------------------------------------------------------------
    # Step 6: Show what the Solidity contract would receive
    # ------------------------------------------------------------------
    print("\n[6] Solidity constructor arguments (VerifiableDataEscrow):")
    args = plan["constructor_args"]
    print(f"   root:          {args['root']}")
    print(f"   datasetId:     {args['dataset_id']}")
    print(f"   token:         {args['token']}")
    print(f"   totalPool:     {args['total_pool']}")
    print(f"   totalShapleyBps: {args['total_shapley_bps']}")

    print("\n" + "=" * 60)
    print("Pipeline complete. Ready for on-chain deployment.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Deploy DatasetRegistry on Arbitrum Sepolia")
    print("  2. registerDataset(datasetId, merkleRoot, owner)")
    print("  3. Deploy VerifiableDataEscrow with constructor args")
    print("  4. deposit() reward tokens into escrow")
    print("  5. Contributors claim() with Merkle proof")


if __name__ == "__main__":
    main()
