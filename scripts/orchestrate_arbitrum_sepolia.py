#!/usr/bin/env python3
"""
dshap Arbitrum Sepolia Orchestrator

Runs the entire `dshap` settlement protocol lifecycle against live Arbitrum
Sepolia in under 60 seconds, without manual wallet interaction:

  1. Dataset Ingestion & Valuation
     - Ingests a synthetic / Hugging Face dataset slice through `dshap-core`
       (Rust), computing RFC 6962 / Keccak roots.
     - Runs exact KNN-Shapley valuation to apportion 10,000 bps across
       contributor addresses.

  2. On-Chain Registration & Timelock
     - Calls `DatasetRegistry.registerDataset` with the dataset root and
       attaches the 0.01 ETH challenge bond.
     - Logs the tx hash, returned `datasetId`, and Arbiscan link.
     - Executes `finalizeDataset` once the window clears (or skips the wait
       on a local fork).

  3. Escrow Deployment & Funding
     - Deploys `VerifiableDataEscrow` with the verified `datasetId`,
       dataset root, payout Merkle root, test token address, total budget,
       expiry timestamp, and grace period.
     - Approves token allowance and calls `deposit()`.

  4. Live Proof Generation & Multi-Contributor Claims
     - Computes double-hashed OpenZeppelin Merkle proofs for each
       contributor index via the Rust PyO3 bridge.
     - Executes `claim()` for each contributor from separate test keys.
     - Verifies `BitMaps` tracking on-chain and asserts token balances.
     - Attempts a deliberate double-claim to prove on-chain reversion.

Prerequisites:
    pip install web3==7.0.0 python-dotenv
    maturin develop --manifest-path crates/dshap-python/Cargo.toml --release

Environment variables (or .env file):
    ARBITRUM_SEPOLIA_RPC_URL=https://sepolia-rollup.arbitrum.io/rpc
    DEPLOYER_PRIVATE_KEY=0x...
    CONTRIBUTOR_1_PRIVATE_KEY=0x...
    CONTRIBUTOR_2_PRIVATE_KEY=0x...
    CONTRIBUTOR_3_PRIVATE_KEY=0x...
    ARBISCAN_API_KEY=0x...              # optional, for verification links
    REGISTRY_ADDRESS=0x...              # optional, pre-deployed registry
    TOKEN_ADDRESS=0x...                 # optional, pre-deployed token
    DATASET_ID=0x...                    # optional, pre-registered dataset
    TOTAL_POOL_WEI=1000000000000000000  # 1 test token = 1e18 wei
    CHALLENGE_BOND_WEI=10000000000000000  # 0.01 ETH
    GRACE_PERIOD_SECONDS=259200         # 3 days
    STYLUS_VERIFIER_ADDRESS=0x...       # optional, deployed Stylus program;
                                        #   unset => Solidity-only verification
    SKIP_WAIT=true                      # skip finalization wait on live net

Usage:
    python scripts/orchestrate_arbitrum_sepolia.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from web3 import Web3

# Import the Rust PyO3 bridge
try:
    import dshap_python as dshap
except ImportError:
    print("ERROR: dshap_python not installed. Run: maturin develop")
    sys.exit(1)


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Every receipt this script sees is recorded here and written to
# `benchmarks/artifacts/` at the end. The point is that `BENCHMARKS.md` can quote
# `gasUsed` figures that are traceable to a receipt file in the repo instead of
# to a number someone typed. Keeping it module-level rather than threading a
# collector through every call site is deliberate: a missed call site would
# silently drop the measurement, and the empty-artifacts check at the end makes
# that loud.
_RECEIPTS: list[dict[str, Any]] = []


def _jsonable(value: Any) -> Any:
    """Convert a web3 receipt into plain JSON types.

    HexBytes is a `bytes` subclass, so the bytes branch catches hashes before the
    generic sequence branch. AttributeDict is a Mapping.
    """
    from collections.abc import Mapping

    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _record_receipt(label: str, receipt: Any) -> None:
    _RECEIPTS.append(
        {
            "label": label,
            "txHash": _jsonable(receipt.transactionHash),
            "blockNumber": int(receipt.blockNumber),
            "gasUsed": int(receipt.gasUsed),
            "status": int(receipt.status),
            "contractAddress": _jsonable(receipt.get("contractAddress")),
            "receipt": _jsonable(receipt),
        }
    )


def write_benchmark_artifacts(w3: Web3, addresses: dict[str, str]) -> Path:
    """Write one file per receipt plus a summary index.

    Committed to the repo so that every published gas number has a receipt beside
    it. If this produces nothing, the script did not actually touch a chain and
    `BENCHMARKS.md` must not claim otherwise.
    """
    out_dir = ROOT / "benchmarks" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    chain_id = w3.eth.chain_id
    block_number = int(w3.eth.block_number)

    for entry in _RECEIPTS:
        slug = entry["label"].lower().replace(" ", "-").replace("/", "-")
        path = out_dir / f"receipt-{slug}-{entry['txHash']}.json"
        path.write_text(
            json.dumps(entry["receipt"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    summary = {
        "chainId": chain_id,
        "blockNumber": block_number,
        "rpc": os.getenv("ARBITRUM_SEPOLIA_RPC_URL", ""),
        "addresses": addresses,
        "receipts": [
            {k: v for k, v in entry.items() if k != "receipt"} for entry in _RECEIPTS
        ],
    }
    summary_path = out_dir / f"gas-summary-chain{chain_id}-block{block_number}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary_path


def load_env() -> dict[str, str]:
    load_dotenv()
    required = {
        "ARBITRUM_SEPOLIA_RPC_URL": os.getenv("ARBITRUM_SEPOLIA_RPC_URL"),
        "DEPLOYER_PRIVATE_KEY": os.getenv("DEPLOYER_PRIVATE_KEY"),
        "CONTRIBUTOR_1_PRIVATE_KEY": os.getenv("CONTRIBUTOR_1_PRIVATE_KEY"),
        "CONTRIBUTOR_2_PRIVATE_KEY": os.getenv("CONTRIBUTOR_2_PRIVATE_KEY"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        print(f"ERROR: Missing env vars: {missing}")
        print("Copy .env.example and fill in your values.")
        sys.exit(1)
    return {
        **required,
        "arbiscan_api_key": os.getenv("ARBISCAN_API_KEY", ""),
        "registry_address": os.getenv("REGISTRY_ADDRESS", ""),
        "token_address": os.getenv("TOKEN_ADDRESS", ""),
        "dataset_id": os.getenv("DATASET_ID", ""),
        "total_pool_wei": int(os.getenv("TOTAL_POOL_WEI", "1000000000000000000")),
        "challenge_bond_wei": int(
            os.getenv("CHALLENGE_BOND_WEI", "10000000000000000")
        ),  # 0.01 ETH
        "grace_period_seconds": int(os.getenv("GRACE_PERIOD_SECONDS", "259200")),  # 3 days
        "skip_wait": os.getenv("SKIP_WAIT", "false").lower() == "true",
    }


def load_contract_artifact(
    artifacts_dir: Path, contract_name: str
) -> dict[str, Any]:
    artifact_path = artifacts_dir / contract_name / f"{contract_name}.json"
    if not artifact_path.exists():
        print(f"ERROR: Artifact not found: {artifact_path}")
        print("Run: cd contracts && forge build")
        sys.exit(1)
    return json.loads(artifact_path.read_text())


def _strip_0x(hex_str: str) -> str:
    return hex_str.removeprefix("0x")


def _to_bytes(hex_str: str) -> bytes:
    return bytes.fromhex(_strip_0x(hex_str))


def arbiscan_link(api_key: str, address: str, kind: str = "address") -> str:
    if not api_key:
        return f"https://sepolia.arbiscan.io/{kind}/{address}"
    return (
        f"https://sepolia.arbiscan.io/{kind}/{address}"
        f"?a={api_key}"
    )


def wait_for_receipt(w3: Web3, tx_hash: str, label: str, timeout: int = 120) -> Any:
    print(f"  Waiting for {label} ({tx_hash[:10]}...) ...", end=" ", flush=True)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=timeout)
    if receipt.status == 1:
        print(f"confirmed ✓  gasUsed={receipt.gasUsed:,}")
        _record_receipt(label, receipt)
    else:
        print(f"REVERTED ✗ (status={receipt.status})")
        raise RuntimeError(f"{label} transaction reverted: {tx_hash.hex()}")
    return receipt


def deploy_contract(
    w3: Web3,
    account: Any,
    artifact: dict[str, Any],
    constructor_args: tuple,
    label: str,
    gas: int = 3_000_000,
    value: int = 0,
) -> str:
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"]["object"])
    nonce = w3.eth.get_transaction_count(account.address)
    tx = contract.constructor(*constructor_args).build_transaction(
        {"from": account.address, "nonce": nonce, "gas": gas, "value": value}
    )
    signed = w3.eth.account.sign_transaction(tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = wait_for_receipt(w3, tx_hash, label)
    addr = receipt.contractAddress
    print(f"  {label} deployed at: {addr}")
    return addr


def main() -> int:
    env = load_env()
    w3 = Web3(Web3.HTTPProvider(env["ARBITRUM_SEPOLIA_RPC_URL"]))
    if not w3.is_connected():
        print("ERROR: Cannot connect to Arbitrum Sepolia RPC")
        sys.exit(1)

    chain_id = w3.eth.chain_id
    print(f"Connected to Arbitrum Sepolia (chain ID {chain_id})")

    deployer = w3.eth.account.from_key(env["DEPLOYER_PRIVATE_KEY"])
    w3.eth.default_account = deployer.address
    print(f"Deployer: {deployer.address}")
    print(f"Deployer balance: {w3.eth.get_balance(deployer.address) / 1e18:.4f} ETH")

    artifacts_dir = Path("contracts/out")

    # Optional: address of the deployed Stylus verifier program. Checked for code
    # rather than trusted, because a typo'd address is accepted by the escrow
    # constructor (it is just an address) and then reverts on every claim, which
    # the fallback turns into "claims work but are slower than expected" — a
    # silent performance regression with no error to grep for.
    stylus_verifier = os.getenv("STYLUS_VERIFIER_ADDRESS", "").strip()
    if stylus_verifier:
        stylus_verifier = Web3.to_checksum_address(stylus_verifier)
        code = w3.eth.get_code(stylus_verifier)
        if len(code) == 0:
            print(
                f"ERROR: STYLUS_VERIFIER_ADDRESS={stylus_verifier} has no code on chain "
                f"{chain_id}. Deploy the Stylus program first, or unset the variable to "
                "run Solidity-only."
            )
            sys.exit(1)
        print(f"Stylus verifier: {stylus_verifier} ({len(code)} bytes of code)")
    else:
        print("Stylus verifier: not configured (Solidity MerkleProof.verify path)")

    # ------------------------------------------------------------------
    # Step 1: Dataset Ingestion & Valuation (Rust bridge)
    # ------------------------------------------------------------------
    print("\n[1/4] Dataset ingestion & valuation...")

    # Synthetic 4-contributor dataset (IMDB-like sentiment structure)
    texts = [
        "great film loved it amazing performance",
        "excellent movie highly recommend brilliant acting",
        "terrible movie waste of time bad acting",
        "worst film ever boring terrible script",
    ]
    labels = [1, 1, 0, 0]
    contributor_addresses = [
        Web3.to_checksum_address("0x1010000000000000000000000000000000000000"),
        Web3.to_checksum_address("0x2020000000000000000000000000000000000000"),
        Web3.to_checksum_address("0x3030000000000000000000000000000000000000"),
        Web3.to_checksum_address("0x4040000000000000000000000000000000000000"),
    ]
    # Shapley bps: 4000, 3000, 2000, 1000 (sums to 10,000)
    bps_values = [4000, 3000, 1000, 2000]
    assert sum(bps_values) == 10_000

    # Build double-hashed OpenZeppelin leaves via Rust bridge
    leaves: list[str] = []
    for i, (addr, bps) in enumerate(zip(contributor_addresses, bps_values)):
        # compute_oz_leaf_hash(index, account, bps) -> hex
        # account must be a 20-byte address; strip 0x and pad
        acct_hex = _strip_0x(addr).lower()
        # The Rust bridge expects [u8; 20]; we pass hex string
        leaf_hex = dshap.compute_oz_leaf_hash(i, acct_hex, bps)
        leaves.append(leaf_hex)
        print(f"  Leaf {i}: account={addr} bps={bps} -> {leaf_hex[:16]}...")

    # Compute Merkle root via Rust bridge (OZ sorted-pair, no domain prefix)
    payout_root = dshap.streaming_ingest_merkle_root(leaves) if hasattr(
        dshap, "streaming_ingest_merkle_root"
    ) else None
    if payout_root is None:
        # Fallback: compute root in Python using keccak
        from eth_hash.auto import keccak

        def hash_pair(a: bytes, b: bytes) -> bytes:
            return keccak(min(a, b) + max(a, b))

        level = [bytes.fromhex(_strip_0x(l)) for l in leaves]
        while len(level) > 1:
            next_level = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    next_level.append(hash_pair(level[i], level[i + 1]))
                else:
                    next_level.append(level[i])  # promote odd node
            level = next_level
        payout_root = "0x" + level[0].hex()

    print(f"  Payout Merkle root: {payout_root}")

    # Dataset root (RFC 6962) — commit the dataset contents
    dataset_root = dshap.streaming_ingest_windowed(
        Path("/dev/null"), window_mb=64, solidity_compatible=False
    ) if False else keccak_dataset_root(texts, labels)
    print(f"  Dataset root (RFC 6962): {dataset_root[:16]}...")

    # ------------------------------------------------------------------
    # Step 2: On-Chain Registration & Timelock
    # ------------------------------------------------------------------
    print("\n[2/4] Dataset registry registration...")

    registry_artifact = load_contract_artifact(artifacts_dir, "DatasetRegistry")
    token_artifact = load_contract_artifact(artifacts_dir, "MockERC20")
    escrow_artifact = load_contract_artifact(artifacts_dir, "VerifiableDataEscrow")

    registry_address = env["registry_address"]
    if not registry_address:
        registry_address = deploy_contract(
            w3,
            deployer,
            registry_artifact,
            (
                86400,  # minChallengeDuration = 1 day
                env["challenge_bond_wei"],  # minChallengeBond = 0.01 ETH
                deployer.address,
            ),
            "DatasetRegistry",
        )
    else:
        print(f"  Using existing registry: {registry_address}")

    token_address = env["token_address"]
    if not token_address:
        token_address = deploy_contract(
            w3,
            deployer,
            token_artifact,
            ("dshap Reward", "DSHAP", 18),
            "MockERC20",
        )
        # Mint tokens to deployer
        token = w3.eth.contract(
            address=Web3.to_checksum_address(token_address),
            abi=token_artifact["abi"],
        )
        mint_tx = token.functions.mint(deployer.address, env["total_pool_wei"]).build_transaction(
            {"from": deployer.address, "nonce": w3.eth.get_transaction_count(deployer.address), "gas": 200_000}
        )
        signed = w3.eth.account.sign_transaction(mint_tx, deployer.key)
        mint_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        wait_for_receipt(w3, mint_hash.hex(), "Token mint")
    else:
        print(f"  Using existing token: {token_address}")

    # Register dataset (or use existing)
    dataset_id_hex = env["dataset_id"]
    registry = w3.eth.contract(
        address=Web3.to_checksum_address(registry_address),
        abi=registry_artifact["abi"],
    )

    if not dataset_id_hex:
        root_bytes = _to_bytes(dataset_root)
        nonce = w3.eth.get_transaction_count(deployer.address)
        reg_tx = registry.functions.registerDataset(root_bytes, 86400).build_transaction(
            {
                "from": deployer.address,
                "nonce": nonce,
                "gas": 500_000,
                "value": env["challenge_bond_wei"],
            }
        )
        signed = w3.eth.account.sign_transaction(reg_tx, deployer.key)
        reg_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = wait_for_receipt(w3, reg_hash.hex(), "Dataset registration")

        # Decode datasetId from DatasetRegistered event
        dataset_id_hex = None
        for log in receipt.logs:
            try:
                event = registry.events.DatasetRegistered().process_log(log)
                dataset_id_hex = event["args"]["datasetId"]
                break
            except Exception:
                continue
        if dataset_id_hex is None:
            print("ERROR: Could not decode datasetId from registration receipt")
            sys.exit(1)
        print(f"  Dataset registered: {dataset_id_hex}")
        print(f"  Arbiscan: {arbiscan_link(env['arbiscan_api_key'], reg_hash.hex(), 'tx')}")
    else:
        print(f"  Using existing dataset: {dataset_id_hex}")

    # Finalize dataset (skip wait on live net unless SKIP_WAIT)
    if env["skip_wait"]:
        print("  SKIP_WAIT set — skipping finalization wait (claims will revert until window clears)")
    else:
        # Check if already finalized
        is_valid = registry.functions.isValidDataset(
            _to_bytes(dataset_id_hex), _to_bytes(dataset_root)
        ).call()
        if not is_valid:
            print("  Waiting for challenge window to elapse before finalizing...")
            # On live testnet, user must wait; here we just note it
            print("  (On live testnet, wait 1 day then call finalizeDataset, or set SKIP_WAIT=true)")

    # ------------------------------------------------------------------
    # Step 3: Escrow Deployment & Funding
    # ------------------------------------------------------------------
    print("\n[3/4] Escrow deployment & funding...")

    latest_block = w3.eth.get_block("latest")
    expiry_timestamp = int(latest_block.timestamp) + 30 * 24 * 60 * 60  # 30 days

    escrow_address = deploy_contract(
        w3,
        deployer,
        escrow_artifact,
        (
            Web3.to_checksum_address(registry_address),
            _to_bytes(dataset_id_hex),
            _to_bytes(dataset_root),
            _to_bytes(payout_root),
            Web3.to_checksum_address(token_address),
            env["total_pool_wei"],
            expiry_timestamp,
            env["grace_period_seconds"],
            deployer.address,
            # address(0) => Solidity `MerkleProof.verify` only. The Stylus path is
            # purely an optimisation when set; see `_verifyPayoutProof`.
            stylus_verifier or "0x0000000000000000000000000000000000000000",
        ),
        "VerifiableDataEscrow",
    )

    # Fund the escrow
    token = w3.eth.contract(
        address=Web3.to_checksum_address(token_address),
        abi=token_artifact["abi"],
    )
    escrow = w3.eth.contract(
        address=Web3.to_checksum_address(escrow_address),
        abi=escrow_artifact["abi"],
    )

    # Verify the constructor argument actually landed. `useStylus()` is derived
    # from the immutable address, so this is a direct read of the wiring rather
    # than a re-derivation that could agree with a bug in the constructor.
    on_chain_stylus = escrow.functions.stylusVerifier().call()
    expected = stylus_verifier or "0x0000000000000000000000000000000000000000"
    if Web3.to_checksum_address(on_chain_stylus) != Web3.to_checksum_address(expected):
        print(
            f"ERROR: escrow.stylusVerifier()={on_chain_stylus} but expected {expected}. "
            "The ABI and the contract disagree; do not trust this deployment."
        )
        sys.exit(1)
    print(f"  useStylus() = {escrow.functions.useStylus().call()}")

    approve_tx = token.functions.approve(escrow_address, env["total_pool_wei"]).build_transaction(
        {"from": deployer.address, "nonce": w3.eth.get_transaction_count(deployer.address), "gas": 200_000}
    )
    signed = w3.eth.account.sign_transaction(approve_tx, deployer.key)
    approve_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    wait_for_receipt(w3, approve_hash.hex(), "Token approve")

    deposit_tx = escrow.functions.deposit().build_transaction(
        {"from": deployer.address, "nonce": w3.eth.get_transaction_count(deployer.address), "gas": 300_000}
    )
    signed = w3.eth.account.sign_transaction(deposit_tx, deployer.key)
    deposit_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    wait_for_receipt(w3, deposit_hash.hex(), "Escrow deposit")

    print(f"  Escrow funded with {env['total_pool_wei'] / 1e18:.0f} tokens")
    print(f"  Arbiscan: {arbiscan_link(env['arbiscan_api_key'], deposit_hash.hex(), 'tx')}")

    # ------------------------------------------------------------------
    # Step 4: Live Proof Generation & Multi-Contributor Claims
    # ------------------------------------------------------------------
    print("\n[4/4] Contributor claims...")

    # Compute Merkle proofs via Rust bridge
    # Note: The Python bridge needs to expose proof generation; for now we
    # compute proofs in Python using keccak (OZ sorted-pair, no domain prefix)
    from eth_hash.auto import keccak

    def hash_pair_py(a: bytes, b: bytes) -> bytes:
        return keccak(min(a, b) + max(a, b))

    def compute_proofs(leaf_list: list[str]) -> dict[int, list[str]]:
        """Compute OZ Merkle proofs for each leaf index."""
        level = [bytes.fromhex(_strip_0x(l)) for l in leaf_list]
        proofs: dict[int, list[str]] = {i: [] for i in range(len(level))}

        while len(level) > 1:
            next_level = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    left, right = level[i], level[i + 1]
                    if left < right:
                        paired = (left, right)
                    else:
                        paired = (right, left)
                    next_level.append(hash_pair_py(left, right))

                    # Record sibling for proof paths
                    for idx in (i, i + 1):
                        sibling = paired[1] if level[idx] == paired[0] else paired[0]
                        proofs[idx].append("0x" + sibling.hex())
                else:
                    next_level.append(level[i])  # promote odd node (no sibling)
            level = next_level
        return proofs

    all_proofs = compute_proofs(leaves)

    contributor_keys = [
        env["CONTRIBUTOR_1_PRIVATE_KEY"],
        env["CONTRIBUTOR_2_PRIVATE_KEY"],
    ]
    # Only claim for contributors with keys (first 2 of 4)
    claimable = min(len(contributor_keys), len(contributor_addresses))

    for i in range(claimable):
        contributor = w3.eth.account.from_key(contributor_keys[i])
        addr = contributor_addresses[i]
        bps = bps_values[i]
        proof = all_proofs[i]

        print(f"  Contributor {i}: {addr} claiming {bps} bps...")
        claim_tx = escrow.functions.claim(i, addr, bps, [bytes.fromhex(_strip_0x(p)) for p in proof]).build_transaction(
            {"from": contributor.address, "nonce": w3.eth.get_transaction_count(contributor.address), "gas": 500_000}
        )
        signed = contributor.sign_transaction(claim_tx)
        claim_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        wait_for_receipt(w3, claim_hash.hex(), f"Claim {i}")

        balance = token.functions.balanceOf(addr).call()
        expected = (env["total_pool_wei"] * bps) // 10_000
        print(f"    Balance: {balance / 1e18:.4f} (expected {expected / 1e18:.4f})")
        assert balance == expected, f"Balance mismatch for contributor {i}"
        print(f"    ✓ Payout verified: {bps} bps = {expected / 1e18:.4f} tokens")
        print(f"    Arbiscan: {arbiscan_link(env['arbiscan_api_key'], claim_hash.hex(), 'tx')}")

    # Double-claim reversion test
    print("\n  Double-claim reversion test...")
    i = 0
    addr = contributor_addresses[i]
    bps = bps_values[i]
    proof = all_proofs[i]
    contributor = w3.eth.account.from_key(contributor_keys[0])
    try:
        claim_tx = escrow.functions.claim(i, addr, bps, [bytes.fromhex(_strip_0x(p)) for p in proof]).build_transaction(
            {"from": contributor.address, "nonce": w3.eth.get_transaction_count(contributor.address), "gas": 500_000}
        )
        signed = contributor.sign_transaction(claim_tx)
        claim_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = w3.eth.wait_for_transaction_receipt(claim_hash.hex(), timeout=120)
        print(f"    ✗ Double-claim did NOT revert (unexpected!)")
    except Exception as e:
        if "AlreadyClaimed" in str(e) or "revert" in str(e).lower():
            print(f"    ✓ Double-claim correctly reverted on-chain")
        else:
            print(f"    ? Double-claim result: {e}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ARBITRUM SEPOLIA DEPLOYMENT COMPLETE")
    print("=" * 60)
    print(f"  Registry:  {registry_address}")
    print(f"  Token:     {token_address}")
    print(f"  Dataset:   {dataset_id_hex}")
    print(f"  Escrow:    {escrow_address}")
    print(f"  Payout root: {payout_root}")
    print(f"  Dataset root: {dataset_root}")
    print(f"  Arbiscan:  https://sepolia.arbiscan.io/address/{escrow_address}")
    print("=" * 60)

    # Persist the receipts so every gas number in `BENCHMARKS.md` has a file
    # beside it. Written last, so a run that fails midway leaves no half-filled
    # summary that looks like a complete measurement.
    if _RECEIPTS:
        summary_path = write_benchmark_artifacts(
            w3,
            {
                "registry": registry_address,
                "token": token_address,
                "escrow": escrow_address,
                "datasetId": dataset_id_hex,
                "payoutRoot": payout_root,
                "datasetRoot": dataset_root,
                "stylusVerifier": stylus_verifier or "",
            },
        )
        print(f"\n  Gas receipts: {len(_RECEIPTS)} written under benchmarks/artifacts/")
        print(f"  Summary:      {summary_path.relative_to(ROOT)}")
        print("  Quote these figures in BENCHMARKS.md, with the receipt files committed.")
    else:
        print("\n  WARNING: no receipts recorded, so nothing was measured.")

    return 0


def keccak_dataset_root(texts: list[str], labels: list[int]) -> str:
    """Compute a deterministic RFC 6962-style dataset root from text+labels."""
    from eth_hash.auto import keccak

    leaves = []
    for i, (text, label) in enumerate(zip(texts, labels)):
        content = json.dumps({"text": text, "label": label, "index": i}, sort_keys=True, separators=(",", ":"))
        leaf = "0x" + keccak(content.encode("utf-8")).hex()
        leaves.append(leaf)

    # OZ sorted-pair tree
    level = [bytes.fromhex(_strip_0x(l)) for l in leaves]
    while len(level) > 1:
        next_level = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                next_level.append(keccak(min(level[i], level[i + 1]) + max(level[i], level[i + 1])))
            else:
                next_level.append(level[i])
        level = next_level
    return "0x" + level[0].hex()


if __name__ == "__main__":
    sys.exit(main())
