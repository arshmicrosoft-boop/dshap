"""
Automated escrow settlement relayer.

Reads a Rust `EscrowPlan` (values + manifest), registers the dataset root in
`DatasetRegistry`, deploys `VerifiableDataEscrow`, funds it with ERC-20 tokens,
and verifies a contributor's proof on-chain.

The escrow is bound to the dataset via `datasetId` (returned by
`DatasetRegistry.registerDataset`) and `datasetRoot` (the RFC 6962 root from the
manifest). Claims are only payable once the registry record is **finalized** and
not invalidated, so a disputed dataset can never be paid out.

Prerequisites:
    pip install web3==7.0.0 python-dotenv

Environment variables (or .env file):
    RPC_URL                         HTTP RPC endpoint (e.g. http://127.0.0.1:8545)
    DEPLOYER_PRIVATE_KEY=0x...      Funded deployer account
    REGISTRY_ADDRESS=0x...          Pre-deployed DatasetRegistry (optional)
    TOKEN_ADDRESS=0x...             ERC-20 reward token
    DATASET_ID=0x...                Dataset identifier (bytes32 hex or name)
    TOTAL_POOL_WEI=100000           Total tokens to distribute (smallest unit)
    MIN_CHALLENGE_DURATION=86400    Seconds a root must survive before finalize
    MIN_CHALLENGE_BOND=10000000000000000   Challenge bond in wei (default 0.01 ETH)
    GRACE_PERIOD=259200             Seconds after expiry before sweep (default 3d)

Usage:
    python scripts/settle_escrow.py \
        --values runs/<job_id>/values.json \
        --manifest runs/<job_id>/manifest.json \
        [--deploy-registry]  # Deploy DatasetRegistry if REGISTRY_ADDRESS not set
"""

from __future__ import annotations

import argparse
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


def load_env() -> dict[str, str]:
    load_dotenv()
    required = {
        "RPC_URL": os.getenv("RPC_URL"),
        "DEPLOYER_PRIVATE_KEY": os.getenv("DEPLOYER_PRIVATE_KEY"),
        "TOKEN_ADDRESS": os.getenv("TOKEN_ADDRESS"),
        "DATASET_ID": os.getenv("DATASET_ID"),
        "TOTAL_POOL_WEI": os.getenv("TOTAL_POOL_WEI"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        print(f"ERROR: Missing env vars: {missing}")
        print("Copy .env.example and fill in your values.")
        sys.exit(1)
    return {
        **required,
        "min_challenge_duration": int(
            os.getenv("MIN_CHALLENGE_DURATION", "86400")
        ),
        "min_challenge_bond": int(os.getenv("MIN_CHALLENGE_BOND", "10000000000000000")),
        "grace_period": int(os.getenv("GRACE_PERIOD", "259200")),
    }


def load_contract_artifact(
    artifacts_dir: Path, contract_name: str
) -> dict[str, Any]:
    artifact_path = artifacts_dir / contract_name / f"{contract_name}.json"
    if not artifact_path.exists():
        print(f"ERROR: Artifact not found: {artifact_path}")
        print("Run: forge build")
        sys.exit(1)
    return json.loads(artifact_path.read_text())


def _strip_0x(hex_str: str) -> str:
    return hex_str.removeprefix("0x")


def _to_bytes(hex_str: str) -> bytes:
    return bytes.fromhex(_strip_0x(hex_str))


def deploy_registry(
    w3: Web3, account, artifacts_dir: Path, min_duration: int, min_bond: int
) -> str:
    """Deploy `DatasetRegistry` and return its address."""
    artifact = load_contract_artifact(artifacts_dir, "DatasetRegistry")
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"]["object"])

    nonce = w3.eth.get_transaction_count(account.address)
    constructor_tx = contract.constructor(min_duration, min_bond, account.address).build_transaction(
        {"from": account.address, "nonce": nonce, "gas": 2_000_000}
    )
    signed = w3.eth.account.sign_transaction(constructor_tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    address = receipt.contractAddress
    print(f"[+] Deployed DatasetRegistry at: {address}")
    return address


def register_dataset(
    w3: Web3,
    account,
    registry_address: str,
    registry_artifact: dict[str, Any],
    dataset_root_hex: str,
    challenge_duration: int,
    bond_wei: int,
) -> str:
    """
    Register the dataset root in `DatasetRegistry`.

    Returns the on-chain `datasetId` (keccak256 of root + sender + timestamp),
    which is what `VerifiableDataEscrow` keys on.
    """
    registry = w3.eth.contract(
        address=Web3.to_checksum_address(registry_address),
        abi=registry_artifact["abi"],
    )
    root_bytes = _to_bytes(dataset_root_hex)

    nonce = w3.eth.get_transaction_count(account.address)
    tx = registry.functions.registerDataset(root_bytes, challenge_duration).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "gas": 500_000,
            "value": bond_wei,
        }
    )
    signed = w3.eth.account.sign_transaction(tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

    # `registerDataset` returns `datasetId` as the first indexed event topic.
    dataset_id = None
    for log in receipt.logs:
        try:
            event = registry.events.DatasetRegistered().process_log(log)
            dataset_id = event["args"]["datasetId"]
            break
        except Exception:
            continue
    if dataset_id is None:
        print("ERROR: Could not decode datasetId from registerDataset receipt")
        sys.exit(1)

    print(f"[+] Registered dataset {dataset_id} with root {dataset_root_hex[:16]}...")
    return dataset_id


def deploy_escrow(
    w3: Web3,
    account,
    artifacts_dir: Path,
    dataset_id_hex: str,
    dataset_root_hex: str,
    payout_root_hex: str,
    token_address: str,
    total_pool_wei: int,
    registry_address: str,
    expiry_timestamp: int,
    grace_period: int,
    depositor: str,
) -> str:
    """Deploy `VerifiableDataEscrow` (9-arg constructor) and return its address."""
    artifact = load_contract_artifact(artifacts_dir, "VerifiableDataEscrow")
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"]["object"])

    nonce = w3.eth.get_transaction_count(account.address)
    constructor_tx = contract.constructor(
        Web3.to_checksum_address(registry_address),
        _to_bytes(dataset_id_hex),
        _to_bytes(dataset_root_hex),
        _to_bytes(payout_root_hex),
        Web3.to_checksum_address(token_address),
        total_pool_wei,
        expiry_timestamp,
        grace_period,
        Web3.to_checksum_address(depositor),
    ).build_transaction({"from": account.address, "nonce": nonce, "gas": 2_500_000})
    signed = w3.eth.account.sign_transaction(constructor_tx, account.key)
    deploy_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(deploy_hash)
    address = receipt.contractAddress
    print(f"[+] Deployed VerifiableDataEscrow at: {address}")
    return address


def fund_escrow(
    w3: Web3,
    account,
    escrow_address: str,
    token_address: str,
    total_pool_wei: int,
    token_artifact: dict[str, Any],
) -> None:
    """Approve and transfer reward tokens into the escrow."""
    token = w3.eth.contract(
        address=Web3.to_checksum_address(token_address),
        abi=token_artifact["abi"],
    )
    escrow_checksum = Web3.to_checksum_address(escrow_address)

    nonce = w3.eth.get_transaction_count(account.address)
    approve_tx = token.functions.approve(escrow_checksum, total_pool_wei).build_transaction(
        {"from": account.address, "nonce": nonce, "gas": 200_000}
    )
    signed = w3.eth.account.sign_transaction(approve_tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"[+] Approved escrow to spend {total_pool_wei} tokens")

    escrow = w3.eth.contract(
        address=escrow_checksum,
        abi=load_contract_artifact(Path("contracts/out"), "VerifiableDataEscrow")["abi"],
    )
    nonce = w3.eth.get_transaction_count(account.address)
    deposit_tx = escrow.functions.deposit().build_transaction(
        {"from": account.address, "nonce": nonce, "gas": 300_000}
    )
    signed = w3.eth.account.sign_transaction(deposit_tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"[+] Deposited {total_pool_wei} wei into escrow")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated escrow settlement relayer"
    )
    parser.add_argument("--values", required=True, help="Path to values.json")
    parser.add_argument("--manifest", required=True, help="Path to manifest.json")
    parser.add_argument(
        "--deploy-registry",
        action="store_true",
        help="Deploy DatasetRegistry if REGISTRY_ADDRESS not set",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="contracts/out",
        help="Path to Foundry build artifacts",
    )
    args = parser.parse_args()

    env = load_env()
    w3 = Web3(Web3.HTTPProvider(env["RPC_URL"]))
    if not w3.is_connected():
        print("ERROR: Cannot connect to RPC")
        sys.exit(1)

    account = w3.eth.account.from_key(env["DEPLOYER_PRIVATE_KEY"])
    w3.eth.default_account = account.address

    print(f"[+] Connected to chain ID {w3.eth.chain_id}")
    print(f"[+] Deployer: {account.address}")

    artifacts_dir = Path(args.artifacts_dir)

    # Step 1: Generate Solidity-compatible EscrowPlan via Rust PyO3 bridge.
    print("\n[1] Building escrow plan from valuation output...")
    plan_json = dshap.build_escrow_plan_py(
        args.values,
        args.manifest,
        env["DATASET_ID"],
        env["TOKEN_ADDRESS"],
        int(env["TOTAL_POOL_WEI"]),
        env["REGISTRY_ADDRESS"] or account.address,
        int(time.time()) + 365 * 24 * 60 * 60,  # expiry_timestamp
        env["grace_period"],
        account.address,  # depositor
    )
    plan = json.loads(plan_json)

    # `plan["merkle_root"]` is the payout tree root; `constructor_args.dataset_root`
    # is the RFC 6962 dataset root registered in DatasetRegistry.
    payout_root = plan["merkle_root"]
    constructor_args = plan.get("constructor_args", {})
    dataset_root = constructor_args.get("dataset_root", payout_root)
    bridge_dataset_id = plan.get("dataset_id", env["DATASET_ID"])

    def _plain(hex_or_urn: str) -> str:
        s = str(hex_or_urn)
        if ":" in s:
            s = s.split(":", 1)[1]
        return s.removeprefix("0x")

    payout_root_plain = _plain(payout_root)
    dataset_root_plain = _plain(dataset_root)

    print(f"   Payout root: {payout_root_plain[:16]}...")
    print(f"   Dataset root: {dataset_root_plain[:16]}...")
    print(f"   Bridge dataset id: {bridge_dataset_id[:16]}...")
    print(f"   Total pool:  {plan['total_pool']} wei")
    print(f"   Entries:     {len(plan['entries'])}")

    # Step 2: Deploy or use existing DatasetRegistry
    print("\n[2] DatasetRegistry...")
    registry_address = env.get("REGISTRY_ADDRESS")
    registry_artifact = load_contract_artifact(artifacts_dir, "DatasetRegistry")

    if not registry_address:
        if args.deploy_registry:
            registry_address = deploy_registry(
                w3,
                account,
                artifacts_dir,
                env["min_challenge_duration"],
                env["min_challenge_bond"],
            )
        else:
            print("ERROR: REGISTRY_ADDRESS not set and --deploy-registry not passed")
            sys.exit(1)
    else:
        print(f"   Using existing registry: {registry_address}")

    # Step 3: Register dataset root -> returns on-chain datasetId
    print("\n[3] Registering dataset root...")
    dataset_id = register_dataset(
        w3,
        account,
        registry_address,
        registry_artifact,
        dataset_root_plain,
        env["min_challenge_duration"],
        int(env["min_challenge_bond"]),
    )

    # Step 4: Deploy VerifiableDataEscrow (dataset keys on the registry id)
    print("\n[4] Deploying VerifiableDataEscrow...")
    latest = w3.eth.get_block("latest")
    expiry_timestamp = int(latest.timestamp) + 365 * 24 * 60 * 60
    escrow_address = deploy_escrow(
        w3,
        account,
        artifacts_dir,
        dataset_id,
        dataset_root_plain,
        payout_root_plain,
        env["TOKEN_ADDRESS"],
        int(env["TOTAL_POOL_WEI"]),
        registry_address,
        expiry_timestamp,
        env["grace_period"],
        account.address,
    )

    # Step 5: Fund the escrow
    print("\n[5] Funding escrow...")
    token_artifact = load_contract_artifact(artifacts_dir, "MockERC20")
    fund_escrow(
        w3,
        account,
        escrow_address,
        env["TOKEN_ADDRESS"],
        int(env["TOTAL_POOL_WEI"]),
        token_artifact,
    )

    # Step 6: Verify a contributor proof on-chain
    print("\n[6] Verifying contributor proof on-chain...")
    registry = w3.eth.contract(
        address=Web3.to_checksum_address(registry_address),
        abi=registry_artifact["abi"],
    )

    if plan["entries"]:
        entry = plan["entries"][0]
        proof_bytes = [_to_bytes(step["hash"]) for step in entry["proof"]]
        leaf_bytes = _to_bytes(entry["leaf_hash"])

        valid = registry.functions.verifyProof(
            _to_bytes(dataset_id),
            proof_bytes,
            leaf_bytes,
        ).call()
        print(f"   Entry: {entry['contributor'][:20]}... bps={entry['shapley_bps']}")
        print(f"   Leaf hash: {entry['leaf_hash'][:16]}...")
        print(f"   Dataset id: {dataset_id[:16]}...")
        print(f"   Proof valid: {valid}")

    print("\n" + "=" * 60)
    print("Settlement complete!")
    print(f"   Escrow:    {escrow_address}")
    print(f"   Registry:  {registry_address}")
    print(f"   Dataset:   {dataset_id}")
    print(f"   Payout root: {payout_root_plain}")
    print("=" * 60)


if __name__ == "__main__":
    main()
