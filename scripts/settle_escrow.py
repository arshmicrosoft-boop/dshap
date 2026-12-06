"""
Automated escrow settlement relayer for Arbitrum Sepolia.

Ingests Rust `build_escrow_plan_py()` output, anchors the dataset root in
DatasetRegistry, deploys VerifiableDataEscrow, funds it with ERC-20 tokens,
and verifies a contributor's proof on-chain.

Prerequisites:
    pip install web3==7.0.0 python-dotenv

Environment variables (or .env file):
    ARBITRUM_SEPOLIA_RPC_URL=https://sepolia-rollup.arbitrum.io/rpc
    DEPLOYER_PRIVATE_KEY=0x...
    REGISTRY_ADDRESS=0x...              # Pre-deployed DatasetRegistry (optional)
    TOKEN_ADDRESS=0x...                 # ERC-20 reward token
    DATASET_ID=0x...                    # Dataset identifier (bytes32 hex)
    TOTAL_POOL_WEI=1000000000000000000  # Total tokens to distribute (1e18 = 1 token)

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
        "ARBITRUM_SEPOLIA_RPC_URL": os.getenv("ARBITRUM_SEPOLIA_RPC_URL"),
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
    return required


def load_contract_artifact(
    artifacts_dir: Path, contract_name: str
) -> dict[str, Any]:
    artifact_path = artifacts_dir / contract_name / f"{contract_name}.json"
    if not artifact_path.exists():
        print(f"ERROR: Artifact not found: {artifact_path}")
        print("Run: forge build")
        sys.exit(1)
    return json.loads(artifact_path.read_text())


def deploy_registry(
    w3: Web3, account, artifacts_dir: Path
) -> str:
    """Deploy DatasetRegistry and return its address."""
    artifact = load_contract_artifact(artifacts_dir, "DatasetRegistry")
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"]["object"])

    nonce = w3.eth.get_transaction_count(account.address)
    constructor_tx = contract.constructor().build_transaction({
        "from": account.address,
        "nonce": nonce,
        "gas": 2_000_000,
        "gasPrice": w3.eth.gas_price,
    })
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
    dataset_id_hex: str,
    merkle_root_hex: str,
) -> None:
    """Register dataset root on DatasetRegistry."""
    registry = w3.eth.contract(
        address=Web3.to_checksum_address(registry_address),
        abi=registry_artifact["abi"],
    )

    dataset_id_bytes = bytes.fromhex(dataset_id_hex.removeprefix("0x"))
    root_bytes = bytes.fromhex(merkle_root_hex.removeprefix("0x"))

    nonce = w3.eth.get_transaction_count(account.address)
    tx = registry.functions.registerDataset(
        dataset_id_bytes, root_bytes, account.address
    ).build_transaction({
        "from": account.address,
        "nonce": nonce,
        "gas": 500_000,
        "gasPrice": w3.eth.gas_price,
    })
    signed = w3.eth.account.sign_transaction(tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"[+] Registered dataset {dataset_id_hex} with root {merkle_root_hex}")


def deploy_escrow(
    w3: Web3,
    account,
    artifacts_dir: Path,
    merkle_root_hex: str,
    dataset_id_hex: str,
    token_address: str,
    total_pool_wei: int,
    registry_address: str,
    claim_deadline: int,
) -> str:
    """Deploy VerifiableDataEscrow and return its address."""
    artifact = load_contract_artifact(artifacts_dir, "VerifiableDataEscrow")
    contract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"]["object"])

    # Strip URN prefix if present (e.g. "oz-keccak256:0x..." -> "0x...").
    root_clean = merkle_root_hex
    if ":" in root_clean:
        root_clean = root_clean.split(":", 1)[1]
    root_bytes = bytes.fromhex(root_clean.removeprefix("0x"))
    dataset_id_bytes = bytes.fromhex(dataset_id_hex.removeprefix("0x"))
    token_checksum = Web3.to_checksum_address(token_address)
    registry_checksum = Web3.to_checksum_address(registry_address)

    nonce = w3.eth.get_transaction_count(account.address)
    constructor_tx = contract.constructor(
        root_bytes,
        dataset_id_bytes,
        registry_checksum,
        token_checksum,
        total_pool_wei,
        10_000,  # totalShapleyBps (guaranteed by Largest Remainder Method)
        claim_deadline,
    ).build_transaction({
        "from": account.address,
        "nonce": nonce,
        "gas": 2_000_000,
        "gasPrice": w3.eth.gas_price,
    })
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

    # Approve escrow to spend tokens
    nonce = w3.eth.get_transaction_count(account.address)
    approve_tx = token.functions.approve(
        escrow_checksum, total_pool_wei
    ).build_transaction({
        "from": account.address,
        "nonce": nonce,
        "gas": 200_000,
        "gasPrice": w3.eth.gas_price,
    })
    signed = w3.eth.account.sign_transaction(approve_tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"[+] Approved escrow to spend {total_pool_wei} tokens")

    # Deposit tokens into escrow
    escrow = w3.eth.contract(
        address=escrow_checksum,
        abi=load_contract_artifact(Path("contracts/out"), "VerifiableDataEscrow")["abi"],
    )
    nonce = w3.eth.get_transaction_count(account.address)
    deposit_tx = escrow.functions.deposit(total_pool_wei).build_transaction({
        "from": account.address,
        "nonce": nonce,
        "gas": 300_000,
        "gasPrice": w3.eth.gas_price,
    })
    signed = w3.eth.account.sign_transaction(deposit_tx, account.key)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"[+] Deposited {total_pool_wei} wei into escrow")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated escrow settlement relayer for Arbitrum Sepolia"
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
    w3 = Web3(Web3.HTTPProvider(env["ARBITRUM_SEPOLIA_RPC_URL"]))
    if not w3.is_connected():
        print("ERROR: Cannot connect to RPC")
        sys.exit(1)

    account = w3.eth.account.from_key(env["DEPLOYER_PRIVATE_KEY"])
    w3.eth.default_account = account.address

    print(f"[+] Connected to chain ID {w3.eth.chain_id}")
    print(f"[+] Deployer: {account.address}")

    artifacts_dir = Path(args.artifacts_dir)

    # Step 1: Generate Solidity-compatible EscrowPlan via Rust PyO3 bridge
    print("\n[1] Building escrow plan from valuation output...")
    plan_json = dshap.build_escrow_plan_py(
        args.values,
        args.manifest,
        env["DATASET_ID"],
        env["TOKEN_ADDRESS"],
        int(env["TOTAL_POOL_WEI"]),
    )
    plan = json.loads(plan_json)
    merkle_root = plan["merkle_root"]
    print(f"   Merkle root: {merkle_root}")
    print(f"   Dataset ID:  {env['DATASET_ID']}")
    print(f"   Total pool:  {plan['total_pool']} wei")
    print(f"   Entries:     {len(plan['entries'])}")

    # Step 2: Deploy or use existing DatasetRegistry
    print("\n[2] DatasetRegistry...")
    registry_address = env.get("REGISTRY_ADDRESS")
    registry_artifact = load_contract_artifact(artifacts_dir, "DatasetRegistry")

    if not registry_address:
        if args.deploy_registry:
            registry_address = deploy_registry(w3, account, artifacts_dir)
        else:
            print("ERROR: REGISTRY_ADDRESS not set and --deploy-registry not passed")
            sys.exit(1)
    else:
        print(f"   Using existing registry: {registry_address}")

    # Step 3: Register dataset root
    print("\n[3] Registering dataset root...")
    register_dataset(
        w3,
        account,
        registry_address,
        registry_artifact,
        env["DATASET_ID"],
        merkle_root,
    )

    # Step 4: Deploy VerifiableDataEscrow
    print("\n[4] Deploying VerifiableDataEscrow...")
    claim_deadline = int(w3.eth.get_block("latest").timestamp) + 365 * 24 * 60 * 60
    escrow_address = deploy_escrow(
        w3,
        account,
        artifacts_dir,
        merkle_root,
        env["DATASET_ID"],
        env["TOKEN_ADDRESS"],
        int(env["TOTAL_POOL_WEI"]),
        registry_address,
        claim_deadline,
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
        proof_bytes = [
            bytes.fromhex(step["hash"].removeprefix("0x"))
            for step in entry["proof"]
        ]
        # Strip URN prefix from leaf hash if present.
        leaf_hex = entry["leaf_hash"]
        if ":" in leaf_hex:
            leaf_hex = leaf_hex.split(":", 1)[1]
        leaf_bytes = bytes.fromhex(leaf_hex.removeprefix("0x"))
        # Strip URN prefix from root if present.
        root_hex = merkle_root
        if ":" in root_hex:
            root_hex = root_hex.split(":", 1)[1]
        root_bytes = bytes.fromhex(root_hex.removeprefix("0x"))

        valid = registry.functions.verifyProof(
            bytes32=bytes.fromhex(env["DATASET_ID"].removeprefix("0x")),
            proof=proof_bytes,
            leaf=leaf_bytes,
        ).call()
        # Note: verifyProof on DatasetRegistry takes (datasetId, proof, leaf)
        # and checks against the dataset's committed root.
        print(f"   Entry: {entry['contributor'][:20]}... bps={entry['shapley_bps']}")
        print(f"   Leaf hash: {entry['leaf_hash'][:16]}...")
        print(f"   Root: {merkle_root[:16]}...")
        print(f"   Proof valid: {valid}")

    print("\n" + "=" * 60)
    print("Settlement complete!")
    print(f"   Escrow:    {escrow_address}")
    print(f"   Registry:  {registry_address}")
    print(f"   Dataset:   {env['DATASET_ID']}")
    print(f"   Root:      {merkle_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
