#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Checking & compiling Noir ZK circuit (zk/src/main.nr)..."
cd zk
nargo compile

echo "[2/4] Generating UltraPLONK verification key via Barretenberg (bb)..."
bb write_vk -b ./target/dshap_zk.json -o ./target/vk

echo "[3/4] Exporting Solidity Verifier contract..."
bb contract -k ./target/vk -o ../contracts/src/UltraVerifier.sol

echo "[4/4] Verifying Solidity compilation with Foundry..."
cd ../contracts
forge build

echo "[+] UltraVerifier.sol generated and verified at contracts/src/UltraVerifier.sol"
