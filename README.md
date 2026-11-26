# SynapseAMM

**Autonomous On-Chain Neural Dynamic-Fee AMM Controller for Reactive Omni (`Reactive Meets AI`)**

- **Live Mission Control Dashboard:** https://yashh1323.github.io/synapse-amm/
- **Demo Video (1080p MP4):** https://yashh1323.github.io/synapse-amm/demo/synapse-amm-demo.mp4
- **Cover Banner:** `docs/cover.png`

SynapseAMM eliminates static AMM swap fees (`30 bps` everywhere) that overcharge calm retail flow and leak LVR (Loss-Versus-Rebalancing) to toxic MEV arbitrageurs during one-sided bursts. A deterministic pure-Rust neural policy engine trains and quantizes a `5 -> 8 -> 4 -> 3` multilayer perceptron (`SCALE = 1024`), commits its `MODEL_HASH` via Ethereum Keccak-256, and compiles bit-for-bit identical `int256` EVM inference (`NeuralWeights.sol`) onto **Reactive Lasna (`5318007`)** to autonomously reprice swap fees (`5`, `35`, or `100 bps`) on **Ethereum Sepolia (`11155111`)** (and Base Sepolia `84532`) via `AbstractReactive` + `AbstractCallback`.

---

## Architecture

```mermaid
flowchart LR
    T[Trader Swap on Ethereum Sepolia] -->|SwapExecuted log| P[DynamicFeePool · AbstractCallback]
    P -->|Reactive subscription 0x8888...8888| R[NeuralFeeReactive · Lasna 5318007]
    R -->|Timestamp-safe flow features| W[NeuralWeights.sol · Quantized 5->8->4->3 MLP]
    W -->|Regime & Fee 5 / 35 / 100 bps| R
    R -->|requestCallbackV_1_0 + MODEL_HASH| CP[Callback Proxy 0xAa14...23b4]
    CP -->|applyNeuralFeePolicy| P
```

### Why Timestamp-Safe Microstructure Features?
High-throughput L2s (such as Base Sepolia's 200 ms blocks) and heterogeneous L1/L2 testnets have completely different `block.number` cadences. `NeuralFeeReactive` extracts five deterministic microstructure signals normalized to `[0, 2048]` using `block.timestamp` deltas (`uint64` seconds):
1. **Trade size vs pool reserve** (`amountIn * 10240 / reserveIn`)
2. **Signed-flow VPIN skew** (`|signedFlowEma|`)
3. **Timestamp burst intensity** (`+384` per swap, decayed by `dt * 64` seconds)
4. **Rolling volatility EMA** (`60/40` EWMA of trade size)
5. **Consecutive one-sided swap streak** (`streak * 384`)

### Security & Anti-Tamper Guarantees
- **Cryptographic Weight Commitment:** `DynamicFeePool` locks `EXPECTED_MODEL_HASH` (`0x39e509cce398a525f3a82a0f42164da679ff2641733ad890e415db856da2edad`) immutably in its constructor; `NeuralWeights.computeModelHash()` hashes all 99 packed big-endian `int32` weights at runtime.
- **Strict Omni v2 Auth:** `onlyServiceProvider` (Reactive Callback Proxy) + `onlyCallbackSender` (`NeuralFeeReactive` injected into slot 0 by Reactive Signer).
- **Monotonic Anti-Replay & Bounds:** Reverts stale `sourceSwapSeq <= lastPolicySwapSeq`, invalid regimes `> 2`, or fees outside `[5, 100]` bps.

---

## Live Testnet Deployment & Cross-Chain Proofs (Verified)

Deployed live across **Ethereum Sepolia (`11155111`)** ↔ **Reactive Lasna (`5318007`)** with autonomous closed-loop fee transitions observed on-chain (`30 → 5 → 35 → 100 bps`):

| Artifact / Tx | Network | Address / Hash | Explorer |
|---|---|---|---|
| **`DynamicFeePool`** | Ethereum Sepolia (`11155111`) | `0xe6357b676b17b35158fe75110681e48ee1e1a984` | [Etherscan](https://sepolia.etherscan.io/address/0xe6357b676b17b35158fe75110681e48ee1e1a984) |
| **`NeuralFeeReactive`** | Reactive Lasna (`5318007`) | `0xd2f1da49444ae41d7b217bda65c34949974242be` | [ReactScan](https://lasna.reactscan.net/address/0xd2f1da49444ae41d7b217bda65c34949974242be) |
| **`MODEL_HASH`** | Both | `0x39e509cce398a525f3a82a0f42164da679ff2641733ad890e415db856da2edad` | Verified at runtime |
| **Deploy Pool Tx** | Ethereum Sepolia (`11155111`) | `0xb6b417c45f0927770dc44cec3ae9226298e32fc4969428a9daf46609cd8b15cd` | [Tx](https://sepolia.etherscan.io/tx/0xb6b417c45f0927770dc44cec3ae9226298e32fc4969428a9daf46609cd8b15cd) |
| **Fund Callback Proxy Tx** | Ethereum Sepolia (`11155111`) | `0x4bc556879de0cc9d02a66f40e58bafe69717874bee89a326673a9c88a172513e` | [Tx](https://sepolia.etherscan.io/tx/0x4bc556879de0cc9d02a66f40e58bafe69717874bee89a326673a9c88a172513e) |
| **Deploy Reactive Tx** | Reactive Lasna (`5318007`) | `0xc150237fd648da276ba9c2cb746d50dd56e45142f9fb2ee551170f0442537b88` | [Tx](https://lasna.reactscan.net/tx/0xc150237fd648da276ba9c2cb746d50dd56e45142f9fb2ee551170f0442537b88) |

### Live Closed-Loop Execution Trace (`30 → 5 → 35 → 100 bps`)

| Seq | Regime / Outcome | Origin Swap (Sepolia) | Reactive Inference (Lasna) | Destination Callback (Sepolia) |
|---|---|---|---|---|
| **#1** | `CalmRetail` → **`5 bps`** | [`0xbf3cf513...`](https://sepolia.etherscan.io/tx/0xbf3cf5138bec19ca7cefc1887bc09adfb9ed362d8fc57f0c5daea71137577559) | [`0x7c8cb133...`](https://lasna.reactscan.net/tx/0x7c8cb133b22fb7d63477fbff3e6b20fd6f10ee4e0bec94e630dac58425c304a4) | [`0xa07603d2...`](https://sepolia.etherscan.io/tx/0xa07603d2b2a18c05a315fc07439912a5466545a3aa5cd94fdc8b149d274b537a) |
| **#2** | `VolatileSkew` → **`35 bps`** | [`0x6655f655...`](https://sepolia.etherscan.io/tx/0x6655f655023ee5bbf172c0e4b63712edd4171f0a34aa9dc120fe477030d6ff3a) | [`0x68832211...`](https://lasna.reactscan.net/tx/0x688322114c0cd90e22aa566b162e52acba60e684a822363da0c6d7ef99d56705) | [`0xb783c552...`](https://sepolia.etherscan.io/tx/0xb783c5520567ddafc7c1c81c1b8340f7db08d9c2d310bd0de7a8b0ebf03c5d2c) |
| **#3** | `ToxicMevBurst` → **`100 bps`** | [`0x1a88d2d0...`](https://sepolia.etherscan.io/tx/0x1a88d2d08ad87e51a3819684673e038c577380e4c3a38d5c451bd9e6f792dfe0) | [`0xb10c800b...`](https://lasna.reactscan.net/tx/0xb10c800b18b5dc05319bdf1368e2e60d830e875c95bb2483a572c2d99d9d8a6f) | [`0x0f1d26ab...`](https://sepolia.etherscan.io/tx/0x0f1d26abcb5749062f3c8d9b588a1f8a0278eaeeb40fec968eac489df88f9476) |
| **#4** | `ToxicMevBurst` → **`100 bps`** | [`0x7af4f310...`](https://sepolia.etherscan.io/tx/0x7af4f3104257c3dddd2bf93c2b3b16b110ba6b6d93459efd4ef52f60bd97f329) | [`0x01867236...`](https://lasna.reactscan.net/tx/0x018672361b49f6ab33b2b6f646d178fe5b4b5d72b1e2f9ab93936298606eee80) | [`0xf5a956cf...`](https://sepolia.etherscan.io/tx/0xf5a956cf5ca0ccc11889d19d5eadefb3a9a1b9f5cf5ccc56ddbf4222b6afba02) |

---

## Verified Local Benchmarks & Parity

| Check | Scope | Result |
|---|---|---|
| **Rust Neural Trainer (`crates/synapse-nn`)** | `cargo fmt --check`, `clippy -- -D warnings`, `cargo test` | **`100.00%` (`2000/2000`)** float & quantized (`SCALE = 1024`) held-out accuracy across all 3 regimes |
| **Rust ↔ Solidity Parity (`tests/evm-parity.test.ts`)** | Ganache EVM, `solc 0.8.29` (`paris`) | **100 / 100** golden vector exact logit/regime/fee match + `computeModelHash() == MODEL_HASH` |
| **Security & Replay Suite (`tests/evm-parity.test.ts`)** | Unauthorized caller, spoofed sender, bad fee, tampered `MODEL_HASH`, stale `swapSeq` | **100% pass** (all attack paths revert) |
| **Closed-Loop Adaptation (`tests/evm-parity.test.ts`)** | `CalmRetail` -> `VolatileSkew` -> `ToxicMevBurst` via `MockSystemContract` + `MockCallbackProxy` | Verified transition **`30 → 5 → 35 → 100 bps`** |

---

## Quickstart

```bash
# 1. Install TypeScript/Solidity tooling
npm install

# 2. Train deterministic pure-Rust MLP & regenerate NeuralWeights.sol + parity vectors
npm run train

# 3. Compile Solidity 0.8.29 contracts & run Rust + 100-vector EVM parity + full-loop tests
npm test

# 4. Launch Hallmark Dusk Mission Control dashboard
npm run dev:web

# 5. Generate local testnet burner wallet & deploy live to Sepolia / Base Sepolia + Reactive Lasna
npm run wallet
npm run deploy:live
```
