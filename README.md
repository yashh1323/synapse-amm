# SynapseAMM

**Autonomous On-Chain Neural Dynamic-Fee AMM Controller for Reactive Omni (`Reactive Meets AI`)**

SynapseAMM eliminates static AMM swap fees (`30 bps` everywhere) that overcharge calm retail flow and leak LVR (Loss-Versus-Rebalancing) to toxic MEV arbitrageurs during one-sided bursts. A deterministic pure-Rust neural policy engine trains and quantizes a `5 -> 8 -> 4 -> 3` multilayer perceptron (`SCALE = 1024`), commits its `MODEL_HASH` via Ethereum Keccak-256, and compiles bit-for-bit identical `int256` EVM inference (`NeuralWeights.sol`) onto **Reactive Lasna (`5318007`)** to autonomously reprice swap fees (`5`, `35`, or `100 bps`) on **Base Sepolia (`84532`)** via `AbstractReactive` + `AbstractCallback`.

---

## Architecture

```mermaid
flowchart LR
    T[Trader Swap on Base Sepolia] -->|SwapExecuted log| P[DynamicFeePool · AbstractCallback]
    P -->|Reactive subscription 0x8888...8888| R[NeuralFeeReactive · Lasna 5318007]
    R -->|Timestamp-safe flow features| W[NeuralWeights.sol · Quantized 5->8->4->3 MLP]
    W -->|Regime & Fee 5 / 35 / 100 bps| R
    R -->|requestCallbackV_1_0 + MODEL_HASH| CP[Callback Proxy 0x476F...3585]
    CP -->|applyNeuralFeePolicy| P
```

### Why Timestamp-Safe Microstructure Features?
Base Sepolia produces blocks every ~200 ms. Any rolling burst or volatility counter based on `block.number` miscalibrates by 60x on high-throughput L2s. `NeuralFeeReactive` extracts five deterministic microstructure signals normalized to `[0, 2048]` using `block.timestamp` deltas (`uint64` seconds):
1. **Trade size vs pool reserve** (`amountIn * 10240 / reserveIn`)
2. **Signed-flow VPIN skew** (`|signedFlowEma|`)
3. **Timestamp burst intensity** (`+384` per swap, decayed by `dt * 64` seconds)
4. **Rolling volatility EMA** (`60/40` EWMA of trade size)
5. **Consecutive one-sided swap streak** (`streak * 384`)

### Security & Anti-Tamper Guarantees
- **Cryptographic Weight Commitment:** `DynamicFeePool` locks `EXPECTED_MODEL_HASH` (`0x39e509cce398a525f3a82a0f42164da679ff2641733ad890e415db856da2edad`) immutably in its constructor; `NeuralWeights.computeModelHash()` hashes all 99 packed big-endian `int32` weights at runtime.
- **Strict Omni v2 Auth:** `onlyServiceProvider` (`0x476F44b11F5C942c58f4c8E3d0300E5710743585`) + `onlyCallbackSender` (`NeuralFeeReactive` injected in slot 0 by Reactive Signer).
- **Monotonic Anti-Replay & Bounds:** Reverts stale `sourceSwapSeq <= lastPolicySwapSeq`, invalid regimes `> 2`, or fees outside `[5, 100]` bps.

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
# 1. Install TypeScript/Solidity tooling & vendor dependencies
npm install

# 2. Train deterministic pure-Rust MLP & regenerate NeuralWeights.sol + parity vectors
npm run train

# 3. Compile Solidity 0.8.29 contracts & run Rust + 100-vector EVM parity + full-loop tests
npm test

# 4. Launch Hallmark Dusk Mission Control dashboard
npm run dev:web

# 5. Generate local testnet burner wallet & deploy live to Base Sepolia + Reactive Lasna
npm run wallet
npm run deploy:live
```

---

## Live Testnet Deployment & Transaction Proofs

| Artifact / Step | Network | Address / Hash |
|---|---|---|
| `DynamicFeePool` | Base Sepolia (`84532`) | *Run `npm run deploy:live` to populate* |
| `NeuralFeeReactive` | Reactive Lasna (`5318007`) | *Run `npm run deploy:live` to populate* |
| `MODEL_HASH` | Both | `0x39e509cce398a525f3a82a0f42164da679ff2641733ad890e415db856da2edad` |
| Origin Swap Tx | Base Sepolia (`84532`) | *Populated by `deploy:live`* |
| Reactive Inference Tx | Reactive Lasna (`5318007`) | *Populated by `deploy:live`* |
| Destination Callback Tx | Base Sepolia (`84532`) | *Populated by `deploy:live`* |
