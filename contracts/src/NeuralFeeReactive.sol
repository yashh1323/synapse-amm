// SPDX-License-Identifier: MIT
pragma solidity ^0.8.29;

import {AbstractReactive} from "../lib/reactive-lib-omni/src/base/AbstractReactive.sol";
import {ISystemContract} from "../lib/reactive-lib-omni/src/interfaces/ISystemContract.sol";
import {NeuralWeights} from "./NeuralWeights.sol";

/// @title NeuralFeeReactive
/// @notice Subscribes to `DynamicFeePool.SwapExecuted` events on Base Sepolia, extracts
///         timestamp-safe microstructure order-flow features (immune to 200ms block cadence),
///         executes deterministic fixed-point neural inference (`NeuralWeights.infer`),
///         and dispatches cross-chain `requestCallbackV_1_0` fee updates.
contract NeuralFeeReactive is AbstractReactive {
    bytes32 public constant SWAP_EXECUTED_TOPIC0 =
        keccak256("SwapExecuted(address,bool,uint256,uint256,uint256,uint256,uint256,uint16,uint256,uint64)");

    int256 public constant FEATURE_MAX = 2048;

    uint256 public immutable ORIGIN_CHAIN_ID;
    uint256 public immutable DESTINATION_CHAIN_ID;
    address public immutable ORIGIN_POOL;
    address public immutable DESTINATION_POOL;
    uint64 public immutable CALLBACK_GAS_LIMIT;
    address public immutable OWNER;
    bytes32 public immutable MODEL_HASH;

    bool public subscribed;
    uint256 public inferenceCount;
    int256 public signedFlowEma;
    int256 public burstScore;
    int256 public volatilityEma;
    uint256 public oneSidedStreak;
    uint64 public lastSwapTimestamp;
    bool public lastZeroForOne;
    uint8 public lastRegime;
    uint16 public lastFeeBps;

    event NeuralInferenceComputed(
        uint256 indexed swapSeq,
        uint8 indexed regime,
        uint16 feeBps,
        bytes32 modelHash,
        int256[5] features,
        int256[3] logits
    );

    error UnexpectedOrigin(uint256 chainId, address originContract, uint256 topic0);
    error NotOwner(address caller);
    error AlreadySubscribed();

    constructor(
        uint256 originChainId_,
        uint256 destinationChainId_,
        address originPool_,
        address destinationPool_,
        uint64 callbackGasLimit_
    ) payable AbstractReactive() {
        ORIGIN_CHAIN_ID = originChainId_;
        DESTINATION_CHAIN_ID = destinationChainId_;
        ORIGIN_POOL = originPool_;
        DESTINATION_POOL = destinationPool_;
        CALLBACK_GAS_LIMIT = callbackGasLimit_;
        OWNER = msg.sender;
        MODEL_HASH = NeuralWeights.MODEL_HASH;

        // Automatically register subscription when deployed on Reactive Lasna / Mainnet where `0x8888...8888` exists.
        if (address(SYSTEM).code.length > 0) {
            SYSTEM.subscribe(
                originChainId_,
                originPool_,
                uint256(SWAP_EXECUTED_TOPIC0),
                REACTIVE_IGNORE,
                REACTIVE_IGNORE,
                REACTIVE_IGNORE
            );
            subscribed = true;
        }
    }

    /// @notice Allows explicit subscription activation if SYSTEM was not yet present at deployment time.
    function activateSubscription() external {
        if (msg.sender != OWNER) {
            revert NotOwner(msg.sender);
        }
        if (subscribed) {
            revert AlreadySubscribed();
        }
        SYSTEM.subscribe(
            ORIGIN_CHAIN_ID,
            ORIGIN_POOL,
            uint256(SWAP_EXECUTED_TOPIC0),
            REACTIVE_IGNORE,
            REACTIVE_IGNORE,
            REACTIVE_IGNORE
        );
        subscribed = true;
    }

    /// @notice Reactive Network entry point triggered on every origin pool `SwapExecuted` event.
    function react(LogRecord calldata log_) external override onlySystem {
        if (
            log_.chainId != ORIGIN_CHAIN_ID ||
            log_.contractAddress != ORIGIN_POOL ||
            log_.topic0 != uint256(SWAP_EXECUTED_TOPIC0)
        ) {
            revert UnexpectedOrigin(log_.chainId, log_.contractAddress, log_.topic0);
        }

        bool zeroForOne = log_.topic2 != 0;
        uint256 swapSeq = log_.topic3;
        (uint256 amountIn, , uint256 reserveInAfter, , , , uint64 swapTimestamp) =
            abi.decode(log_.data, (uint256, uint256, uint256, uint256, uint16, uint256, uint64));

        // Guard underflow in case of synthetic log injection.
        uint256 reserveInBefore = reserveInAfter > amountIn ? reserveInAfter - amountIn : reserveInAfter;
        if (reserveInBefore == 0) {
            reserveInBefore = 1;
        }

        int256[5] memory features = _extractFeatures(zeroForOne, amountIn, reserveInBefore, swapTimestamp);
        (uint8 regime, uint16 feeBps, int256[3] memory logits) = NeuralWeights.infer(features);

        inferenceCount += 1;
        lastRegime = regime;
        lastFeeBps = feeBps;

        emit NeuralInferenceComputed(swapSeq, regime, feeBps, MODEL_HASH, features, logits);

        bytes memory payload = abi.encodeWithSignature(
            "applyNeuralFeePolicy(address,uint16,uint8,bytes32,uint256,int256[3])",
            address(0),
            feeBps,
            regime,
            MODEL_HASH,
            swapSeq,
            logits
        );

        SYSTEM.requestCallbackV_1_0(
            ISystemContract.CallbackConfiguration_V_1_0({
                chainId: DESTINATION_CHAIN_ID,
                recipient: DESTINATION_POOL,
                gasLimit: CALLBACK_GAS_LIMIT,
                payload: payload
            })
        );
    }

    /// @notice Direct pure neural inference accessor used for deterministic Rust <-> Solidity parity verification.
    function previewInference(int256[5] calldata features)
        external
        pure
        returns (uint8 regime, uint16 feeBps, int256[3] memory logits, bytes32 modelHash)
    {
        (regime, feeBps, logits) = NeuralWeights.infer(features);
        modelHash = NeuralWeights.MODEL_HASH;
    }

    /// @notice Verifies at runtime that the embedded neural weights hash matches `MODEL_HASH`.
    function verifyModelIntegrity() external pure returns (bool matches, bytes32 computed, bytes32 expected) {
        computed = NeuralWeights.computeModelHash();
        expected = NeuralWeights.MODEL_HASH;
        matches = (computed == expected);
    }

    function coverDebt() external {
        _coverDebt();
    }

    function _extractFeatures(
        bool zeroForOne,
        uint256 amountIn,
        uint256 reserveInBefore,
        uint64 swapTimestamp
    ) internal returns (int256[5] memory features) {
        // x[0]: Trade size relative to reserve (10% reserve = 1024, >=20% clamped to 2048).
        int256 tradeSize = _clamp(int256((amountIn * 10_240) / reserveInBefore), 0, FEATURE_MAX);

        // x[1]: Signed flow EMA in [-2048, 2048], take magnitude as VPIN directional skew.
        int256 signedSample = zeroForOne ? tradeSize : -tradeSize;
        signedFlowEma = (signedFlowEma * 5 + signedSample * 5) / 10;
        int256 vpinSkew = _clamp(signedFlowEma >= 0 ? signedFlowEma : -signedFlowEma, 0, FEATURE_MAX);

        // x[2]: Timestamp-based burst intensity (seconds delta; safe on 200ms Base Sepolia blocks).
        if (lastSwapTimestamp > 0 && swapTimestamp > lastSwapTimestamp) {
            uint256 dt = uint256(swapTimestamp - lastSwapTimestamp);
            int256 decay = int256(dt * 64);
            burstScore = burstScore > decay ? burstScore - decay : int256(0);
        }
        burstScore = _clamp(burstScore + 384, 0, FEATURE_MAX);
        lastSwapTimestamp = swapTimestamp;

        // x[3]: Rolling instantaneous size volatility EMA.
        volatilityEma = _clamp((volatilityEma * 6 + tradeSize * 4) / 10, 0, FEATURE_MAX);

        // x[4]: Consecutive one-sided swap streak (* 384, capped at 2048).
        if (inferenceCount == 0 || zeroForOne != lastZeroForOne) {
            oneSidedStreak = 0;
        } else {
            oneSidedStreak += 1;
        }
        lastZeroForOne = zeroForOne;
        int256 streakFeature = _clamp(int256(oneSidedStreak * 384), 0, FEATURE_MAX);

        features[0] = tradeSize;
        features[1] = vpinSkew;
        features[2] = burstScore;
        features[3] = volatilityEma;
        features[4] = streakFeature;
    }

    function _clamp(int256 value, int256 minVal, int256 maxVal) private pure returns (int256) {
        if (value < minVal) return minVal;
        if (value > maxVal) return maxVal;
        return value;
    }
}
