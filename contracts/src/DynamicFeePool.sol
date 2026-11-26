// SPDX-License-Identifier: MIT
pragma solidity ^0.8.29;

import {AbstractCallback} from "../lib/reactive-lib-omni/src/base/AbstractCallback.sol";
import {IPayable} from "../lib/reactive-lib-omni/src/interfaces/IPayable.sol";

/// @title DynamicFeePool
/// @notice Origin/Destination constant-product AMM pool on Base Sepolia whose swap fee
///         (`5..100 bps`) is autonomously governed by the cross-chain `NeuralFeeReactive` contract.
contract DynamicFeePool is AbstractCallback {
    uint16 public constant MIN_FEE_BPS = 5;
    uint16 public constant MAX_FEE_BPS = 100;
    uint16 public constant DEFAULT_FEE_BPS = 30;
    uint256 public constant BPS_DENOMINATOR = 10_000;

    bytes32 public immutable EXPECTED_MODEL_HASH;
    address public immutable OWNER;

    uint256 public reserve0;
    uint256 public reserve1;
    uint16 public feeBps;
    uint8 public currentRegime;
    uint256 public swapSeq;
    uint256 public lastPolicySwapSeq;
    uint256 public policyUpdates;
    uint64 public lastSwapTimestamp;
    uint64 public lastPolicyUpdatedAt;
    int256[3] private _lastLogits;

    event SwapExecuted(
        address indexed trader,
        bool indexed zeroForOne,
        uint256 indexed swapSeq,
        uint256 amountIn,
        uint256 amountOut,
        uint256 reserveInAfter,
        uint256 reserveOutAfter,
        uint16 feeBpsApplied,
        uint256 feePaid,
        uint64 timestamp
    );

    event FeePolicyUpdated(
        uint16 newFeeBps,
        uint8 indexed regime,
        bytes32 indexed modelHash,
        uint256 indexed sourceSwapSeq,
        int256 logitCalm,
        int256 logitVolatile,
        int256 logitToxic,
        uint64 updatedAt
    );

    error ZeroAmount();
    error InvalidReserve();
    error FeeOutOfBounds(uint16 feeBps);
    error InvalidRegime(uint8 regime);
    error ModelHashMismatch(bytes32 provided, bytes32 expected);
    error StalePolicyUpdate(uint256 sourceSwapSeq, uint256 lastPolicySwapSeq);

    constructor(
        IPayable callbackProxy_,
        address reactiveCallbackSender_,
        bytes32 expectedModelHash_,
        uint256 initialReserve0_,
        uint256 initialReserve1_
    ) payable AbstractCallback(callbackProxy_, reactiveCallbackSender_) {
        if (initialReserve0_ == 0 || initialReserve1_ == 0) {
            revert InvalidReserve();
        }
        OWNER = msg.sender;
        EXPECTED_MODEL_HASH = expectedModelHash_;
        reserve0 = initialReserve0_;
        reserve1 = initialReserve1_;
        feeBps = DEFAULT_FEE_BPS;
    }

    /// @notice Quotes output amount and fee at the active neural policy fee tier.
    function quoteSwap(bool zeroForOne, uint256 amountIn)
        public
        view
        returns (uint256 amountOut, uint256 feePaid)
    {
        if (amountIn == 0) {
            return (0, 0);
        }
        (uint256 rIn, uint256 rOut) = zeroForOne ? (reserve0, reserve1) : (reserve1, reserve0);
        feePaid = (amountIn * uint256(feeBps)) / BPS_DENOMINATOR;
        uint256 effectiveIn = amountIn - feePaid;
        amountOut = (rOut * effectiveIn) / (rIn + effectiveIn);
    }

    /// @notice Executes a constant-product swap and emits `SwapExecuted` for Reactive Network inference.
    function swap(bool zeroForOne, uint256 amountIn) external returns (uint256 amountOut) {
        if (amountIn == 0) {
            revert ZeroAmount();
        }

        uint256 feePaid;
        (amountOut, feePaid) = quoteSwap(zeroForOne, amountIn);
        uint256 effectiveIn = amountIn - feePaid;

        uint256 rInAfter;
        uint256 rOutAfter;
        if (zeroForOne) {
            reserve0 += effectiveIn;
            reserve1 -= amountOut;
            rInAfter = reserve0;
            rOutAfter = reserve1;
        } else {
            reserve1 += effectiveIn;
            reserve0 -= amountOut;
            rInAfter = reserve1;
            rOutAfter = reserve0;
        }

        swapSeq += 1;
        lastSwapTimestamp = uint64(block.timestamp);

        emit SwapExecuted(
            msg.sender,
            zeroForOne,
            swapSeq,
            amountIn,
            amountOut,
            rInAfter,
            rOutAfter,
            feeBps,
            feePaid,
            lastSwapTimestamp
        );
    }

    /// @notice Callback invoked exclusively via Reactive Network Callback Proxy.
    /// @dev First argument `callbackSender_` is rewritten by Reactive Signer to the Reactive contract address.
    function applyNeuralFeePolicy(
        address callbackSender_,
        uint16 newFeeBps_,
        uint8 regime_,
        bytes32 modelHash_,
        uint256 sourceSwapSeq_,
        int256[3] calldata logits_
    ) external onlyServiceProvider onlyCallbackSender(callbackSender_) {
        if (modelHash_ != EXPECTED_MODEL_HASH) {
            revert ModelHashMismatch(modelHash_, EXPECTED_MODEL_HASH);
        }
        if (newFeeBps_ < MIN_FEE_BPS || newFeeBps_ > MAX_FEE_BPS) {
            revert FeeOutOfBounds(newFeeBps_);
        }
        if (regime_ > 2) {
            revert InvalidRegime(regime_);
        }
        if (sourceSwapSeq_ <= lastPolicySwapSeq) {
            revert StalePolicyUpdate(sourceSwapSeq_, lastPolicySwapSeq);
        }

        feeBps = newFeeBps_;
        currentRegime = regime_;
        lastPolicySwapSeq = sourceSwapSeq_;
        policyUpdates += 1;
        lastPolicyUpdatedAt = uint64(block.timestamp);
        _lastLogits = logits_;

        emit FeePolicyUpdated(
            newFeeBps_,
            regime_,
            modelHash_,
            sourceSwapSeq_,
            logits_[0],
            logits_[1],
            logits_[2],
            lastPolicyUpdatedAt
        );
    }

    /// @notice Pays down any Callback Proxy debt using this contract's native reserve balance.
    function coverDebt() external {
        _coverDebt();
    }

    function getLastLogits() external view returns (int256[3] memory) {
        return _lastLogits;
    }

    function getState()
        external
        view
        returns (
            uint256 _reserve0,
            uint256 _reserve1,
            uint16 _feeBps,
            uint8 _currentRegime,
            uint256 _swapSeq,
            uint256 _lastPolicySwapSeq,
            uint256 _policyUpdates,
            uint64 _lastSwapTimestamp,
            uint64 _lastPolicyUpdatedAt
        )
    {
        return (
            reserve0,
            reserve1,
            feeBps,
            currentRegime,
            swapSeq,
            lastPolicySwapSeq,
            policyUpdates,
            lastSwapTimestamp,
            lastPolicyUpdatedAt
        );
    }
}
