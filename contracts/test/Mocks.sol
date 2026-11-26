// SPDX-License-Identifier: MIT
pragma solidity ^0.8.29;

import {IReactive} from "../lib/reactive-lib-omni/src/interfaces/IReactive.sol";
import {ISystemContract} from "../lib/reactive-lib-omni/src/interfaces/ISystemContract.sol";

/// @title MockSystemContract
/// @notice Local EVM harness stubbing Reactive Omni `0x8888...8888` subscription & callback dispatch.
contract MockSystemContract is ISystemContract {
    struct Subscription {
        address subscriber;
        uint256 chainId;
        address target;
        uint256 topic0;
    }

    struct CallbackRequest {
        address reactiveSender;
        uint256 chainId;
        address recipient;
        uint64 gasLimit;
        bytes payload;
    }

    Subscription[] public subscriptions;
    CallbackRequest[] public callbackRequests;
    mapping(address => uint256) public debts;

    event SubscriptionRegistered(address indexed subscriber, uint256 indexed chainId, address indexed target, uint256 topic0);
    event CallbackRequested(address indexed reactiveSender, uint256 indexed chainId, address indexed recipient, bytes payload);

    receive() external payable {}

    function depositTo(address) external payable {}

    function debt(address account) external view override returns (uint256) {
        return debts[account];
    }

    function setDebt(address account, uint256 amount) external {
        debts[account] = amount;
    }

    function subscribe(
        uint256 chainId_,
        address contract_,
        uint256 topic0_,
        uint256,
        uint256,
        uint256
    ) external override {
        subscriptions.push(Subscription(msg.sender, chainId_, contract_, topic0_));
        emit SubscriptionRegistered(msg.sender, chainId_, contract_, topic0_);
    }

    function unsubscribe(uint256, address, uint256, uint256, uint256, uint256) external override {}

    function requestCallback(CallbackVersion, bytes memory) external pure override {}

    function requestCallbackV_1_0(CallbackConfiguration_V_1_0 memory config_) external override {
        callbackRequests.push(
            CallbackRequest(msg.sender, config_.chainId, config_.recipient, config_.gasLimit, config_.payload)
        );
        emit CallbackRequested(msg.sender, config_.chainId, config_.recipient, config_.payload);
    }

    function relayLog(address payable reactiveContract, IReactive.LogRecord calldata log_) external {
        IReactive(reactiveContract).react(log_);
    }

    function callbackCount() external view returns (uint256) {
        return callbackRequests.length;
    }

    function subscriptionCount() external view returns (uint256) {
        return subscriptions.length;
    }

    function getCallbackRequest(uint256 index) external view returns (CallbackRequest memory) {
        return callbackRequests[index];
    }
}

/// @title MockCallbackProxy
/// @notice Local EVM harness stubbing destination chain Reactive Callback Proxy (`0x476F...3585`).
contract MockCallbackProxy {
    mapping(address => uint256) public debts;

    receive() external payable {}

    function depositTo(address) external payable {}

    function debt(address account) external view returns (uint256) {
        return debts[account];
    }

    /// @notice Mimics Reactive Signer: overwrites slot 0 (first ABI address argument) with `reactiveSender_`.
    function relayCallback(address destination_, address reactiveSender_, bytes calldata payload_) external {
        bytes memory patched = new bytes(payload_.length);
        for (uint256 i = 0; i < payload_.length; ++i) {
            patched[i] = payload_[i];
        }
        // First 4 bytes are selector; bytes [4..36] encode first `address` argument.
        bytes32 encodedSender = bytes32(uint256(uint160(reactiveSender_)));
        assembly {
            mstore(add(add(patched, 32), 4), encodedSender)
        }
        (bool ok, bytes memory ret) = destination_.call(patched);
        if (!ok) {
            assembly {
                revert(add(ret, 32), mload(ret))
            }
        }
    }
}
