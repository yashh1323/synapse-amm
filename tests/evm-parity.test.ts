import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import ganache from 'ganache';
import {
  createPublicClient,
  createWalletClient,
  custom,
  decodeEventLog,
  defineChain,
  encodeFunctionData,
  getContractAddress,
  parseEther,
  toEventSelector,
  type Address,
  type Hex,
  type PublicClient,
} from 'viem';
import { privateKeyToAccount } from 'viem/accounts';

const DEPLOYER_KEY = '0x0000000000000000000000000000000000000000000000000000000000000001' as Hex;
const TRADER_KEY = '0x0000000000000000000000000000000000000000000000000000000000000002' as Hex;
const ATTACKER_KEY = '0x0000000000000000000000000000000000000000000000000000000000000003' as Hex;

const GANACHE_CHAIN = defineChain({
  id: 1337,
  name: 'Ganache Local EVM',
  nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: ['http://127.0.0.1:8545'] } },
});

async function assertTxReverts(publicClient: PublicClient, sendFn: () => Promise<Hex>) {
  let txHash: Hex;
  try {
    txHash = await sendFn();
  } catch {
    return;
  }
  const receipt = await publicClient.waitForTransactionReceipt({ hash: txHash });
  assert.equal(receipt.status, 'reverted', `Expected tx ${txHash} to revert`);
}

const ROOT = process.cwd();
const SYSTEM_ADDRESS = '0x8888888888888888888888888888888888888888' as Address;
const ORIGIN_CHAIN_ID = 84532n;
const DEST_CHAIN_ID = 84532n;
const CALLBACK_GAS_LIMIT = 500_000n;

interface Artifact {
  abi: readonly unknown[];
  bytecode: Hex;
}

interface ParityVector {
  features: [number, number, number, number, number];
  expectedRegime: number;
  expectedLabel: string;
  expectedFeeBps: number;
  expectedLogits: [number, number, number];
}

interface ParityFixture {
  modelHash: Hex;
  scale: number;
  vectors: ParityVector[];
}

async function loadArtifact(name: string): Promise<Artifact> {
  const raw = await fs.readFile(path.join(ROOT, 'artifacts', `${name}.json`), 'utf8');
  return JSON.parse(raw) as Artifact;
}

async function setupHarness() {
  const deployerAccount = privateKeyToAccount(DEPLOYER_KEY);
  const traderAccount = privateKeyToAccount(TRADER_KEY);
  const attackerAccount = privateKeyToAccount(ATTACKER_KEY);

  const provider = ganache.provider({
    logging: { quiet: true },
    chain: { chainId: 1337, vmErrorsOnRPCResponse: false },
    wallet: {
      accounts: [
        { secretKey: DEPLOYER_KEY, balance: '0x56bc75e2d63100000' },
        { secretKey: TRADER_KEY, balance: '0x56bc75e2d63100000' },
        { secretKey: ATTACKER_KEY, balance: '0x56bc75e2d63100000' },
      ],
    },
  });

  const publicClient = createPublicClient({
    chain: GANACHE_CHAIN,
    transport: custom(provider as never),
    pollingInterval: 10,
  });
  const deployer = deployerAccount.address;
  const trader = traderAccount.address;
  const attacker = attackerAccount.address;

  const deployerWallet = createWalletClient({
    account: deployerAccount,
    chain: GANACHE_CHAIN,
    transport: custom(provider as never),
  });
  const traderWallet = createWalletClient({
    account: traderAccount,
    chain: GANACHE_CHAIN,
    transport: custom(provider as never),
  });
  const attackerWallet = createWalletClient({
    account: attackerAccount,
    chain: GANACHE_CHAIN,
    transport: custom(provider as never),
  });

  const [poolArtifact, reactiveArtifact, mockSystemArtifact, mockProxyArtifact] = await Promise.all([
    loadArtifact('DynamicFeePool'),
    loadArtifact('NeuralFeeReactive'),
    loadArtifact('MockSystemContract'),
    loadArtifact('MockCallbackProxy'),
  ]);

  const fixtureRaw = await fs.readFile(path.join(ROOT, 'tests', 'parity-vectors.json'), 'utf8');
  const fixture = JSON.parse(fixtureRaw) as ParityFixture;

  // Deploy MockSystemContract first, then install its runtime bytecode at 0x8888...8888.
  const mockSysTx = await deployerWallet.deployContract({
    abi: mockSystemArtifact.abi,
    bytecode: mockSystemArtifact.bytecode,
    chain: GANACHE_CHAIN,
  });
  const mockSysReceipt = await publicClient.waitForTransactionReceipt({ hash: mockSysTx });
  assert.ok(mockSysReceipt.contractAddress);

  const systemRuntimeCode = await publicClient.getCode({ address: mockSysReceipt.contractAddress });
  assert.ok(systemRuntimeCode && systemRuntimeCode !== '0x');
  await provider.request({
    method: 'evm_setAccountCode',
    params: [SYSTEM_ADDRESS, systemRuntimeCode],
  });
  await provider.request({
    method: 'evm_setAccountBalance',
    params: [SYSTEM_ADDRESS, '0x56bc75e2d63100000'], // 100 ETH
  });

  // Deploy MockCallbackProxy.
  const proxyTx = await deployerWallet.deployContract({
    abi: mockProxyArtifact.abi,
    bytecode: mockProxyArtifact.bytecode,
    chain: GANACHE_CHAIN,
  });
  const proxyReceipt = await publicClient.waitForTransactionReceipt({ hash: proxyTx });
  const proxyAddress = proxyReceipt.contractAddress as Address;

  // Precompute deterministic CREATE addresses: pool deploys at nonce N, reactive at nonce N+1.
  const baseNonce = await publicClient.getTransactionCount({ address: deployer });
  const predictedPoolAddress = getContractAddress({ from: deployer, nonce: BigInt(baseNonce) });
  const predictedReactiveAddress = getContractAddress({ from: deployer, nonce: BigInt(baseNonce + 1) });

  const initialReserve = parseEther('1000');
  const poolTx = await deployerWallet.deployContract({
    abi: poolArtifact.abi,
    bytecode: poolArtifact.bytecode,
    args: [proxyAddress, predictedReactiveAddress, fixture.modelHash, initialReserve, initialReserve],
    value: parseEther('0.1'),
    chain: GANACHE_CHAIN,
  });
  const poolReceipt = await publicClient.waitForTransactionReceipt({ hash: poolTx });
  assert.equal(poolReceipt.contractAddress?.toLowerCase(), predictedPoolAddress.toLowerCase());

  const reactiveTx = await deployerWallet.deployContract({
    abi: reactiveArtifact.abi,
    bytecode: reactiveArtifact.bytecode,
    args: [
      ORIGIN_CHAIN_ID,
      DEST_CHAIN_ID,
      predictedPoolAddress,
      predictedPoolAddress,
      CALLBACK_GAS_LIMIT,
    ],
    value: parseEther('0.1'),
    chain: GANACHE_CHAIN,
  });
  const reactiveReceipt = await publicClient.waitForTransactionReceipt({ hash: reactiveTx });
  assert.equal(reactiveReceipt.contractAddress?.toLowerCase(), predictedReactiveAddress.toLowerCase());

  return {
    provider,
    publicClient,
    deployer,
    trader,
    attacker,
    deployerWallet,
    traderWallet,
    attackerWallet,
    poolAddress: predictedPoolAddress,
    reactiveAddress: predictedReactiveAddress,
    proxyAddress,
    poolArtifact,
    reactiveArtifact,
    mockSystemArtifact,
    mockProxyArtifact,
    fixture,
  };
}

async function relayLatestSwap(
  h: Awaited<ReturnType<typeof setupHarness>>,
  swapTxHash: Hex,
) {
  const receipt = await h.publicClient.waitForTransactionReceipt({ hash: swapTxHash });
  const swapTopic0 = toEventSelector(
    'SwapExecuted(address,bool,uint256,uint256,uint256,uint256,uint256,uint16,uint256,uint64)',
  );
  const logEntry = receipt.logs.find((l) => l.topics[0]?.toLowerCase() === swapTopic0.toLowerCase());
  assert.ok(logEntry, 'Expected SwapExecuted log in swap receipt');

  const logRecord = {
    chainId: ORIGIN_CHAIN_ID,
    contractAddress: h.poolAddress,
    topic0: BigInt(logEntry.topics[0] as Hex),
    topic1: BigInt(logEntry.topics[1] as Hex),
    topic2: BigInt(logEntry.topics[2] as Hex),
    topic3: BigInt(logEntry.topics[3] as Hex),
    data: logEntry.data,
    blockNumber: receipt.blockNumber,
    opCode: 0n,
    blockHash: BigInt(receipt.blockHash),
    txHash: BigInt(receipt.transactionHash),
    logIndex: BigInt(logEntry.logIndex),
  };

  const countBefore = await h.publicClient.readContract({
    address: SYSTEM_ADDRESS,
    abi: h.mockSystemArtifact.abi,
    functionName: 'callbackCount',
  }) as bigint;

  const reactTx = await h.deployerWallet.writeContract({
    address: SYSTEM_ADDRESS,
    abi: h.mockSystemArtifact.abi,
    functionName: 'relayLog',
    args: [h.reactiveAddress, logRecord],
    chain: GANACHE_CHAIN,
  });
  const reactReceipt = await h.publicClient.waitForTransactionReceipt({ hash: reactTx });
  assert.equal(reactReceipt.status, 'success');

  const req = await h.publicClient.readContract({
    address: SYSTEM_ADDRESS,
    abi: h.mockSystemArtifact.abi,
    functionName: 'getCallbackRequest',
    args: [countBefore],
  }) as {
    reactiveSender: Address;
    chainId: bigint;
    recipient: Address;
    gasLimit: bigint;
    payload: Hex;
  };

  const cbTx = await h.deployerWallet.writeContract({
    address: h.proxyAddress,
    abi: h.mockProxyArtifact.abi,
    functionName: 'relayCallback',
    args: [req.recipient, req.reactiveSender, req.payload],
    chain: GANACHE_CHAIN,
  });
  const cbReceipt = await h.publicClient.waitForTransactionReceipt({ hash: cbTx });
  assert.equal(cbReceipt.status, 'success');

  const inferenceLog = reactReceipt.logs
    .map((l) => {
      try {
        return decodeEventLog({ abi: h.reactiveArtifact.abi, data: l.data, topics: l.topics });
      } catch {
        return null;
      }
    })
    .find((d) => d?.eventName === 'NeuralInferenceComputed');

  return { reactReceipt, cbReceipt, inferenceLog };
}

test('Rust <-> Solidity bit-for-bit parity across all 100 golden vectors & MODEL_HASH commitment', async (t) => {
  const h = await setupHarness();
  t.after(async () => {
    await h.provider.disconnect();
  });

  const [matches, computed, expected] = await h.publicClient.readContract({
    address: h.reactiveAddress,
    abi: h.reactiveArtifact.abi,
    functionName: 'verifyModelIntegrity',
  }) as [boolean, Hex, Hex];

  assert.equal(matches, true, 'NeuralWeights.computeModelHash() must equal MODEL_HASH');
  assert.equal(computed.toLowerCase(), h.fixture.modelHash.toLowerCase());
  assert.equal(expected.toLowerCase(), h.fixture.modelHash.toLowerCase());

  const subscribed = await h.publicClient.readContract({
    address: h.reactiveAddress,
    abi: h.reactiveArtifact.abi,
    functionName: 'subscribed',
  }) as boolean;
  assert.equal(subscribed, true, 'Reactive constructor must subscribe when 0x8888...8888 is present');

  const subCount = await h.publicClient.readContract({
    address: SYSTEM_ADDRESS,
    abi: h.mockSystemArtifact.abi,
    functionName: 'subscriptionCount',
  }) as bigint;
  assert.equal(subCount, 1n);

  assert.equal(h.fixture.vectors.length, 100);
  for (let i = 0; i < h.fixture.vectors.length; i += 1) {
    const vec = h.fixture.vectors[i];
    const [regime, feeBps, logits, modelHash] = await h.publicClient.readContract({
      address: h.reactiveAddress,
      abi: h.reactiveArtifact.abi,
      functionName: 'previewInference',
      args: [vec.features.map((n) => BigInt(n))],
    }) as [number, number, [bigint, bigint, bigint], Hex];

    assert.equal(regime, vec.expectedRegime, `Vector ${i} regime mismatch`);
    assert.equal(feeBps, vec.expectedFeeBps, `Vector ${i} feeBps mismatch`);
    assert.deepEqual(
      logits.map((v) => Number(v)),
      vec.expectedLogits,
      `Vector ${i} logits mismatch`,
    );
    assert.equal(modelHash.toLowerCase(), h.fixture.modelHash.toLowerCase());
  }
});

test('Authorization, model-hash tampering, fee bounds, and anti-replay checks', async (t) => {
  const h = await setupHarness();
  t.after(async () => {
    await h.provider.disconnect();
  });

  const validPayload = encodeFunctionData({
    abi: h.poolArtifact.abi,
    functionName: 'applyNeuralFeePolicy',
    args: [h.reactiveAddress, 100, 2, h.fixture.modelHash, 1n, [0n, 0n, 100n]],
  });

  // 1. Direct attacker call to DynamicFeePool callback must revert (NotAuthorized).
  await assertTxReverts(h.publicClient, () =>
    h.attackerWallet.writeContract({
      address: h.poolAddress,
      abi: h.poolArtifact.abi,
      functionName: 'applyNeuralFeePolicy',
      args: [h.reactiveAddress, 100, 2, h.fixture.modelHash, 1n, [0n, 0n, 100n]],
      chain: GANACHE_CHAIN,
    }),
  );

  // 2. Spoofed callbackSender through proxy must revert (CallbackNotAuthorized).
  await assertTxReverts(h.publicClient, () =>
    h.deployerWallet.writeContract({
      address: h.proxyAddress,
      abi: h.mockProxyArtifact.abi,
      functionName: 'relayCallback',
      args: [h.poolAddress, h.attacker, validPayload],
      chain: GANACHE_CHAIN,
    }),
  );

  // 3. Direct attacker call to NeuralFeeReactive.react() must revert (NotAuthorized).
  await assertTxReverts(h.publicClient, () =>
    h.attackerWallet.writeContract({
      address: h.reactiveAddress,
      abi: h.reactiveArtifact.abi,
      functionName: 'react',
      args: [
        {
          chainId: ORIGIN_CHAIN_ID,
          contractAddress: h.poolAddress,
          topic0: 0n,
          topic1: 0n,
          topic2: 0n,
          topic3: 1n,
          data: '0x',
          blockNumber: 1n,
          opCode: 0n,
          blockHash: 0n,
          txHash: 0n,
          logIndex: 0n,
        },
      ],
      chain: GANACHE_CHAIN,
    }),
  );

  // 4. Out-of-bounds fee or mismatched model hash must revert even from authorized callbackSender.
  const badFeePayload = encodeFunctionData({
    abi: h.poolArtifact.abi,
    functionName: 'applyNeuralFeePolicy',
    args: [h.reactiveAddress, 150, 2, h.fixture.modelHash, 1n, [0n, 0n, 100n]],
  });
  await assertTxReverts(h.publicClient, () =>
    h.deployerWallet.writeContract({
      address: h.proxyAddress,
      abi: h.mockProxyArtifact.abi,
      functionName: 'relayCallback',
      args: [h.poolAddress, h.reactiveAddress, badFeePayload],
      chain: GANACHE_CHAIN,
    }),
  );

  const badHash = ('0x' + '11'.repeat(32)) as Hex;
  const badHashPayload = encodeFunctionData({
    abi: h.poolArtifact.abi,
    functionName: 'applyNeuralFeePolicy',
    args: [h.reactiveAddress, 100, 2, badHash, 1n, [0n, 0n, 100n]],
  });
  await assertTxReverts(h.publicClient, () =>
    h.deployerWallet.writeContract({
      address: h.proxyAddress,
      abi: h.mockProxyArtifact.abi,
      functionName: 'relayCallback',
      args: [h.poolAddress, h.reactiveAddress, badHashPayload],
      chain: GANACHE_CHAIN,
    }),
  );

  // 5. Valid swap + relay updates swapSeq=1, and replaying sequence 1 must revert.
  const txGood = await h.traderWallet.writeContract({
    address: h.poolAddress,
    abi: h.poolArtifact.abi,
    functionName: 'swap',
    args: [true, parseEther('2')],
    chain: GANACHE_CHAIN,
  });
  await relayLatestSwap(h, txGood);

  await assertTxReverts(h.publicClient, () =>
    h.deployerWallet.writeContract({
      address: h.proxyAddress,
      abi: h.mockProxyArtifact.abi,
      functionName: 'relayCallback',
      args: [h.poolAddress, h.reactiveAddress, validPayload],
      chain: GANACHE_CHAIN,
    }),
  );
});

test('Full closed-loop adaptation across Calm Retail (5 bps) -> Volatile Skew (35 bps) -> Toxic MEV Burst (100 bps)', async (t) => {
  const h = await setupHarness();
  t.after(async () => {
    await h.provider.disconnect();
  });

  const initialFee = await h.publicClient.readContract({
    address: h.poolAddress,
    abi: h.poolArtifact.abi,
    functionName: 'feeBps',
  });
  assert.equal(initialFee, 30, 'Initial baseline fee must be 30 bps');

  // Phase 1: Calm retail alternating swaps (10s apart) -> 5 bps.
  for (let i = 0; i < 3; i += 1) {
    await h.provider.request({ method: 'evm_increaseTime', params: [10] });
    const tx = await h.traderWallet.writeContract({
      address: h.poolAddress,
      abi: h.poolArtifact.abi,
      functionName: 'swap',
      args: [i % 2 === 0, parseEther('5')], // 0.5% of 1000 ETH pool
      chain: GANACHE_CHAIN,
    });
    await relayLatestSwap(h, tx);
  }
  const calmFee = await h.publicClient.readContract({
    address: h.poolAddress,
    abi: h.poolArtifact.abi,
    functionName: 'feeBps',
  });
  assert.equal(calmFee, 5, 'Calm retail flow must lower pool fee to 5 bps');

  // Phase 2: Volatile skewed flow (6% swaps every 2s, biased buy flow) -> 35 bps.
  const volatileDirs = [true, true, false, true];
  for (let i = 0; i < volatileDirs.length; i += 1) {
    await h.provider.request({ method: 'evm_increaseTime', params: [2] });
    const tx = await h.traderWallet.writeContract({
      address: h.poolAddress,
      abi: h.poolArtifact.abi,
      functionName: 'swap',
      args: [volatileDirs[i], parseEther('60')],
      chain: GANACHE_CHAIN,
    });
    await relayLatestSwap(h, tx);
  }
  const volatileFee = await h.publicClient.readContract({
    address: h.poolAddress,
    abi: h.poolArtifact.abi,
    functionName: 'feeBps',
  });
  assert.equal(volatileFee, 35, 'Volatile skewed flow must raise pool fee to 35 bps');

  // Phase 3: Toxic MEV one-sided burst (rapid large buys within same timestamps) -> 100 bps.
  for (let i = 0; i < 5; i += 1) {
    const tx = await h.traderWallet.writeContract({
      address: h.poolAddress,
      abi: h.poolArtifact.abi,
      functionName: 'swap',
      args: [true, parseEther('150')],
      chain: GANACHE_CHAIN,
    });
    await relayLatestSwap(h, tx);
  }
  const toxicFee = await h.publicClient.readContract({
    address: h.poolAddress,
    abi: h.poolArtifact.abi,
    functionName: 'feeBps',
  });
  assert.equal(toxicFee, 100, 'Toxic one-sided MEV burst must surge fee defensively to 100 bps');
});
