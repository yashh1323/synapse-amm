import fs from 'node:fs/promises';
import path from 'node:path';
import {
  createPublicClient,
  createWalletClient,
  defineChain,
  formatEther,
  getContractAddress,
  http,
  parseAbi,
  parseAbiItem,
  parseEther,
} from 'viem';
import { privateKeyToAccount } from 'viem/accounts';

const ROOT = process.cwd();
const WALLET_PATH = path.join(ROOT, '.deployer.local.json');
const DEPLOYMENT_PATH = path.join(ROOT, '.deployment.local.json');
const WEB_DEPLOYMENT_PATH = path.join(ROOT, 'web/src/generated/live-deployment.json');

const BASE_SEPOLIA_RPC = 'https://sepolia.base.org';
const LASNA_RPC = 'https://lasna-rpc.rnk.dev/';
const BASE_CALLBACK_PROXY = '0x476F44b11F5C942c58f4c8E3d0300E5710743585';
const BASE_LREACT_FAUCET = '0x2afaFD298b23b62760711756088F75B7409f5967';
const CALLBACK_GAS_LIMIT = 500_000n;

const baseSepolia = defineChain({
  id: 84532,
  name: 'Base Sepolia',
  nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: [BASE_SEPOLIA_RPC] } },
  blockExplorers: { default: { name: 'BaseScan Sepolia', url: 'https://sepolia.basescan.org' } },
});

const lasnaOmni = defineChain({
  id: 5318007,
  name: 'Reactive Lasna',
  nativeCurrency: { name: 'Reactive', symbol: 'lREACT', decimals: 18 },
  rpcUrls: { default: { http: [LASNA_RPC] } },
  blockExplorers: { default: { name: 'ReactScan Lasna', url: 'https://lasna.reactscan.net' } },
});

const FAUCET_ABI = parseAbi(['function request(address receiver) payable']);
const PROXY_ABI = parseAbi(['function depositTo(address target) payable']);

const NEURAL_INFERENCE_EVENT = parseAbiItem(
  'event NeuralInferenceComputed(uint256 indexed swapSeq, uint8 indexed regime, uint16 feeBps, bytes32 modelHash, int256[5] features, int256[3] logits)',
);
const FEE_POLICY_UPDATED_EVENT = parseAbiItem(
  'event FeePolicyUpdated(uint16 newFeeBps, uint8 indexed regime, bytes32 indexed modelHash, uint256 indexed sourceSwapSeq, int256 logitCalm, int256 logitVolatile, int256 logitToxic, uint64 updatedAt)',
);

async function loadArtifact(name) {
  const raw = await fs.readFile(path.join(ROOT, 'artifacts', `${name}.json`), 'utf8');
  return JSON.parse(raw);
}

async function waitForLasnaBalance(lasnaClient, address, minBalance) {
  const started = Date.now();
  while (Date.now() - started < 90_000) {
    const bal = await lasnaClient.getBalance({ address });
    if (bal >= minBalance) return bal;
    await new Promise((r) => setTimeout(r, 3000));
  }
  return await lasnaClient.getBalance({ address });
}

async function pollForPolicyUpdate(baseClient, poolAddress, poolAbi, minSeq, timeoutMs = 120_000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    const [lastPolicySwapSeq, feeBps, currentRegime, policyUpdates] = await Promise.all([
      baseClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'lastPolicySwapSeq' }),
      baseClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'feeBps' }),
      baseClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'currentRegime' }),
      baseClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'policyUpdates' }),
    ]);
    if (lastPolicySwapSeq >= minSeq) {
      return { lastPolicySwapSeq, feeBps, currentRegime, policyUpdates };
    }
    await new Promise((r) => setTimeout(r, 2500));
  }
  return null;
}

async function main() {
  const walletData = JSON.parse(await fs.readFile(WALLET_PATH, 'utf8'));
  const account = privateKeyToAccount(walletData.privateKey);
  const parityData = JSON.parse(await fs.readFile(path.join(ROOT, 'tests/parity-vectors.json'), 'utf8'));
  const [poolArtifact, reactiveArtifact] = await Promise.all([
    loadArtifact('DynamicFeePool'),
    loadArtifact('NeuralFeeReactive'),
  ]);

  const basePublic = createPublicClient({ chain: baseSepolia, transport: http(BASE_SEPOLIA_RPC) });
  const baseWallet = createWalletClient({ account, chain: baseSepolia, transport: http(BASE_SEPOLIA_RPC) });
  const lasnaPublic = createPublicClient({ chain: lasnaOmni, transport: http(LASNA_RPC) });
  const lasnaWallet = createWalletClient({ account, chain: lasnaOmni, transport: http(LASNA_RPC) });

  const baseBal = await basePublic.getBalance({ address: account.address });
  let lasnaBal = await lasnaPublic.getBalance({ address: account.address });
  console.log(`Deployer: ${account.address}`);
  console.log(`Initial Base Sepolia ETH : ${formatEther(baseBal)}`);
  console.log(`Initial Lasna lREACT     : ${formatEther(lasnaBal)}`);

  if (baseBal < parseEther('0.02')) {
    throw new Error(`Need at least 0.02 Base Sepolia ETH at ${account.address} (currently ${formatEther(baseBal)})`);
  }

  const highTier = baseBal >= parseEther('0.03');
  const faucetEth = highTier ? parseEther('0.015') : parseEther('0.01');
  const poolReserveEth = highTier ? parseEther('0.005') : parseEther('0.003');
  const proxyReserveEth = highTier ? parseEther('0.005') : parseEther('0.003');
  const minLasnaTarget = highTier ? parseEther('0.8') : parseEther('0.5');
  const reactiveFunding = highTier ? parseEther('0.6') : parseEther('0.4');

  let faucetTx = null;
  if (lasnaBal < minLasnaTarget) {
    console.log(`Requesting lREACT via Base Sepolia lREACT Faucet (${formatEther(faucetEth)} ETH)...`);
    faucetTx = await baseWallet.writeContract({
      address: BASE_LREACT_FAUCET,
      abi: FAUCET_ABI,
      functionName: 'request',
      args: [account.address],
      value: faucetEth,
    });
    await basePublic.waitForTransactionReceipt({ hash: faucetTx });
    console.log(`Faucet tx confirmed on Base Sepolia: ${faucetTx}`);
    lasnaBal = await waitForLasnaBalance(lasnaPublic, account.address, minLasnaTarget);
    console.log(`Lasna lREACT balance after bridge: ${formatEther(lasnaBal)}`);
  }

  const [baseNonce, lasnaNonce] = await Promise.all([
    basePublic.getTransactionCount({ address: account.address }),
    lasnaPublic.getTransactionCount({ address: account.address }),
  ]);

  const predictedPool = getContractAddress({ from: account.address, nonce: BigInt(baseNonce) });
  const predictedReactive = getContractAddress({ from: account.address, nonce: BigInt(lasnaNonce) });

  console.log(`Deploying DynamicFeePool on Base Sepolia -> ${predictedPool}`);
  const deployPoolTx = await baseWallet.deployContract({
    abi: poolArtifact.abi,
    bytecode: poolArtifact.bytecode,
    args: [BASE_CALLBACK_PROXY, predictedReactive, parityData.modelHash, parseEther('1000'), parseEther('1000')],
    value: poolReserveEth,
  });
  const poolReceipt = await basePublic.waitForTransactionReceipt({ hash: deployPoolTx });
  const poolAddress = poolReceipt.contractAddress;

  let fundProxyTx = null;
  console.log(`Funding Base Callback Proxy reserve (${formatEther(proxyReserveEth)} ETH) for ${poolAddress}...`);
  try {
    fundProxyTx = await baseWallet.writeContract({
      address: BASE_CALLBACK_PROXY,
      abi: PROXY_ABI,
      functionName: 'depositTo',
      args: [poolAddress],
      value: proxyReserveEth,
    });
    await basePublic.waitForTransactionReceipt({ hash: fundProxyTx });
    console.log(`Proxy reserve funded: ${fundProxyTx}`);
  } catch (err) {
    console.warn(`Skipped optional proxy.depositTo (pool holds ${formatEther(poolReserveEth)} ETH directly): ${err.shortMessage || err.message}`);
  }

  console.log(`Deploying NeuralFeeReactive on Lasna -> ${predictedReactive}`);
  const deployReactiveTx = await lasnaWallet.deployContract({
    abi: reactiveArtifact.abi,
    bytecode: reactiveArtifact.bytecode,
    args: [84532n, 84532n, poolAddress, poolAddress, CALLBACK_GAS_LIMIT],
    value: reactiveFunding,
  });
  const reactiveReceipt = await lasnaPublic.waitForTransactionReceipt({ hash: deployReactiveTx });
  const reactiveAddress = reactiveReceipt.contractAddress;

  console.log('Executing live Toxic MEV burst demonstration swaps on Base Sepolia...');
  const swapTxs = [];
  for (let i = 0; i < 4; i += 1) {
    const swapTx = await baseWallet.writeContract({
      address: poolAddress,
      abi: poolArtifact.abi,
      functionName: 'swap',
      args: [true, parseEther('150')],
    });
    await basePublic.waitForTransactionReceipt({ hash: swapTx });
    swapTxs.push(swapTx);
    console.log(`Swap #${i + 1} tx: ${swapTx}`);
  }

  console.log('Waiting for Reactive Lasna inference & Base Sepolia callback update...');
  const callbackState = await pollForPolicyUpdate(basePublic, poolAddress, poolArtifact.abi, 1n);

  const [reactiveLogs, callbackLogs] = await Promise.all([
    lasnaPublic
      .getLogs({
        address: reactiveAddress,
        event: NEURAL_INFERENCE_EVENT,
        fromBlock: reactiveReceipt.blockNumber,
        toBlock: 'latest',
      })
      .catch(() => []),
    basePublic
      .getLogs({
        address: poolAddress,
        event: FEE_POLICY_UPDATED_EVENT,
        fromBlock: poolReceipt.blockNumber,
        toBlock: 'latest',
      })
      .catch(() => []),
  ]);

  const reactiveTxs = [...new Set(reactiveLogs.map((log) => log.transactionHash))];
  const callbackTxs = [...new Set(callbackLogs.map((log) => log.transactionHash))];

  const summary = {
    status: callbackState ? 'live_verified' : 'deployed_pending_callback',
    networkOrigin: 'Base Sepolia (84532)',
    networkReactive: 'Reactive Lasna (5318007)',
    deployer: account.address,
    modelHash: parityData.modelHash,
    poolAddress,
    reactiveAddress,
    callbackProxy: BASE_CALLBACK_PROXY,
    txs: {
      faucetTx,
      deployPoolTx,
      fundProxyTx,
      deployReactiveTx,
      swapTxs,
      reactiveTxs,
      callbackTxs,
    },
    explorers: {
      poolContract: `https://sepolia.basescan.org/address/${poolAddress}`,
      reactiveContract: `https://lasna.reactscan.net/address/${reactiveAddress}`,
      originSwapTx: swapTxs[0] ? `https://sepolia.basescan.org/tx/${swapTxs[0]}` : null,
      reactiveInferenceTx: reactiveTxs[0] ? `https://lasna.reactscan.net/tx/${reactiveTxs[0]}` : null,
      destinationCallbackTx: callbackTxs[0] ? `https://sepolia.basescan.org/tx/${callbackTxs[0]}` : null,
    },
    callbackState: callbackState
      ? {
          lastPolicySwapSeq: callbackState.lastPolicySwapSeq.toString(),
          feeBps: Number(callbackState.feeBps),
          currentRegime: Number(callbackState.currentRegime),
          policyUpdates: callbackState.policyUpdates.toString(),
        }
      : null,
    deployedAt: new Date().toISOString(),
  };

  await fs.writeFile(DEPLOYMENT_PATH, JSON.stringify(summary, null, 2), 'utf8');
  await fs.mkdir(path.dirname(WEB_DEPLOYMENT_PATH), { recursive: true });
  await fs.writeFile(WEB_DEPLOYMENT_PATH, JSON.stringify(summary, null, 2), 'utf8');
  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
