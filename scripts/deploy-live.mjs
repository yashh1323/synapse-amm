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
const ETH_SEPOLIA_RPC = 'https://ethereum-sepolia-rpc.publicnode.com';
const LASNA_RPC = 'https://lasna-rpc.rnk.dev/';

const BASE_CALLBACK_PROXY = '0x476F44b11F5C942c58f4c8E3d0300E5710743585';
const BASE_LREACT_FAUCET = '0x2afaFD298b23b62760711756088F75B7409f5967';
const ETH_CALLBACK_PROXY = '0xAa14d9Cd0f788Ca23d11805986C1d8bd035D23b4';
const ETH_LREACT_FAUCET = '0x9b9BB25f1A81078C544C829c5EB7822d747Cf434';
const CALLBACK_GAS_LIMIT = 1_500_000n;

const baseSepolia = defineChain({
  id: 84532,
  name: 'Base Sepolia',
  nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: [BASE_SEPOLIA_RPC] } },
  blockExplorers: { default: { name: 'BaseScan Sepolia', url: 'https://sepolia.basescan.org' } },
});

const ethSepolia = defineChain({
  id: 11155111,
  name: 'Ethereum Sepolia',
  nativeCurrency: { name: 'Sepolia Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: [ETH_SEPOLIA_RPC] } },
  blockExplorers: { default: { name: 'Etherscan Sepolia', url: 'https://sepolia.etherscan.io' } },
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

async function pollForPolicyUpdate(originClient, poolAddress, poolAbi, minSeq, timeoutMs = 120_000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    const [lastPolicySwapSeq, feeBps, currentRegime, policyUpdates] = await Promise.all([
      originClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'lastPolicySwapSeq' }),
      originClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'feeBps' }),
      originClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'currentRegime' }),
      originClient.readContract({ address: poolAddress, abi: poolAbi, functionName: 'policyUpdates' }),
    ]);
    if (lastPolicySwapSeq >= minSeq) {
      return { lastPolicySwapSeq, feeBps, currentRegime, policyUpdates };
    }
    await new Promise((r) => setTimeout(r, 2500));
  }
  return null;
}

function selectDeploymentPlan(baseBal, ethBal, lasnaBal) {
  if (baseBal >= parseEther('0.009')) {
    const high = baseBal >= parseEther('0.03');
    const med = baseBal >= parseEther('0.02');
    return {
      mode: 'base-sepolia-primary',
      originChain: baseSepolia,
      originRpc: BASE_SEPOLIA_RPC,
      callbackProxy: BASE_CALLBACK_PROXY,
      explorerBase: 'https://sepolia.basescan.org',
      faucetChain: baseSepolia,
      faucetRpc: BASE_SEPOLIA_RPC,
      faucetContract: BASE_LREACT_FAUCET,
      faucetEth: high ? parseEther('0.015') : med ? parseEther('0.01') : parseEther('0.005'),
      poolReserveEth: high ? parseEther('0.005') : med ? parseEther('0.003') : parseEther('0.002'),
      proxyReserveEth: high ? parseEther('0.005') : med ? parseEther('0.003') : parseEther('0.002'),
      minLasnaTarget: high ? parseEther('0.8') : med ? parseEther('0.5') : parseEther('0.35'),
      reactiveFunding: high ? parseEther('0.6') : med ? parseEther('0.4') : parseEther('0.3'),
    };
  }

  if (baseBal >= parseEther('0.00008') && (ethBal >= parseEther('0.015') || lasnaBal >= parseEther('0.5'))) {
    return {
      mode: 'hybrid-l1-faucet-to-base-sepolia',
      originChain: baseSepolia,
      originRpc: BASE_SEPOLIA_RPC,
      callbackProxy: BASE_CALLBACK_PROXY,
      explorerBase: 'https://sepolia.basescan.org',
      faucetChain: ethSepolia,
      faucetRpc: ETH_SEPOLIA_RPC,
      faucetContract: ETH_LREACT_FAUCET,
      faucetEth: parseEther('0.015'),
      poolReserveEth: parseEther('0.00004'),
      proxyReserveEth: parseEther('0.00003'),
      minLasnaTarget: parseEther('0.5'),
      reactiveFunding: parseEther('0.45'),
    };
  }

  if (ethBal >= parseEther('0.02') || (ethBal >= parseEther('0.006') && lasnaBal >= parseEther('0.45'))) {
    const hasExistingLasna = lasnaBal >= parseEther('0.45');
    return {
      mode: 'ethereum-sepolia-primary',
      originChain: ethSepolia,
      originRpc: ETH_SEPOLIA_RPC,
      callbackProxy: ETH_CALLBACK_PROXY,
      explorerBase: 'https://sepolia.etherscan.io',
      faucetChain: ethSepolia,
      faucetRpc: ETH_SEPOLIA_RPC,
      faucetContract: ETH_LREACT_FAUCET,
      faucetEth: parseEther('0.015'),
      poolReserveEth: parseEther('0.003'),
      proxyReserveEth: parseEther('0.003'),
      minLasnaTarget: hasExistingLasna ? parseEther('0.45') : parseEther('0.8'),
      reactiveFunding: hasExistingLasna ? parseEther('0.35') : parseEther('0.6'),
    };
  }

  throw new Error(
    `Insufficient testnet balances for ${accountLabel(baseBal, ethBal, lasnaBal)}. ` +
      'Need >= 0.009 Base Sepolia ETH, OR >= 0.02 Ethereum Sepolia ETH (e.g. Google Cloud Web3 Faucet), ' +
      'OR >= 0.00008 Base Sepolia ETH + >= 0.015 Ethereum Sepolia ETH.',
  );
}

function accountLabel(baseBal, ethBal, lasnaBal) {
  return `Base=${formatEther(baseBal)} ETH, Sepolia=${formatEther(ethBal)} ETH, Lasna=${formatEther(lasnaBal)} lREACT`;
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
  const ethPublic = createPublicClient({ chain: ethSepolia, transport: http(ETH_SEPOLIA_RPC) });
  const lasnaPublic = createPublicClient({ chain: lasnaOmni, transport: http(LASNA_RPC) });
  const lasnaWallet = createWalletClient({ account, chain: lasnaOmni, transport: http(LASNA_RPC) });

  const [baseBal, ethBal] = await Promise.all([
    basePublic.getBalance({ address: account.address }),
    ethPublic.getBalance({ address: account.address }),
  ]);
  let lasnaBal = await lasnaPublic.getBalance({ address: account.address });

  console.log(`Deployer: ${account.address}`);
  console.log(`Initial balances -> ${accountLabel(baseBal, ethBal, lasnaBal)}`);

  const plan = selectDeploymentPlan(baseBal, ethBal, lasnaBal);
  console.log(`Selected deployment mode: ${plan.mode} (Origin: ${plan.originChain.name})`);

  const originPublic = createPublicClient({ chain: plan.originChain, transport: http(plan.originRpc) });
  const originWallet = createWalletClient({ account, chain: plan.originChain, transport: http(plan.originRpc) });
  const faucetPublic = createPublicClient({ chain: plan.faucetChain, transport: http(plan.faucetRpc) });
  const faucetWallet = createWalletClient({ account, chain: plan.faucetChain, transport: http(plan.faucetRpc) });

  let faucetTx = null;
  if (lasnaBal < plan.minLasnaTarget) {
    console.log(
      `Requesting lREACT on ${plan.faucetChain.name} (${formatEther(plan.faucetEth)} ETH -> ${plan.faucetContract})...`,
    );
    faucetTx = await faucetWallet.writeContract({
      address: plan.faucetContract,
      abi: FAUCET_ABI,
      functionName: 'request',
      args: [account.address],
      value: plan.faucetEth,
    });
    await faucetPublic.waitForTransactionReceipt({ hash: faucetTx });
    console.log(`Faucet tx confirmed on ${plan.faucetChain.name}: ${faucetTx}`);
    lasnaBal = await waitForLasnaBalance(lasnaPublic, account.address, plan.minLasnaTarget);
    console.log(`Lasna lREACT balance after bridge: ${formatEther(lasnaBal)}`);
  }

  const [originNonce, lasnaNonce] = await Promise.all([
    originPublic.getTransactionCount({ address: account.address }),
    lasnaPublic.getTransactionCount({ address: account.address }),
  ]);

  const predictedPool = getContractAddress({ from: account.address, nonce: BigInt(originNonce) });
  const predictedReactive = getContractAddress({ from: account.address, nonce: BigInt(lasnaNonce) });

  const reusePoolIdx = process.argv.indexOf('--pool');
  const existingPoolAddress = reusePoolIdx >= 0 ? process.argv[reusePoolIdx + 1] : null;

  let deployPoolTx = null;
  let fundProxyTx = null;
  let poolAddress = existingPoolAddress;
  let poolBlockStart = await originPublic.getBlockNumber();

  if (existingPoolAddress) {
    console.log(`Reusing existing DynamicFeePool on ${plan.originChain.name} -> ${existingPoolAddress}`);
    const existingSender = await originPublic.readContract({
      address: existingPoolAddress,
      abi: poolArtifact.abi,
      functionName: '_CALLBACK_SENDER',
    });
    if (existingSender.toLowerCase() !== predictedReactive.toLowerCase()) {
      throw new Error(
        `Existing pool expects callback sender ${existingSender}, but predicted Lasna nonce ${lasnaNonce} gives ${predictedReactive}`,
      );
    }
    const latestBlock = await originPublic.getBlockNumber();
    poolBlockStart = latestBlock > 50n ? latestBlock - 50n : 0n;
  } else {
    console.log(`Deploying DynamicFeePool on ${plan.originChain.name} -> ${predictedPool}`);
    deployPoolTx = await originWallet.deployContract({
      abi: poolArtifact.abi,
      bytecode: poolArtifact.bytecode,
      args: [plan.callbackProxy, predictedReactive, parityData.modelHash, parseEther('1000'), parseEther('1000')],
      value: plan.poolReserveEth,
    });
    const poolReceipt = await originPublic.waitForTransactionReceipt({ hash: deployPoolTx });
    poolAddress = poolReceipt.contractAddress;
    poolBlockStart = poolReceipt.blockNumber;

    console.log(`Funding Callback Proxy reserve (${formatEther(plan.proxyReserveEth)} ETH) for ${poolAddress}...`);
    try {
      fundProxyTx = await originWallet.writeContract({
        address: plan.callbackProxy,
        abi: PROXY_ABI,
        functionName: 'depositTo',
        args: [poolAddress],
        value: plan.proxyReserveEth,
      });
      await originPublic.waitForTransactionReceipt({ hash: fundProxyTx });
      console.log(`Proxy reserve funded: ${fundProxyTx}`);
    } catch (err) {
      console.warn(
        `Skipped optional proxy.depositTo (pool holds ${formatEther(plan.poolReserveEth)} ETH directly): ${err.shortMessage || err.message}`,
      );
    }
  }

  const lasnaGasPrice = await lasnaPublic.getGasPrice();
  const maxPriorityFeePerGas = 1_000_000_000n;
  const maxFeePerGas = lasnaGasPrice + maxPriorityFeePerGas * 2n;

  console.log(`Deploying NeuralFeeReactive on Lasna (chain ${plan.originChain.id}) -> ${predictedReactive}`);
  const deployReactiveTx = await lasnaWallet.deployContract({
    abi: reactiveArtifact.abi,
    bytecode: reactiveArtifact.bytecode,
    args: [
      BigInt(plan.originChain.id),
      BigInt(plan.originChain.id),
      poolAddress,
      poolAddress,
      CALLBACK_GAS_LIMIT,
    ],
    value: plan.reactiveFunding,
    maxFeePerGas,
    maxPriorityFeePerGas,
  });
  const reactiveReceipt = await lasnaPublic.waitForTransactionReceipt({ hash: deployReactiveTx });
  const reactiveAddress = reactiveReceipt.contractAddress;

  console.log(`Executing live 3-regime demonstration swaps on ${plan.originChain.name}...`);
  const swapInputs = [
    { label: 'Calm retail (5 ETH)', amount: parseEther('5') },
    { label: 'Volatile skew (150 ETH)', amount: parseEther('150') },
    { label: 'Toxic escalation (180 ETH)', amount: parseEther('180') },
    { label: 'Toxic MEV burst #1 (180 ETH)', amount: parseEther('180') },
    { label: 'Toxic MEV burst #2 (180 ETH)', amount: parseEther('180') },
  ];
  const swapTxs = [];
  for (let i = 0; i < swapInputs.length; i += 1) {
    const swapTx = await originWallet.writeContract({
      address: poolAddress,
      abi: poolArtifact.abi,
      functionName: 'swap',
      args: [true, swapInputs[i].amount],
      gas: 400_000n,
    });
    const r = await originPublic.waitForTransactionReceipt({ hash: swapTx });
    if (r.status !== 'success') {
      throw new Error(`Swap #${i + 1} (${swapInputs[i].label}) reverted: ${swapTx}`);
    }
    swapTxs.push(swapTx);
    console.log(`Swap #${i + 1} [${swapInputs[i].label}] tx: ${swapTx}`);
  }

  console.log(`Waiting for Reactive Lasna inference & ${plan.originChain.name} callback updates...`);
  let callbackState = await pollForPolicyUpdate(originPublic, poolAddress, poolArtifact.abi, 4n, 150_000);
  if (!callbackState) {
    // Fallback check in case at least swapSeq >= 1 landed cleanly.
    callbackState = await pollForPolicyUpdate(originPublic, poolAddress, poolArtifact.abi, 1n, 10_000);
  }

  const [reactiveLogs, callbackLogs] = await Promise.all([
    lasnaPublic
      .getLogs({
        address: reactiveAddress,
        event: NEURAL_INFERENCE_EVENT,
        fromBlock: reactiveReceipt.blockNumber,
        toBlock: 'latest',
      })
      .catch(() => []),
    originPublic
      .getLogs({
        address: poolAddress,
        event: FEE_POLICY_UPDATED_EVENT,
        fromBlock: poolBlockStart,
        toBlock: 'latest',
      })
      .catch(() => []),
  ]);

  const inferenceEvents = reactiveLogs.map((l) => ({
    swapSeq: l.args.swapSeq?.toString(),
    regime: Number(l.args.regime),
    feeBps: Number(l.args.feeBps),
    txHash: l.transactionHash,
  }));
  const feeUpdateEvents = callbackLogs.map((l) => ({
    sourceSwapSeq: l.args.sourceSwapSeq?.toString(),
    regime: Number(l.args.regime),
    newFeeBps: Number(l.args.newFeeBps),
    txHash: l.transactionHash,
  }));
  console.log('Lasna NeuralInferenceComputed events:', inferenceEvents);
  console.log('Origin FeePolicyUpdated events:', feeUpdateEvents);

  const reactiveTxs = [...new Set(reactiveLogs.map((log) => log.transactionHash))];
  const callbackTxs = [...new Set(callbackLogs.map((log) => log.transactionHash))];

  const summary = {
    status: callbackTxs.length > 0 && callbackState ? 'live_verified' : 'deployed_pending_callback',
    mode: plan.mode,
    networkOrigin: `${plan.originChain.name} (${plan.originChain.id})`,
    networkReactive: 'Reactive Lasna (5318007)',
    deployer: account.address,
    modelHash: parityData.modelHash,
    poolAddress,
    reactiveAddress,
    callbackProxy: plan.callbackProxy,
    txs: {
      faucetTx,
      deployPoolTx,
      fundProxyTx,
      deployReactiveTx,
      swapTxs,
      reactiveTxs,
      callbackTxs,
    },
    events: {
      inferenceEvents,
      feeUpdateEvents,
    },
    explorers: {
      poolContract: `${plan.explorerBase}/address/${poolAddress}`,
      reactiveContract: `https://lasna.reactscan.net/address/${reactiveAddress}`,
      originSwapTx: swapTxs[0] ? `${plan.explorerBase}/tx/${swapTxs[0]}` : null,
      reactiveInferenceTx: reactiveTxs[0] ? `https://lasna.reactscan.net/tx/${reactiveTxs[0]}` : null,
      destinationCallbackTx: callbackTxs[0] ? `${plan.explorerBase}/tx/${callbackTxs[0]}` : null,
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
