import fs from 'node:fs/promises';
import path from 'node:path';
import { createPublicClient, defineChain, formatEther, http } from 'viem';
import { generatePrivateKey, privateKeyToAccount } from 'viem/accounts';

const ROOT = process.cwd();
const WALLET_PATH = path.join(ROOT, '.deployer.local.json');

const baseSepolia = defineChain({
  id: 84532,
  name: 'Base Sepolia',
  nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: ['https://sepolia.base.org'] } },
});

const ethSepolia = defineChain({
  id: 11155111,
  name: 'Ethereum Sepolia',
  nativeCurrency: { name: 'Sepolia Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: ['https://ethereum-sepolia-rpc.publicnode.com'] } },
});

const lasnaOmni = defineChain({
  id: 5318007,
  name: 'Reactive Lasna',
  nativeCurrency: { name: 'Reactive', symbol: 'lREACT', decimals: 18 },
  rpcUrls: { default: { http: ['https://lasna-rpc.rnk.dev/'] } },
});

async function loadOrCreateWallet() {
  try {
    const raw = await fs.readFile(WALLET_PATH, 'utf8');
    const parsed = JSON.parse(raw);
    if (parsed?.privateKey && parsed?.address) {
      const account = privateKeyToAccount(parsed.privateKey);
      return { address: account.address, created: false };
    }
  } catch {
    // File does not exist yet; create fresh burner below.
  }

  const privateKey = generatePrivateKey();
  const account = privateKeyToAccount(privateKey);
  await fs.writeFile(
    WALLET_PATH,
    JSON.stringify(
      {
        address: account.address,
        privateKey,
        createdAt: new Date().toISOString(),
        note: 'Local testnet burner wallet only. Gitignored; never hold mainnet funds.',
      },
      null,
      2,
    ),
    { encoding: 'utf8', mode: 0o600 },
  );
  return { address: account.address, created: true };
}

async function main() {
  const { address, created } = await loadOrCreateWallet();
  const baseClient = createPublicClient({ chain: baseSepolia, transport: http('https://sepolia.base.org') });
  const ethClient = createPublicClient({
    chain: ethSepolia,
    transport: http('https://ethereum-sepolia-rpc.publicnode.com'),
  });
  const lasnaClient = createPublicClient({ chain: lasnaOmni, transport: http('https://lasna-rpc.rnk.dev/') });

  const [baseBal, ethBal, lasnaBal] = await Promise.all([
    baseClient.getBalance({ address }).catch(() => null),
    ethClient.getBalance({ address }).catch(() => null),
    lasnaClient.getBalance({ address }).catch(() => null),
  ]);

  console.log(`Testnet Deployer (${created ? 'generated new' : 'existing'}): ${address}`);
  console.log(`  Base Sepolia ETH     : ${baseBal !== null ? formatEther(baseBal) : 'RPC unreachable'}`);
  console.log(`  Ethereum Sepolia ETH : ${ethBal !== null ? formatEther(ethBal) : 'RPC unreachable'}`);
  console.log(`  Lasna lREACT         : ${lasnaBal !== null ? formatEther(lasnaBal) : 'RPC unreachable'}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
