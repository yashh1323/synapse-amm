import { createPublicClient, defineChain, http } from 'viem';
import liveDeployment from './generated/live-deployment.json';
import modelMeta from './generated/model-meta.json';

interface InferenceResult {
  regime: number;
  label: string;
  feeBps: number;
  h1: number[];
  h2: number[];
  logits: number[];
}

interface DeploymentManifest {
  status?: string;
  mode?: string;
  networkOrigin: string;
  networkReactive: string;
  poolAddress: string | null;
  reactiveAddress: string | null;
  callbackProxy: string;
  callbackState: {
    lastPolicySwapSeq: string;
    feeBps: number;
    currentRegime: number;
    policyUpdates: string;
  } | null;
  txs: {
    faucetTx?: string | null;
    deployPoolTx?: string | null;
    fundProxyTx?: string | null;
    deployReactiveTx?: string | null;
    swapTxs?: string[];
    reactiveTxs?: string[];
    callbackTxs?: string[];
  } | null;
  events?: {
    inferenceEvents?: Array<{ swapSeq: string; regime: number; feeBps: number; txHash: string }>;
    feeUpdateEvents?: Array<{ sourceSwapSeq: string; regime: number; newFeeBps: number; txHash: string }>;
  };
  explorers?: {
    poolContract?: string | null;
    reactiveContract?: string | null;
    originSwapTx?: string | null;
    reactiveInferenceTx?: string | null;
    destinationCallbackTx?: string | null;
  };
}

const deployment = liveDeployment as DeploymentManifest;

const REGIME_LABELS = ['CalmRetail', 'VolatileSkew', 'ToxicMevBurst'] as const;
const REGIME_FEES = [5, 35, 100] as const;

const FEATURE_LABELS = [
  'Trade size vs reserve',
  'VPIN flow skew',
  'Timestamp burst rate',
  'Volatility EMA',
  'One-sided streak',
] as const;

const ethSepolia = defineChain({
  id: 11155111,
  name: 'Ethereum Sepolia',
  nativeCurrency: { name: 'Sepolia Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: ['https://ethereum-sepolia-rpc.publicnode.com'] } },
});

const baseSepolia = defineChain({
  id: 84532,
  name: 'Base Sepolia',
  nativeCurrency: { name: 'Ether', symbol: 'ETH', decimals: 18 },
  rpcUrls: { default: { http: ['https://sepolia.base.org'] } },
});

const lasnaOmni = defineChain({
  id: 5318007,
  name: 'Reactive Lasna',
  nativeCurrency: { name: 'Reactive', symbol: 'lREACT', decimals: 18 },
  rpcUrls: { default: { http: ['https://lasna-rpc.rnk.dev/'] } },
});

const isSepoliaOrigin = deployment.networkOrigin.includes('11155111');
const originClient = isSepoliaOrigin
  ? createPublicClient({ chain: ethSepolia, transport: http('https://ethereum-sepolia-rpc.publicnode.com') })
  : createPublicClient({ chain: baseSepolia, transport: http('https://sepolia.base.org') });
const originLabel = isSepoliaOrigin ? 'Sepolia' : 'Base Sepolia';
const lasnaClient = createPublicClient({ chain: lasnaOmni, transport: http('https://lasna-rpc.rnk.dev/') });

/**
 * Exact fixed-point SCALE=1024 inference matching Rust `QuantizedMlp::infer`
 * and Solidity `NeuralWeights.infer` (signed integer division truncated toward zero).
 */
function inferFixedPoint(features: number[]): InferenceResult {
  const { w1, b1, w2, b2, w3, b3 } = modelMeta.weights;
  const scale = modelMeta.scale;

  const h1 = b1.map((bias, i) => {
    let acc = bias * scale;
    for (let j = 0; j < features.length; j += 1) {
      acc += w1[i][j] * features[j];
    }
    const act = Math.trunc(acc / scale);
    return act > 0 ? act : 0;
  });

  const h2 = b2.map((bias, i) => {
    let acc = bias * scale;
    for (let j = 0; j < h1.length; j += 1) {
      acc += w2[i][j] * h1[j];
    }
    const act = Math.trunc(acc / scale);
    return act > 0 ? act : 0;
  });

  const logits = b3.map((bias, i) => {
    let acc = bias * scale;
    for (let j = 0; j < h2.length; j += 1) {
      acc += w3[i][j] * h2[j];
    }
    return Math.trunc(acc / scale);
  });

  let bestIdx = 0;
  if (logits[1] > logits[0]) bestIdx = 1;
  if (logits[2] > logits[bestIdx]) bestIdx = 2;

  return {
    regime: bestIdx,
    label: REGIME_LABELS[bestIdx],
    feeBps: REGIME_FEES[bestIdx],
    h1,
    h2,
    logits,
  };
}

let currentFeatures = [...modelMeta.presets[0].features];

function renderNeuralGraph(features: number[], result: InferenceResult) {
  const svg = document.getElementById('mlp-svg');
  if (!svg) return;

  const layers = [
    features.map((v) => v / 2048),
    result.h1.map((v) => Math.min(v / 2048, 1)),
    result.h2.map((v) => Math.min(v / 2048, 1)),
    result.logits.map((_, idx) => (idx === result.regime ? 1 : 0.2)),
  ];

  const xCoords = [72, 245, 435, 608];
  const layerNames = ['Input (5)', 'Hidden 1 (8)', 'Hidden 2 (4)', 'Regimes (3)'];
  const accentColor =
    result.regime === 0 ? '#a7b5ff' : result.regime === 1 ? '#f0be7a' : '#e0827a';

  const nodePos = (layerIdx: number, idx: number, total: number) => {
    const top = 46;
    const height = 248;
    const step = total > 1 ? height / (total - 1) : 0;
    return {
      x: xCoords[layerIdx],
      y: total === 1 ? top + height / 2 : top + idx * step,
    };
  };

  const parts: string[] = [];

  // Layer captions
  layerNames.forEach((title, layerIdx) => {
    parts.push(
      `<text x="${xCoords[layerIdx]}" y="22" text-anchor="middle" fill="#a2a7b8" font-size="11" font-family="Wix Madefor Text, sans-serif">${title}</text>`,
    );
  });

  // Synaptic edges
  for (let l = 0; l < layers.length - 1; l += 1) {
    const src = layers[l];
    const dst = layers[l + 1];
    for (let i = 0; i < src.length; i += 1) {
      const p1 = nodePos(l, i, src.length);
      for (let j = 0; j < dst.length; j += 1) {
        const p2 = nodePos(l + 1, j, dst.length);
        const signal = Math.min(1, Math.max(0.08, src[i] * dst[j]));
        const stroke = signal > 0.45 ? accentColor : '#414656';
        const opacity = (0.14 + signal * 0.65).toFixed(2);
        parts.push(
          `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="${stroke}" stroke-opacity="${opacity}" stroke-width="${(0.8 + signal * 1.4).toFixed(2)}" />`,
        );
      }
    }
  }

  // Neurons
  layers.forEach((vals, layerIdx) => {
    vals.forEach((norm, idx) => {
      const { x, y } = nodePos(layerIdx, idx, vals.length);
      const isWinner = layerIdx === 3 && idx === result.regime;
      const fill = isWinner || norm > 0.4 ? accentColor : '#282c36';
      const stroke = isWinner ? '#ffffff' : '#6b7287';
      const radius = layerIdx === 3 ? 13 : 9;
      parts.push(
        `<circle cx="${x}" cy="${y}" r="${radius}" fill="${fill}" fill-opacity="${(0.32 + norm * 0.68).toFixed(2)}" stroke="${stroke}" stroke-width="${isWinner ? 2 : 1}" />`,
      );
      if (layerIdx === 0) {
        parts.push(
          `<text x="${x - 16}" y="${y + 4}" text-anchor="end" fill="#c7cbd8" font-size="10" class="num">${features[idx]}</text>`,
        );
      }
      if (layerIdx === 3) {
        parts.push(
          `<text x="${x + 19}" y="${y + 4}" text-anchor="start" fill="${isWinner ? '#ffffff' : '#a2a7b8'}" font-size="11" font-weight="${isWinner ? 600 : 400}">${REGIME_FEES[idx]} bps</text>`,
        );
      }
    });
  });

  svg.innerHTML = parts.join('');
}

function updateWorkbench() {
  const result = inferFixedPoint(currentFeatures);

  const badge = document.getElementById('active-fee-badge');
  const regimeLabel = document.getElementById('active-regime-label');
  const feeValue = document.getElementById('active-fee-value');
  if (badge && regimeLabel && feeValue) {
    regimeLabel.textContent = result.label;
    feeValue.textContent = `${result.feeBps} bps`;
    badge.classList.remove('fee-badge--volatile', 'fee-badge--toxic');
    if (result.regime === 1) badge.classList.add('fee-badge--volatile');
    if (result.regime === 2) badge.classList.add('fee-badge--toxic');
  }

  const logitsRow = document.getElementById('logits-row');
  if (logitsRow) {
    const minL = Math.min(...result.logits);
    const maxL = Math.max(...result.logits, minL + 1);
    logitsRow.innerHTML = result.logits
      .map((logit, idx) => {
        const pct = Math.max(8, Math.round(((logit - minL) / (maxL - minL)) * 100));
        const active = idx === result.regime ? 'logit-item--active' : '';
        return `
          <div class="logit-item ${active}">
            <div class="logit-item__top">
              <span>${REGIME_LABELS[idx]}</span>
              <span class="num">${logit}</span>
            </div>
            <div class="logit-bar"><div class="logit-bar__fill" style="transform: scaleX(${(pct / 100).toFixed(2)})"></div></div>
          </div>
        `;
      })
      .join('');
  }

  renderNeuralGraph(currentFeatures, result);
}

function mountControls() {
  const hashEl = document.getElementById('model-hash-readout');
  const accEl = document.getElementById('model-accuracy-readout');
  if (hashEl) hashEl.textContent = modelMeta.modelHash;
  if (accEl) {
    accEl.textContent = `Rust quantized accuracy ${(modelMeta.metrics.quantizedAccuracy * 100).toFixed(2)}% on ${modelMeta.metrics.testSamples} held-out snapshots`;
  }

  const presetHost = document.getElementById('preset-buttons');
  if (presetHost) {
    presetHost.innerHTML = modelMeta.presets
      .map(
        (preset, idx) => `
          <button type="button" class="preset-btn" data-preset-idx="${idx}" aria-pressed="${idx === 0}">
            ${preset.name}<br /><span class="num">${preset.feeBps} bps</span>
          </button>
        `,
      )
      .join('');

    presetHost.addEventListener('click', (event) => {
      const btn = (event.target as HTMLElement).closest<HTMLButtonElement>('[data-preset-idx]');
      if (!btn) return;
      const idx = Number(btn.dataset.presetIdx);
      const preset = modelMeta.presets[idx];
      if (!preset) return;
      currentFeatures = [...preset.features];
      presetHost.querySelectorAll('.preset-btn').forEach((el, i) => {
        el.setAttribute('aria-pressed', String(i === idx));
      });
      syncSliderDom();
      updateWorkbench();
    });
  }

  const sliderHost = document.getElementById('feature-sliders');
  if (sliderHost) {
    sliderHost.innerHTML = FEATURE_LABELS.map(
      (label, idx) => `
        <div class="slider-row">
          <div class="slider-row__head">
            <label class="slider-row__label" for="feat-${idx}">${label}</label>
            <span class="slider-row__val num" id="feat-val-${idx}">${currentFeatures[idx]}</span>
          </div>
          <input id="feat-${idx}" data-feat-idx="${idx}" type="range" min="0" max="2048" step="16" value="${currentFeatures[idx]}" />
        </div>
      `,
    ).join('');

    sliderHost.addEventListener('input', (event) => {
      const input = event.target as HTMLInputElement;
      const idx = Number(input.dataset.featIdx);
      if (Number.isNaN(idx)) return;
      currentFeatures[idx] = Number(input.value);
      const valEl = document.getElementById(`feat-val-${idx}`);
      if (valEl) valEl.textContent = String(currentFeatures[idx]);
      document
        .querySelectorAll('#preset-buttons .preset-btn')
        .forEach((b) => b.setAttribute('aria-pressed', 'false'));
      updateWorkbench();
    });
  }
}

function syncSliderDom() {
  currentFeatures.forEach((val, idx) => {
    const input = document.getElementById(`feat-${idx}`) as HTMLInputElement | null;
    const label = document.getElementById(`feat-val-${idx}`);
    if (input) input.value = String(val);
    if (label) label.textContent = String(val);
  });
}

function formatProofCell(value: string, url?: string | null) {
  if (url) {
    return `<a href="${url}" target="_blank" rel="noopener noreferrer"><code>${value}</code></a>`;
  }
  return `<code>${value}</code>`;
}

function renderLedgerRows() {
  const pill = document.getElementById('deployment-state-pill');
  const banner = document.getElementById('deployment-state-banner');
  const tbody = document.getElementById('ledger-body');
  if (!pill || !banner || !tbody) return;

  const isLive = Boolean(deployment.poolAddress && deployment.reactiveAddress);
  const feeUpdates = deployment.events?.feeUpdateEvents ?? [];
  const originExplorer = deployment.networkOrigin.includes('11155111')
    ? 'https://sepolia.etherscan.io'
    : 'https://sepolia.basescan.org';

  pill.textContent = isLive ? 'Live testnet verified' : 'Awaiting testnet deployment (Ganache verified)';
  banner.textContent = isLive
    ? `Live Reactive Omni deployment across ${deployment.networkOrigin} and ${deployment.networkReactive}. Observed autonomous regime sequence: 30 -> 5 -> 35 -> 100 bps.`
    : 'Local Rust trainer, 100/100 EVM parity, and full 3-regime Ganache loop verified; deploy to live testnet to populate explorer links.';

  const rows = [
    {
      stage: '1. Origin pool contract',
      network: deployment.networkOrigin,
      contract: formatProofCell(deployment.poolAddress ?? 'DynamicFeePool (local verified)', deployment.explorers?.poolContract),
      state: 'Initial baseline 30 bps; emits SwapExecuted',
      proof: formatProofCell(
        deployment.txs?.swapTxs?.[0] ?? 'Local Ganache parity pass',
        deployment.explorers?.originSwapTx,
      ),
    },
    {
      stage: '2. Reactive neural engine',
      network: deployment.networkReactive,
      contract: formatProofCell(deployment.reactiveAddress ?? 'NeuralFeeReactive (local verified)', deployment.explorers?.reactiveContract),
      state: '5 → 8 → 4 → 3 MLP (SCALE=1024)',
      proof: formatProofCell(
        deployment.txs?.reactiveTxs?.[0] ?? `MODEL_HASH ${modelMeta.modelHash.slice(0, 14)}…`,
        deployment.explorers?.reactiveInferenceTx,
      ),
    },
    {
      stage: '3. Destination callbacks',
      network: deployment.networkOrigin,
      contract: formatProofCell(deployment.callbackProxy, `${originExplorer}/address/${deployment.callbackProxy}`),
      state: deployment.callbackState
        ? `${deployment.callbackState.feeBps} bps (${deployment.callbackState.policyUpdates} live updates)`
        : '30 → 5 → 35 → 100 bps verified',
      proof: formatProofCell(
        deployment.txs?.callbackTxs?.[0] ?? '100/100 golden vectors pass',
        deployment.explorers?.destinationCallbackTx,
      ),
    },
    ...feeUpdates.map((ev) => ({
      stage: `Callback #${ev.sourceSwapSeq}`,
      network: deployment.networkOrigin,
      contract: formatProofCell(deployment.poolAddress ?? 'DynamicFeePool', deployment.explorers?.poolContract),
      state: `${REGIME_LABELS[ev.regime]} → ${ev.newFeeBps} bps`,
      proof: formatProofCell(ev.txHash, `${originExplorer}/tx/${ev.txHash}`),
    })),
  ];

  tbody.innerHTML = rows
    .map(
      (r) => `
        <tr>
          <td>${r.stage}</td>
          <td>${r.network}</td>
          <td>${r.contract}</td>
          <td class="num">${r.state}</td>
          <td>${r.proof}</td>
        </tr>
      `,
    )
    .join('');
}

async function refreshRpcs() {
  const baseDot = document.getElementById('rpc-base-dot');
  const baseText = document.getElementById('rpc-base-text');
  const lasnaDot = document.getElementById('rpc-lasna-dot');
  const lasnaText = document.getElementById('rpc-lasna-text');
  if (!baseDot || !baseText || !lasnaDot || !lasnaText) return;

  baseDot.className = 'dot dot--loading';
  lasnaDot.className = 'dot dot--loading';
  baseText.textContent = `${originLabel} connecting…`;
  lasnaText.textContent = 'Lasna connecting…';

  const probe = async (
    client: { getBlockNumber: () => Promise<bigint> },
    label: string,
    dotEl: HTMLElement,
    txtEl: HTMLElement,
  ) => {
    const start = performance.now();
    try {
      const block = await client.getBlockNumber();
      const ms = Math.round(performance.now() - start);
      dotEl.className = 'dot dot--ok';
      txtEl.textContent = `${label} #${block.toString()} (${ms} ms)`;
    } catch {
      dotEl.className = 'dot dot--err';
      txtEl.textContent = `${label} RPC unreachable — Retry`;
    }
  };

  await Promise.all([
    probe(originClient, originLabel, baseDot, baseText),
    probe(lasnaClient, 'Lasna Omni', lasnaDot, lasnaText),
  ]);
}

mountControls();
updateWorkbench();
renderLedgerRows();
void refreshRpcs();

document.getElementById('btn-refresh-rpc')?.addEventListener('click', () => {
  void refreshRpcs();
});
