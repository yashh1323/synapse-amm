import fs from 'node:fs/promises';
import path from 'node:path';
import solc from 'solc';

const ROOT = process.cwd();
const CONTRACTS_DIR = path.join(ROOT, 'contracts');
const ARTIFACTS_DIR = path.join(ROOT, 'artifacts');

async function collectSolFiles(dir, baseDir) {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await collectSolFiles(fullPath, baseDir)));
    } else if (entry.name.endsWith('.sol')) {
      const rel = path.relative(baseDir, fullPath).replaceAll('\\', '/');
      files.push({ rel, fullPath });
    }
  }
  return files;
}

async function main() {
  const solFiles = await collectSolFiles(CONTRACTS_DIR, CONTRACTS_DIR);
  const sources = {};
  for (const file of solFiles) {
    sources[file.rel] = { content: await fs.readFile(file.fullPath, 'utf8') };
  }

  const input = {
    language: 'Solidity',
    sources,
    settings: {
      optimizer: { enabled: true, runs: 200 },
      evmVersion: 'paris',
      outputSelection: {
        '*': {
          '*': ['abi', 'evm.bytecode.object', 'evm.deployedBytecode.object'],
        },
      },
    },
  };

  const rawOutput = solc.compile(JSON.stringify(input));
  const output = JSON.parse(rawOutput);

  if (output.errors?.length) {
    let hasFatal = false;
    for (const err of output.errors) {
      if (err.severity === 'error') {
        hasFatal = true;
        console.error(err.formattedMessage);
      } else {
        console.warn(err.formattedMessage);
      }
    }
    if (hasFatal) {
      process.exit(1);
    }
  }

  await fs.mkdir(ARTIFACTS_DIR, { recursive: true });
  let count = 0;
  for (const [sourceName, contracts] of Object.entries(output.contracts ?? {})) {
    for (const [contractName, artifact] of Object.entries(contracts)) {
      if (!artifact.evm?.bytecode?.object) continue;
      const outPath = path.join(ARTIFACTS_DIR, `${contractName}.json`);
      await fs.writeFile(
        outPath,
        JSON.stringify(
          {
            contractName,
            sourceName,
            abi: artifact.abi,
            bytecode: `0x${artifact.evm.bytecode.object}`,
          },
          null,
          2,
        ),
        'utf8',
      );
      count += 1;
    }
  }

  console.log(`Compiled ${count} deployable Solidity contracts into artifacts/ (solc 0.8.29, paris).`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
