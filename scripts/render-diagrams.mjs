import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = fileURLToPath(new URL('../', import.meta.url));
const assetsRoot = path.join(rootDir, 'posts', 'res');

function collectExcalidrawFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.')) continue;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectExcalidrawFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith('.excalidraw')) {
      results.push(fullPath);
    }
  }
  return results.sort();
}

function shouldRender(srcPath, outPath, force) {
  if (force || !fs.existsSync(outPath)) return true;
  return fs.statSync(srcPath).mtimeMs > fs.statSync(outPath).mtimeMs;
}

function main() {
  const args = process.argv.slice(2);
  const force = args.includes('--force');
  const fileArgs = args.filter((arg) => arg !== '--force' && arg !== '--');

  const targets = fileArgs.length
    ? fileArgs.map((p) => path.resolve(process.cwd(), p))
    : collectExcalidrawFiles(assetsRoot);

  if (targets.length === 0) {
    console.log('No .excalidraw files found.');
    return;
  }

  let rendered = 0;
  let skipped = 0;

  for (const srcPath of targets) {
    if (!fs.existsSync(srcPath)) {
      throw new Error(`Missing .excalidraw file: ${path.relative(rootDir, srcPath)}`);
    }
    if (!srcPath.endsWith('.excalidraw')) {
      throw new Error(`Expected .excalidraw file, got: ${path.relative(rootDir, srcPath)}`);
    }
    const outPath = srcPath.replace(/\.excalidraw$/, '.svg');
    if (!shouldRender(srcPath, outPath, force || fileArgs.length > 0)) {
      skipped += 1;
      continue;
    }
    console.log(
      `Rendering ${path.relative(rootDir, srcPath)} -> ${path.relative(rootDir, outPath)}`,
    );
    execFileSync(
      'npx',
      ['-y', '@excalidraw/cli', 'render', srcPath, '--theme', 'light', '--transparent', '--out', outPath],
      { stdio: 'inherit' },
    );
    rendered += 1;
  }

  console.log(`Done: ${rendered} rendered, ${skipped} up-to-date.`);
}

main();
