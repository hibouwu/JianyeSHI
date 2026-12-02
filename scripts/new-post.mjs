import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = fileURLToPath(new URL('../', import.meta.url));
const postsDir = path.join(rootDir, 'posts');

const [, , rawSlug, ...titleParts] = process.argv;

if (!rawSlug || rawSlug === '--help' || rawSlug === '-h') {
  console.error('Usage: node scripts/new-post.mjs <slug> [title]');
  process.exit(rawSlug ? 0 : 1);
}

const slug = rawSlug
  .trim()
  .toLowerCase()
  .replace(/[^a-z0-9-]+/g, '-')
  .replace(/^-+|-+$/g, '');

if (!slug) {
  console.error('Error: slug must contain alphanumeric characters or hyphens.');
  process.exit(1);
}

const now = new Date();
const yyyy = now.getFullYear();
const mm = String(now.getMonth() + 1).padStart(2, '0');
const dd = String(now.getDate()).padStart(2, '0');
const date = `${yyyy}-${mm}-${dd}`;
const title = titleParts.join(' ').trim() || slug;

fs.mkdirSync(postsDir, { recursive: true });
const filePath = path.join(postsDir, `${date}-${slug}.zh.md`);

if (fs.existsSync(filePath)) {
  console.error(`Error: ${path.relative(rootDir, filePath)} already exists.`);
  process.exit(1);
}

const template = `---
title: ${title}
date: ${date}
# topic: kernels | systems | compilers | architecture | agent-harness | lab
summary: 
draft: true
---

`;

fs.writeFileSync(filePath, template, 'utf8');
console.log(`Created ${path.relative(rootDir, filePath)}`);
console.log('Remove "draft: true" when ready to publish, then run: npm run build');
