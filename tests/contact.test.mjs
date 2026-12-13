import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const docs = fileURLToPath(new URL('../docs/', import.meta.url));
const postsDir = path.join(docs, 'posts');
const topicsDir = path.join(docs, 'topics');
const email = 'shijianye201908@163.com';
const topicIds = ['kernels', 'systems', 'compilers', 'architecture', 'agent-harness', 'lab'];

const rootPages = ['index.html', 'en.html', 'fr.html', 'contact.html', 'contact-en.html', 'contact-fr.html'];
const postPages = fs.existsSync(postsDir)
  ? fs
      .readdirSync(postsDir)
      .filter((name) => name.endsWith('.html'))
      .sort()
      .map((name) => path.posix.join('posts', name))
  : [];
const topicPages = fs.existsSync(topicsDir)
  ? fs
      .readdirSync(topicsDir)
      .filter((name) => name.endsWith('.html'))
      .sort()
      .map((name) => path.posix.join('topics', name))
  : [];

assert.ok(postPages.length > 0, 'Expected at least one generated post page in docs/posts/');
assert.equal(topicPages.length, topicIds.length * 3, `Expected ${topicIds.length * 3} topic pages in docs/topics/`);
assert.ok(fs.existsSync(path.join(docs, 'res', 'cv.pdf')), 'Missing public CV docs/res/cv.pdf');
assert.ok(fs.existsSync(path.join(docs, 'res', 'cv-en.pdf')), 'Missing English public CV docs/res/cv-en.pdf');

for (const { feed, index, requireEntry } of [
  { feed: 'feed.xml', index: 'index.html', requireEntry: true },
  { feed: 'feed-en.xml', index: 'en.html', requireEntry: false },
  { feed: 'feed-fr.xml', index: 'fr.html', requireEntry: false },
]) {
  const feedPath = path.join(docs, feed);
  assert.ok(fs.existsSync(feedPath), `Missing ${feed}`);
  const xml = fs.readFileSync(feedPath, 'utf8');
  assert.ok(/<feed xmlns="http:\/\/www\.w3\.org\/2005\/Atom"[^>]*>/.test(xml), `${feed}: invalid Atom root`);
  if (requireEntry) {
    assert.ok(xml.includes('<entry>'), `${feed}: expected at least one entry`);
  }
  const indexHtml = fs.readFileSync(path.join(docs, index), 'utf8');
  assert.equal(xml.includes('<entry>'), indexHtml.includes('class="post-link"'), `${feed}: entry mismatch with ${index}`);
}

for (const page of [...rootPages, ...postPages, ...topicPages]) {
  const fullPath = path.join(docs, page);
  const pageDir = path.dirname(fullPath);
  const html = fs.readFileSync(fullPath, 'utf8');

  assert.ok(!html.startsWith('---'), `${page}: must not contain Jekyll YAML front matter`);
  assert.ok(!html.includes('cutlassNVFP4GEMM.md'), `${page}: third-party article reintroduced as personal work`);

  for (const [, href] of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    if (href.startsWith('mailto:')) {
      assert.equal(href, `mailto:${email}`, `${page}: incorrect email`);
      continue;
    }
    if (/^https?:/.test(href)) continue;
    const [file, fragment] = href.split('#');
    const relPath = (file || path.basename(fullPath)).split('?')[0];
    const target = path.resolve(pageDir, relPath);
    assert.ok(fs.existsSync(target), `${page}: missing ${href}`);
    if (fragment) {
      assert.ok(fs.readFileSync(target, 'utf8').includes(`id="${fragment}"`), `${page}: missing anchor ${href}`);
    }
  }

  // Every page offers all three languages, and marks exactly one as current.
  const langNavMatch = html.match(/<nav class="language-switch"[\s\S]*?<\/nav>/);
  assert.ok(langNavMatch, `${page}: missing language-switch nav`);
  const langNav = langNavMatch[0];
  for (const lang of ['zh-CN', 'en', 'fr']) {
    assert.ok(langNav.includes(`lang="${lang}" hreflang="${lang}"`), `${page}: language switch missing ${lang}`);
  }
  assert.equal(langNav.match(/aria-current="page"/g)?.length, 1, `${page}: expected one current language`);

  const isIndex = page === 'index.html' || page === 'en.html' || page === 'fr.html';
  const isTopic = page.startsWith('topics/');

  if (isIndex || isTopic) {
    assert.ok(html.includes('id="posts"'), `${page}: missing #posts section`);
    const topicNavMatch = html.match(/<nav class="topic-nav"[\s\S]*?<\/nav>/);
    assert.ok(topicNavMatch, `${page}: missing topic-nav`);
    const topicNav = topicNavMatch[0];
    assert.equal(topicNav.match(/aria-current="page"/g)?.length, 1, `${page}: expected one current topic`);
    assert.ok(topicNav.includes('class="topic-sep"'), `${page}: missing topic separator`);
    for (const id of topicIds) {
      assert.ok(topicNav.includes(`${id}`), `${page}: topic nav missing ${id}`);
    }
    const isZh = page === 'index.html' || (isTopic && !page.endsWith('-en.html') && !page.endsWith('-fr.html'));
    const cvPrefix = isTopic ? '../' : '';
    const expectedCv = isZh ? `href="${cvPrefix}res/cv.pdf"` : `href="${cvPrefix}res/cv-en.pdf"`;
    assert.ok(html.includes(expectedCv), `${page}: missing public CV link ${expectedCv}`);
    if (isTopic) {
      assert.ok(html.includes('class="topic-desc"'), `${page}: missing topic-desc`);
    }
  }

  if (page === 'posts/cpu-gemm.html') {
    assert.ok(html.includes('AUTO-GENERATED by scripts/build.mjs'), `${page}: missing generated comment`);
    assert.ok(html.includes('<span class="tok-kw">'), `${page}: expected highlighted code tokens`);
    assert.ok(html.includes('<span class="math-inline">'), `${page}: expected protected inline math`);
    assert.ok(html.includes('<div class="math-block">'), `${page}: expected protected block math`);
    assert.ok(html.includes('<figure class="article-figure">'), `${page}: expected figure wrapper`);
    assert.ok(html.includes('class="article-widget"'), `${page}: expected inline article-widget container`);
    assert.ok(html.includes('class="wave1-widget"'), `${page}: expected wave1-widget content`);
    assert.ok(html.includes('<details class="article-details">'), `${page}: expected default-collapsed details block`);
    for (const fig of [
      'gemm-zen4-arch.svg',
      'gemm-v0-set-conflict.svg',
      'data-v2-bs-scalar.svg',
      'data-v2b-bs-autovec.svg',
      'data-v5-abba.svg',
      'data-v7-abba.svg',
      'data-v8-abba.svg',
      'data-v9-abba.svg',
      'zen4-microarch-chipsandcheese.png',
      'gemm-v2-blocked.svg',
      'gemm-v2b-autovec.svg',
      'gemm-v3-avx2-8x8.svg',
      'gemm-v4-gotoblas.svg',
    ]) {
      assert.ok(html.includes(`res/cpu-gemm/${fig}`), `${page}: expected ${fig}`);
      assert.ok(fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm', fig)), `${page}: missing synced ${fig}`);
    }
    assert.ok(
      fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm', 'wave1-comparison.html')),
      `${page}: missing synced wave1-comparison.html asset`,
    );
  }

  if (page.startsWith('contact')) {
    assert.ok(html.includes(`href="mailto:${email}">${email}</a>`));
    assert.ok(html.includes('id="copy-email"') && html.includes(' hidden '));
    assert.ok(!html.includes('<form'), 'Contact page must not imply a message submission service');
  }
}

const script = fs.readFileSync(path.join(docs, 'contact.js'), 'utf8');
for (const mode of ['success', 'denied', 'unavailable']) {
  let handler, copied, selected = false;
  const link = { textContent: email };
  const button = { hidden: true, disabled: false, dataset: { success: 'copied', failure: 'manual' }, addEventListener: (_, fn) => { handler = fn; } };
  const status = { textContent: '' };
  const document = {
    getElementById: id => ({ 'contact-email': link, 'copy-email': button, 'copy-status': status }[id]),
    createRange: () => ({ selectNodeContents: node => { assert.equal(node, link); selected = true; } }),
  };
  const clipboard = mode === 'unavailable' ? undefined : { writeText: async value => {
    if (mode === 'denied') throw new Error('Clipboard permission denied');
    copied = value;
  } };
  vm.runInNewContext(script, { document, navigator: { clipboard }, window: { getSelection: () => ({ removeAllRanges() {}, addRange() {} }) } });
  assert.equal(button.hidden, false);
  await handler();
  assert.equal(button.disabled, false);
  if (mode === 'success') {
    assert.equal(copied, email);
    assert.equal(status.textContent, 'copied');
  } else {
    assert.equal(status.textContent, 'manual');
    assert.equal(selected, true);
  }
}
console.log('PASS: local links, posts, feeds, CV, cross-page anchors, email, copy success and fallback.');
