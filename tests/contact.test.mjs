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
for (const expectedPost of [
  'posts/cpu-gemm.html',
  'posts/cpu-gemm-en.html',
  'posts/cpu-gemm-fr.html',
  'posts/cpu-gemm-modern.html',
  'posts/cpu-gemm-modern-en.html',
  'posts/cpu-gemm-modern-fr.html',
]) {
  assert.ok(postPages.includes(expectedPost), `Missing expected generated post page ${expectedPost}`);

  // Nested ordered sub-lists (indented `  1.` under a `- ` item) must render inside the parent <li>.
  const postHtml = fs.readFileSync(path.join(docs, expectedPost), 'utf8');
  assert.ok(/<li>[\s\S]*?<ol>\n<li>/.test(postHtml), `${expectedPost}: expected nested ordered sub-list`);
  assert.ok(
    /<li>(?:(?!<\/li>)[\s\S])*?\n<ol>\n<li>/.test(postHtml),
    `${expectedPost}: expected <ol> nested inside an unclosed parent <li>`,
  );
  assert.ok(!postHtml.includes('<li>①'), `${expectedPost}: leftover circled numbering inside <li>`);
  assert.ok(!/<li>\(1\)/.test(postHtml), `${expectedPost}: leftover (1) numbering inside <li>`);
  assert.ok(!postHtml.includes('1. ①'), `${expectedPost}: double numbering "1. ①"`);
  const tocNavMatch = postHtml.match(/<nav class="article-toc"[^>]*>([\s\S]*?)<\/nav>/);
  assert.ok(tocNavMatch, `${expectedPost}: missing article-toc nav`);
  assert.ok(
    /<details class="article-details">/.test(tocNavMatch[1]) && !/<details\b[^>]*\bopen\b/.test(tocNavMatch[1]),
    `${expectedPost}: article-toc must default to collapsed (<details> without open)`,
  );
  const tocIds = [...tocNavMatch[1].matchAll(/href="#(sec-\d+)"/g)].map((m) => m[1]);
  const h2Ids = [...postHtml.matchAll(/<h2 id="(sec-\d+)"/g)].map((m) => m[1]);
  assert.deepEqual(tocIds, h2Ids, `${expectedPost}: article-toc items must match top-level <h2> order`);
  assert.ok(tocIds.includes('sec-1'), `${expectedPost}: missing sec-1 heading anchor`);
  const allIds = [...postHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(new Set(allIds).size, allIds.length, `${expectedPost}: duplicate id attribute in HTML`);
}
assert.equal(topicPages.length, topicIds.length * 3, `Expected ${topicIds.length * 3} topic pages in docs/topics/`);
assert.ok(fs.existsSync(path.join(docs, 'res', 'cv.pdf')), 'Missing public CV docs/res/cv.pdf');
assert.ok(fs.existsSync(path.join(docs, 'res', 'cv-en.pdf')), 'Missing English public CV docs/res/cv-en.pdf');

for (const { feed, index, requireEntry } of [
  { feed: 'feed.xml', index: 'index.html', requireEntry: true },
  { feed: 'feed-en.xml', index: 'en.html', requireEntry: true },
  { feed: 'feed-fr.xml', index: 'fr.html', requireEntry: true },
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

  // Verify <content xml:base="posts/"> resolves all relative links & images cleanly against docs/
  for (const [, baseAttr, escapedHtml] of xml.matchAll(/<content type="html"(?: xml:base="([^"]*)")?>([\s\S]*?)<\/content>/g)) {
    assert.equal(baseAttr, 'posts/', `${feed}: expected <content type="html" xml:base="posts/">`);
    const bodyHtml = escapedHtml
      .replaceAll('&lt;', '<')
      .replaceAll('&gt;', '>')
      .replaceAll('&quot;', '"')
      .replaceAll('&#39;', "'")
      .replaceAll('&amp;', '&');
    for (const [, rawHref] of bodyHtml.matchAll(/(?:href|src)="([^"]+)"/g)) {
      if (/^(?:https?:|mailto:|#)/.test(rawHref)) continue;
      const [file] = rawHref.split('#');
      const relPath = file.split('?')[0];
      const target = path.resolve(docs, baseAttr, relPath);
      assert.ok(fs.existsSync(target), `${feed}: content ref ${rawHref} missing at ${target}`);
    }
  }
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

  if (page === 'posts/cpu-gemm-en.html' || page === 'posts/cpu-gemm-fr.html') {
    const suffix = page.endsWith('-en.html') ? 'en' : 'fr';
    const zhHtml = fs.readFileSync(path.join(postsDir, 'cpu-gemm.html'), 'utf8');
    assert.ok(html.includes(`<html lang="${suffix}">`), `${page}: incorrect html lang`);
    assert.ok(html.includes('<p class="translation-note">'), `${page}: missing translation-note`);
    assert.ok(!html.includes('!['), `${page}: contains unrendered Markdown image syntax`);
    for (const lang of ['zh-CN', 'en', 'fr']) {
      assert.ok(html.includes(`<link rel="alternate" hreflang="${lang}"`), `${page}: missing alternate hreflang ${lang}`);
    }
    const countFigures = (src) => (src.match(/<figure class="article-figure">/g) ?? []).length;
    const countWidgets = (src) => (src.match(/class="article-widget"/g) ?? []).length;
    assert.equal(countFigures(html), countFigures(zhHtml), `${page}: figure count mismatch vs cpu-gemm.html`);
    assert.equal(countWidgets(html), countWidgets(zhHtml), `${page}: widget count mismatch vs cpu-gemm.html`);
    assert.ok(html.includes('class="wave1-widget"'), `${page}: missing wave1 widget`);
    assert.ok(html.includes('class="wave2-widget"'), `${page}: missing wave2 widget`);
    for (const stem of [
      'data-v2-bs-scalar',
      'data-v2b-bs-autovec',
      'data-v5-abba',
      'data-v6-prefetch',
      'data-v7-abba',
      'data-v7-shape-plateau',
      'data-v8-abba',
      'data-v8-avx512-plateau',
      'data-v9-abba',
      'trend-v0',
      'trend-v1',
      'trend-v2b',
      'trend-v3',
      'trend-v4',
      'trend-v8-v9',
    ]) {
      const fig = `${stem}-${suffix}.svg`;
      assert.ok(html.includes(`res/cpu-gemm/${fig}`), `${page}: expected ${fig}`);
      assert.ok(fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm', fig)), `${page}: missing synced ${fig}`);
    }
    for (const widget of [`wave1-comparison-${suffix}.html`, `wave2-single-core-${suffix}.html`]) {
      assert.ok(fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm', widget)), `${page}: missing synced ${widget}`);
    }
  }

  if (page === 'posts/cpu-gemm-modern-en.html' || page === 'posts/cpu-gemm-modern-fr.html') {
    const suffix = page.endsWith('-en.html') ? 'en' : 'fr';
    const zhHtml = fs.readFileSync(path.join(postsDir, 'cpu-gemm-modern.html'), 'utf8');
    assert.ok(html.includes(`<html lang="${suffix}">`), `${page}: incorrect html lang`);
    assert.ok(html.includes('<p class="translation-note">'), `${page}: missing translation-note`);
    assert.ok(!html.includes('!['), `${page}: contains unrendered Markdown image syntax`);
    for (const lang of ['zh-CN', 'en', 'fr']) {
      assert.ok(html.includes(`<link rel="alternate" hreflang="${lang}"`), `${page}: missing alternate hreflang ${lang}`);
    }
    const countFigures = (src) => (src.match(/<figure class="article-figure">/g) ?? []).length;
    const countWidgets = (src) => (src.match(/class="article-widget"/g) ?? []).length;
    assert.equal(countFigures(html), countFigures(zhHtml), `${page}: figure count mismatch vs cpu-gemm-modern.html`);
    assert.equal(countWidgets(html), countWidgets(zhHtml), `${page}: widget count mismatch vs cpu-gemm-modern.html`);
    for (const stem of [
      'gemm-mt-ccd-ownership',
      'gemm-mt-wave-packa-amplification',
      'gemm-jit-runtime-pipeline',
      'gemm-ccd-panel16-row-split',
      'gemm-lockfree-worksteal',
      'gemm-jitter-timeline-v15-vs-v16',
      'gemm-splitk-prepack-nt',
      'gemm-epilogue-fusion-paths',
      'data-modern-skinny-tail',
      'data-mt-mc-drift',
      'data-mt-paired-abba',
      'trend-modern-v14-v18',
      'trend-mt-v10-v13',
    ]) {
      const fig = `${stem}-${suffix}.svg`;
      assert.ok(html.includes(`res/cpu-gemm-modern/${fig}`), `${page}: expected ${fig}`);
      assert.ok(fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm-modern', fig)), `${page}: missing synced ${fig}`);
    }
    for (const widget of [`wave3-multicore-static-${suffix}.html`, `wave4-modern-jit-runtime-${suffix}.html`]) {
      assert.ok(fs.existsSync(path.join(postsDir, 'res', 'cpu-gemm-modern', widget)), `${page}: missing synced ${widget}`);
    }
  }

  if (
    page === 'en.html' ||
    page === 'fr.html' ||
    page === 'contact-en.html' ||
    page === 'contact-fr.html' ||
    page.endsWith('-en.html') ||
    page.endsWith('-fr.html')
  ) {
    const stripped = html
      .replace(/<!--[\s\S]*?-->/g, '')
      .replace(/title="Jianye Shi · 中文"/g, '')
      .replace(/<a [^>]*lang="zh-CN"[^>]*>中文<\/a>/g, '');
    assert.ok(!/[\u4e00-\u9fff]/.test(stripped), `${page}: unexpected CJK characters remaining`);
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

// Verify all widget HTMLs (including wave1) have clean media queries & HTML entities, and localized CI verdict color logic matches Chinese baseline 1:1
for (const w1Suffix of ['', '-en', '-fr']) {
  const w1Path = path.join(docs, '..', 'posts/res/cpu-gemm', `wave1-comparison${w1Suffix}.html`);
  const w1Html = fs.readFileSync(w1Path, 'utf8');
  if (w1Html.includes('prefers-color-scheme')) {
    assert.ok(/\(prefers-color-scheme:\s*dark\)/.test(w1Html), `wave1-comparison${w1Suffix}: malformed prefers-color-scheme`);
  }
  assert.ok(!w1Html.includes('prefers-color-scheme\u00a0'), `wave1-comparison${w1Suffix}: stray NBSP inside prefers-color-scheme`);
  assert.ok(!w1Html.includes('&amp\u00a0;'), `wave1-comparison${w1Suffix}: corrupted HTML entity &amp\\u00a0;`);
}

for (const [relDir, stem, prefix] of [
  ['posts/res/cpu-gemm', 'wave2-single-core', 'w2'],
  ['posts/res/cpu-gemm-modern', 'wave3-multicore-static', 'w3'],
  ['posts/res/cpu-gemm-modern', 'wave4-modern-jit-runtime', 'w4'],
]) {
  const evalWidgetColors = (suffix) => {
    const filePath = path.join(docs, '..', relDir, `${stem}${suffix}.html`);
    const html = fs.readFileSync(filePath, 'utf8');
    if (html.includes('prefers-color-scheme')) {
      assert.ok(/\(prefers-color-scheme:\s*dark\)/.test(html), `${stem}${suffix}: malformed prefers-color-scheme media query`);
    }
    assert.ok(!html.includes('prefers-color-scheme\u00a0'), `${stem}${suffix}: stray NBSP inside prefers-color-scheme`);
    assert.ok(!html.includes('&amp\u00a0;'), `${stem}${suffix}: corrupted HTML entity &amp\\u00a0;`);
    const dataMatch = html.match(/const DATA\s*=\s*(\{.*\});/);
    const colMatch = html.match(/const col\s*=\s*([^\n;]*(?:verdict|p\.lo)[^\n;]*);/);
    assert.ok(dataMatch && colMatch, `${stem}${suffix}: missing DATA or col classifier`);
    const DATA = JSON.parse(dataMatch[1]);
    const classify = vm.runInNewContext(`(p) => (${colMatch[1]})`);
    return DATA.cis.map((g) => g.pts.map((p) => ({ id: g.id, N: p.N, col: classify(p) })));
  };
  const zhCols = evalWidgetColors('');
  for (const suffix of ['-en', '-fr']) {
    const locCols = evalWidgetColors(suffix);
    assert.equal(locCols.length, zhCols.length, `${stem}${suffix}: CI group count mismatch`);
    for (let gi = 0; gi < zhCols.length; gi++) {
      assert.equal(locCols[gi].length, zhCols[gi].length, `${stem}${suffix}: CI point count mismatch in group ${gi}`);
      for (let pi = 0; pi < zhCols[gi].length; pi++) {
        assert.equal(
          locCols[gi][pi].id,
          zhCols[gi][pi].id,
          `${stem}${suffix}: CI group id mismatch at group ${gi} point ${pi}`,
        );
        assert.equal(
          locCols[gi][pi].N,
          zhCols[gi][pi].N,
          `${stem}${suffix}: CI size N mismatch in ${zhCols[gi][pi].id} point ${pi}`,
        );
        assert.equal(
          locCols[gi][pi].col,
          zhCols[gi][pi].col,
          `${stem}${suffix}: color mismatch for ${zhCols[gi][pi].id} N=${zhCols[gi][pi].N} (got ${locCols[gi][pi].col}, expected ${zhCols[gi][pi].col})`,
        );
      }
    }
  }
  if (prefix === 'w3') {
    for (const suffix of ['-en', '-fr']) {
      const w3Html = fs.readFileSync(path.join(docs, '..', relDir, `${stem}${suffix}.html`), 'utf8');
      const m = w3Html.match(/const x0 = 152, x1 = (\d+), y0 = 20, rowH = 31;/);
      assert.ok(m && Number(m[1]) <= 472, `${stem}${suffix}: renderScaling x1 too wide for 680 viewBox`);
    }
  }
}

console.log('PASS: local links, posts, feeds, CV, cross-page anchors, email, widget colors, copy success and fallback.');
