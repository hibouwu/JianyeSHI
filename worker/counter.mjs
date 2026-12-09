import { DurableObject } from 'cloudflare:workers';
import analyticsScript from '../docs/analytics.js' with { type: 'text' };

// The database belongs to the site and persists across Worker deployments.
export class ArticleTotals extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec('CREATE TABLE IF NOT EXISTS totals (article TEXT PRIMARY KEY, views INTEGER NOT NULL)');
  }

  increment(article) {
    return this.sql.exec(
      'INSERT INTO totals VALUES (?, 1) ON CONFLICT(article) DO UPDATE SET views = views + 1 RETURNING views',
      article,
    ).one().views;
  }

  read(articles) {
    return this.sql.exec(
      'SELECT article, views FROM totals WHERE article IN (SELECT value FROM json_each(?))',
      JSON.stringify(articles),
    ).toArray();
  }
}

const origin = 'https://hibouwu.github.io';
const base = '/JianyeSHI/';

function articleKey(href, baseUrl, lang) {
  const path = new URL(href, baseUrl).pathname;
  const match = /^\/JianyeSHI\/posts\/([^/]+)\.html$/.exec(path);
  if (!match) return null;
  const name = decodeURIComponent(match[1]);
  return lang === 'en' || lang === 'fr' ? name.replace(new RegExp('-' + lang + '$'), '') : name;
}

const countStyle = `<style>
  .view-count {
    display: inline-block;
    color: var(--n-6);
    font: .78rem/1.2 var(--font-mono);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .view-count svg {
    width: 1.1em;
    height: 1.1em;
    margin-inline-end: .28em;
    vertical-align: calc(.5cap - .55em);
  }
  .post-entry .view-count { margin-inline-start: .65em; }
  @media (max-width: 600px) {
    .post-item-with-topic .post-entry { grid-column: 1 / -1; }
  }
</style>`;

function renderCount(total, lang) {
  const n = new Intl.NumberFormat(lang).format(total);
  const labels = { en: total === 1 ? 'view' : 'views', fr: total === 1 ? 'consultation' : 'consultations' };
  const label = labels[lang] ? n + ' ' + labels[lang] : '累计访问 ' + n + ' 次';
  return `<span class="view-count" role="img" aria-label="${label}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true" focusable="false"><path d="M2 12s3.7-7 10-7 10 7 10 7-3.7 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/></svg>${n}</span>`;
}

function updated(body, type) {
  return new Response(body, { headers: { 'Content-Type': type, 'Cache-Control': 'no-store' } });
}

async function renderPage(source, url, env) {
  const html = await source.text();
  let lang, article, isArticle = false, hasAnalytics = false;
  const listed = new Set();
  // Read identifiers from the generated page so all translations and URL aliases agree.
  await new HTMLRewriter()
    .on('html[lang]', { element(el) { lang = el.getAttribute('lang'); } })
    .on('head script[src]', { element(el) {
      if (new URL(el.getAttribute('src'), url).pathname === base + 'analytics.js') hasAnalytics = true;
    } })
    .on('head link[hreflang]', { element(el) {
      if (el.getAttribute('hreflang') === lang) article = articleKey(el.getAttribute('href'), url, lang);
    } })
    .on('main article.article', { element() { isArticle = true; } })
    .on('.post-list a.post-link', { element(el) {
      const key = articleKey(el.getAttribute('href'), url, lang);
      if (key) listed.add(key);
    } })
    .transform(new Response(html)).arrayBuffer();

  const db = env.TOTALS.getByName('blog');
  const output = new HTMLRewriter().on('html', { element(el) { el.setAttribute('data-counted-site', ''); } });
  if ((isArticle && article) || listed.size) {
    output.on('head', { element(el) { el.append(countStyle, { html: true }); } });
  }
  if (!hasAnalytics) {
    output.on('head', { element(el) { el.append('<script defer src="/JianyeSHI/analytics.js"></script>', { html: true }); } });
    for (const [selector, event] of [
      ['a[href^="mailto:"]', 'email-click'],
      ['a[href="https://github.com/hibouwu"]', 'github-click'],
      ['a[href$="res/cv.pdf"]', 'cv-click'],
      ['a[href$="res/cv-en.pdf"]', 'cv-click'],
    ]) {
      output.on(selector, { element(el) { el.setAttribute('data-umami-event', event); } });
    }
  }
  if (isArticle && article) {
    const total = await db.increment(article);
    output.on('header.article-header .article-meta', { element(el) { el.append(renderCount(total, lang), { html: true }); } });
  } else if (listed.size) {
    const rows = await db.read([...listed]);
    const counts = new Map(rows.map(row => [row.article, row.views]));
    output.on('.post-list a.post-link', { element(el) {
      const key = articleKey(el.getAttribute('href'), url, lang);
      if (key) {
        el.before('<span class="post-entry">', { html: true });
        el.after(renderCount(counts.get(key) ?? 0, lang) + '</span>', { html: true });
      }
    } });
  }
  return output.transform(updated(html, 'text/html; charset=utf-8'));
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/' || url.pathname === base.slice(0, -1)) return Response.redirect(url.origin + base, 302);
    if (!url.pathname.startsWith(base)) return new Response('Not found', { status: 404 });
    if (!['GET', 'HEAD'].includes(request.method)) return new Response(null, { status: 405, headers: { Allow: 'GET, HEAD' } });
    if (url.pathname === base + 'analytics.js') {
      return updated(request.method === 'HEAD' ? null : analyticsScript, 'text/javascript; charset=utf-8');
    }
    // Fetch the published static file without forwarding client cookies or credentials.
    const source = await fetch(origin + url.pathname + url.search, { method: request.method, redirect: 'manual' });
    const location = source.headers.get('Location');
    if (source.status >= 300 && source.status < 400 && location) {
      const next = new URL(location, origin + url.pathname);
      if (next.origin === origin && next.pathname.startsWith(base)) return Response.redirect(url.origin + next.pathname + next.search, source.status);
    }
    if (request.method !== 'GET' || source.status !== 200) return source;
    const type = source.headers.get('Content-Type') || '';
    if (type.startsWith('text/html')) return renderPage(source, url, env);
    if (/^\/JianyeSHI\/feed(?:-en|-fr)?\.xml$/.test(url.pathname)) {
      const xml = (await source.text()).replaceAll('<link href="' + origin + base, '<link href="' + url.origin + base);
      return updated(xml, type);
    }
    return source;
  },
};
