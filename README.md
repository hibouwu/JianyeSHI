# Jianye Shi · CUDA / AI Infra

Source for [hibouwu.github.io/JianyeSHI](https://hibouwu.github.io/JianyeSHI/).

The site is a static technical portfolio focused on CUDA, NVIDIA Blackwell/Thor,
PTX-to-SASS lowering, shared-memory behavior, low-precision GEMM, and AI
Infrastructure. GitHub Pages serves the content from `docs/`.

For a quick local preview:

```bash
python3 -m http.server 8000 --directory docs
```

The homepage uses `docs/minimal.css` and works without JavaScript.
To enable analytics, set `websiteId` and `scriptUrl` in `docs/analytics.js`
from the website’s Umami tracking code. On the published site, Umami counts
page views and clicks on CV, GitHub profile, and email links. Local previews
skip analytics.
Its HTML has no Jekyll front matter and can be previewed directly without a build.
`docs/.nojekyll` tells GitHub Pages to serve `docs/` as-is, without running
Jekyll. The old Jekyll config, theme, layout and committed `_site/` output were
removed. The older French course/project pages and the favicon source PNG now
live in [archive/](archive/README.md), outside the published directory.

The site has three languages: Chinese (`docs/index.html`, the original and
`x-default`), English (`docs/en.html`) and French (`docs/fr.html`). All three
share the same stylesheet, assets and section IDs, and every page's header
switch reads `中文 / EN / FR`. There is no French CV yet, so the French index
links `docs/res/cv-en.pdf` and labels it as English. Per-language strings and
output file names live in the `LANGS` table in `scripts/build.mjs`.
The header language links and alternate-language metadata use relative URLs so
they work both locally and under the GitHub Pages `/JianyeSHI/` base path.
Keep facts, metrics and responsibility boundaries synchronized when editing
any language.

After reviewing the documentation selection, the user requested that all of
these document entries be removed from the website. The documentation section,
navigation and profile shortcuts are now absent in every language and contact
pages. Do not restore them without a new request. Project descriptions and
repository links remain; no source documents in the research repositories were
deleted. The [authorship audit](AUTHORSHIP_AUDIT.md) is a historical record, not
a current publication list. Repository ownership or a commit alone is not proof
of original authorship.

Contact pages are `docs/contact.html`, `docs/contact-en.html` and
`docs/contact-fr.html` (hand-written, not generated). Navigation and
profile contact links open these pages; the footer keeps a direct email link.
All use `shijianye201908@163.com`. The send button is a `mailto:` link, not a
server-side form. `docs/contact.js` enables copying the address and selects it
for manual copying if clipboard access fails. Email links work without JavaScript.
Run `node tests/contact.test.mjs` to check links, cross-page anchors and clipboard
success/fallback behavior. Browser checks also cover both contact languages at
320, 390, 768 and 1440px widths.

## Public lifetime article counts

The [blog with public article counts](https://jianyes.pages.dev/) forwards
requests through the Pages service binding in `pages/` to the existing
Cloudflare Worker in `worker/`. The [original Worker address](https://jianyeshi-blog.jianyeshi-blog.workers.dev/)
serves the same published GitHub Pages site and shares the same article totals.
Each successful GET of an article through the Worker adds one
to its lifetime total in a SQLite-backed Durable Object. Translations share
the same total. Lists read the count without incrementing it. Direct visits to
the GitHub Pages origin bypass the Worker, and visits before deployment have
no recorded count.

From the repository root, run `npx wrangler@4 dev --config worker/wrangler.jsonc`
to preview with a local database, or `npx wrangler@4 deploy --config worker/wrangler.jsonc`
to publish to the signed-in Cloudflare account. The production database is
separate from local preview data.

## Yohaku-inspired blog structure

The 2026-11-30 revision converts the site into a Yohaku-styled
technical blog (`posts/` → `docs/`), keeping full CV details in `docs/res/cv.pdf`
and `docs/res/cv-en.pdf` rather than repeating them on the homepage:

- **Source & build:** Write Markdown notes in `posts/` (see
  [posts/README.md](posts/README.md) for drafting and translation rules) using
  `npm run new <slug> "Title"`, then run `npm run build` (or push to `main` so
  [build-blog.yml](.github/workflows/build-blog.yml) builds automatically) to
  generate:
  - `docs/posts/<slug>.html`, `<slug>-en.html` and `<slug>-fr.html` (static HTML with
    build-time CUDA/PTX/C++ syntax highlighting, on-demand KaTeX math, and no
    Jekyll front matter)
  - `docs/index.html`, `docs/en.html` and `docs/fr.html` (date-ordered post indices)
  - `docs/feed.xml`, `docs/feed-en.xml` and `docs/feed-fr.xml` (Atom feeds)
- **Color & typography:** Warm paper off-white (`#f9f8f5`) in light mode and
  soft warm grey (`#171614`) in dark mode, with a narrow `640px` reading column
  pairing serif headings, sans-serif prose, and monospace dates/code blocks.
- **Public CV & links:** The header links directly to the phone-redacted,
  photo-free public CVs (`docs/res/cv.pdf` and `docs/res/cv-en.pdf`), GitHub,
  Atom RSS feeds, and contact pages.

Local checks (`node scripts/build.mjs`, `node tests/contact.test.mjs`, and
headless Chrome snapshots) verify generated HTML, relative links across root
and `docs/posts/`, Atom feeds, email links, and clipboard fallback behavior.
