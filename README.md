# Jianye Shi · CUDA / AI Infra

Source for [hibouwu.github.io/JianyeSHI](https://hibouwu.github.io/JianyeSHI/).

The site is a static technical portfolio focused on CUDA, NVIDIA Blackwell/Thor,
PTX-to-SASS lowering, shared-memory behavior, low-precision GEMM, and AI
Infrastructure. GitHub Pages serves the content from `docs/`.

For a quick local preview:

```bash
python3 -m http.server 8000 --directory docs
```

The homepage uses `docs/minimal.css`, with no JavaScript or external fonts.
Its HTML has no Jekyll front matter and can be previewed directly without a build.
The older French course/project pages retain `docs/styles.css`.

Chinese is served from `docs/index.html`; the full English profile is
`docs/en.html`. Both pages share the same stylesheet, assets and section IDs.
The header language links and alternate-language metadata use relative URLs so
they work both locally and under the GitHub Pages `/JianyeSHI/` base path.
Keep facts, metrics and responsibility boundaries synchronized when editing
either language.

After reviewing the documentation selection, the user requested that all of
these document entries be removed from the website. The documentation section,
navigation and profile shortcuts are now absent in both languages and contact
pages. Do not restore them without a new request. Project descriptions and
repository links remain; no source documents in the research repositories were
deleted. The [authorship audit](AUTHORSHIP_AUDIT.md) is a historical record, not
a current publication list. Repository ownership or a commit alone is not proof
of original authorship.

Contact pages are `docs/contact.html` and `docs/contact-en.html`. Navigation and
profile contact links open these pages; the footer keeps a direct email link.
Both use `shijianye201908@163.com`. The send button is a `mailto:` link, not a
server-side form. `docs/contact.js` enables copying the address and selects it
for manual copying if clipboard access fails. Email links work without JavaScript.
Run `node tests/contact.test.mjs` to check links, cross-page anchors and clipboard
success/fallback behavior. Browser checks also cover both contact languages at
320, 390, 768 and 1440px widths.

## Yohaku-inspired design

The 2026-11-30 revision adopts a **Yohaku (余白)** minimalist editorial layout to
keep the site distinct from a full-length resume:

- **Color & surface:** Warm paper off-white (`#f9f8f5`) in light mode and soft
  warm grey (`#171614`) in dark mode, using a three-tier neutral scale and a
  single restrained slate-indigo accent (`<= 5%` surface area).
- **Typography & measure:** A narrow `640px` reading column pairing serif
  headings (`serif`), clean body prose (`sans`), and monospace metadata/tags
  (`mono`), with generous vertical whitespace and no top navigation banners or
  ID-photo cards.
- **De-resumed structure:** Detailed bullet-point job duties and timeline tables
  are omitted in favor of two concise introductory paragraphs and an index-style
  `Selected Work` list linking directly to the repositories. To attach a PDF
  resume later, place the file in `docs/res/` (e.g. `docs/res/cv.pdf`) and add a
  link inside `.intro-links` in `docs/index.html` and `docs/en.html`.

Facts and responsibility boundaries remain synchronized across both languages:
the internship entry aligns with the finalized v3 resume (Jun–Sep 2026, CUTLASS
3.x migration pre-research); the PTX work is explicitly framed around static
cases and lowering comparisons; and the C++ training runtime is credited as a
team project with BLAS integration separated from custom SIMD micro-kernels.

Local checks (`node tests/contact.test.mjs` and headless Chrome snapshots across
light/dark themes and desktop/mobile viewports) verify relative links, anchors,
email links, and clipboard fallback behavior.
