# 写文章与发帖指南

所有博客正文都是纯 Markdown，放在本目录（`posts/`）下；**不要直接修改 `docs/posts/*.html` 或 `docs/index.html`**，它们都由构建脚本自动生成。

## 1. 新建与发布

```bash
# 1. 新建中文草稿（默认带 draft: true，不会发布到首页）
npm run new my-note "笔记标题"

# 2. 写完后删掉 front matter 里的 draft: true，本地生成并检查
npm run build
npm test
python3 -m http.server 8000 --directory docs
```

如果把改好的 `posts/*.md` 直接 push 到 GitHub `main` 分支，`.github/workflows/build-blog.yml` 也会自动重新生成并提交 `docs/`。

## 2. 文件命名与 Front Matter

- 中文原稿：`YYYY-MM-DD-<slug>.zh.md`
- 英文译文（可选）：`YYYY-MM-DD-<slug>.en.md`
- 法语译文（可选）：`YYYY-MM-DD-<slug>.fr.md`

同一个 `<slug>` 的各语言版本会自动互链右上角的 `中文 / EN / FR`；缺少某个译文时，该语言的按钮会回到对应语言的首页（`en.html` / `fr.html`），`hreflang` 也只声明真实存在的译文。只有单语也可以正常发布。

Front Matter 字段：

```yaml
---
title: 文章标题
date: 2026-11-30
topic: kernels    # 可选主栏目：kernels | systems | compilers | architecture | agent-harness | lab
summary: 一句话摘要（用于页面 description 与 RSS）
draft: true       # 可选：为 true 时不生成网页
translated: false # 可选：英文/法语直接写作（非译自中文）时关闭底部的译文说明
---
```

## 3. 支持的 Markdown 语法

- **标题与正文**：支持 `##`、`###`、`####`、列表、引用 `>`、表格和图片（用 Excalidraw 导出浅色透明背景 SVG，可勾选「嵌入场景 / Embed scene」保留二次编辑能力，放到 `posts/res/<slug>/` 下并在文章里写 `res/<slug>/xxx.svg`；构建时会自动复制到 `docs/posts/res/` 并跳过 `.excalidraw` 源文件，独立成行的图片会自动带上居中图注并在深色模式下自动反色适配）。
- **代码高亮**：支持 `cuda`、`cpp`、`c`、`ptx`、`sass`、`python`、`bash`/`sh`。构建脚本会在编译期直接染色，不依赖前端高亮 JS。
- **数学公式**：仅在正文包含公式时按需加载 KaTeX：
  - 行内公式：`$BM \times BN$`（定界符内侧不要留空格）
  - 块级公式：独立一行写 `$$ ... $$` 或前后各一行 `$$`
- **折叠块**：独立成行写 `<details>`（默认折叠；写 `<details open>` 则默认展开），下一行写 `<summary>折叠栏标题</summary>`，内部支持完整 Markdown 段落、列表、公式与代码块，以独立一行的 `</details>` 结束。

## 4. 中译英去 AI 腔规范（翻译 `.zh.md` → `.en.md` 时使用）

让 AI 把中文原稿翻成 `YYYY-MM-DD-<slug>.en.md` 时，遵守以下规则：

1. **只陈述事实，不加戏**：忠实保留中文原稿的实验条件、限定范围、数据与不确定性；不自行拔高结论，不补写原稿没有的展望或总结句。
2. **用短句和直接动词**：优先使用 `use`、`measure`、`check`、`fail`、`show`、`keep`、`split` 等平实动词，把长定语拆成短句。
3. **禁用 AI 套话词**：禁止出现 `delve`、`intricate`、`landscape`、`pivotal`、`crucial`、`underscore`、`showcase`、`testament`、`foster`、`leverage`、`seamless`、`robust`（非技术含义）。
4. **禁用结构化 AI 腔**：
   - 禁止使用 em-dash（`—`）或 en-dash（`–`）连接句子；改用逗号、句号或括号。
   - 禁止 `not X, but Y` / `not just X, but Y` 式伪对比（除非原稿明确在纠正读者误解）。
   - 禁止句尾悬垂 `-ing` 评注（如 `..., highlighting the importance of...`）。
   - 禁止凑三连排比与结尾一句话升华。
5. **保留技术术语原词**：如 `warp specialization`、`swizzle`、`address space`、`lowering`、`barrier phase`、`NVFP4`、`TCGen05` 等直接保留英文技术名词。
6. **保留英文页脚声明**：配对英文文章会自动在底部附带 `Translated from the Chinese original with LLM assistance and reviewed by the author.`（如某篇是直接用英文写的，可在其 `.en.md` 的 front matter 加 `translated: false` 关闭）。

## 5. 中译法规范（翻译 `.zh.md` → `.fr.md` 时使用）

第 4 节的原则同样适用：只陈述事实、短句、保留英文技术术语原词（`warp specialization`、`swizzle`、`lowering` 等不硬译）。法语额外注意：

1. **禁用法语 AI 套话**：如 `plonger dans`、`crucial`、`essentiel`（作空洞强调时）、`il est important de noter que`、`en somme`、`force est de constater`、`véritable`、`incontournable`、`au cœur de`。
2. **不用破折号（`—`、`–`）连接句子**，同样避免伪对比和结尾升华句。
3. **排版**：撇号用 `’`；冒号 `:`、分号、问号、感叹号前和 `« »` 内侧用不换行空格（U+00A0），避免移动端把标点单独折到下一行。代码块里不要替换。
4. **页脚声明**：法语文章底部自动附带 `Traduit de l’original chinois avec l’aide d’un LLM et relu par l’auteur.`，所以发布前请确实通读一遍。
