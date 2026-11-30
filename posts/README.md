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
- 英文译文（可选）：`YYYY-MM-DD-<slug>.en.md`（同一个 `<slug>` 会自动互链右上角的 `中文 / EN`；只有单语也可以正常发布）

Front Matter 字段：

```yaml
---
title: 文章标题
date: 2026-11-30
summary: 一句话摘要（用于页面 description 与 RSS）
draft: true       # 可选：为 true 时不生成网页
translated: false # 可选：仅用于英文原生写作时关闭底部的译文说明
---
```

## 3. 支持的 Markdown 语法

- **标题与正文**：支持 `##`、`###`、`####`、列表、引用 `>`、表格和图片（图片可放到 `docs/res/` 下并在文章里写 `../res/xxx.png`）。
- **代码高亮**：支持 `cuda`、`cpp`、`c`、`ptx`、`sass`、`python`、`bash`/`sh`。构建脚本会在编译期直接染色，不依赖前端高亮 JS。
- **数学公式**：仅在正文包含公式时按需加载 KaTeX：
  - 行内公式：`$BM \times BN$`（定界符内侧不要留空格）
  - 块级公式：独立一行写 `$$ ... $$` 或前后各一行 `$$`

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
