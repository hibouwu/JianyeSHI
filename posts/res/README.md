# 文章配图与 Excalidraw 操作手册

本目录存放博客文章使用的所有配图与原始画布文件，构建时会同步到发布目录 `docs/posts/res/`。

## 1. 目录结构

按文章 `<slug>` 建子目录，把原始 `.excalidraw` 与导出的 `.svg`（或 `.png` 等位图）放在一起维护：

```text
posts/res/
├── README.md
└── cpu-gemm/
    ├── gemm-ij.excalidraw   # 原始可编辑画布（提交到 Git，不发布到 docs/）
    └── gemm-ij.svg          # 导出的透明手绘 SVG（构建时同步到 docs/posts/res/cpu-gemm/）
```

`npm run build` 会先清理旧的 `docs/posts/res/`，再复制 `posts/res/` 下的所有非隐藏文件，同时**自动跳过 `.excalidraw` 和 `.md` 文件**，不会把源文件或本手册带进发布目录。

## 2. 编辑与导出流程

1. **编辑原图**：用 VS Code 的 Excalidraw 插件打开 `posts/res/<slug>/<name>.excalidraw` 修改，改完后按 **`Ctrl+S`** 保存到磁盘。
2. **本地转为原始手绘 SVG**：在仓库根目录运行一键脚本（仅重转有更新或缺少 `.svg` 的文件）：

   ```bash
   npm run diagrams
   ```

   如需强制重转全部 `.excalidraw`，或只指定单个文件：

   ```bash
   npm run diagrams -- --force
   npm run diagrams -- posts/res/cpu-gemm/gemm-ij.excalidraw
   ```

   脚本内部调用官方 Excalidraw CLI，等价于直接运行：

   ```bash
   npx -y @excalidraw/cli render posts/res/cpu-gemm/gemm-ij.excalidraw \
     --theme light --transparent --out posts/res/cpu-gemm/gemm-ij.svg
   ```

3. **重新构建网站**：

   ```bash
   npm run build
   ```

## 3. 在文章 Markdown 中引用

在 `posts/*.md` 中统一写相对路径 `res/<slug>/<name>.svg`：

```markdown
![矩阵乘法中 $A$ 的第 $i$ 行与 $B$ 的第 $j$ 列做内积，得到 $C_{ij}$](res/cpu-gemm/gemm-ij.svg)
```

- 同一份路径在编辑器 Markdown 预览和生成后的 `docs/posts/*.html` 中都能直接加载，无需改写路径。
- **独占一行**的图片会被 `scripts/build.mjs` 自动包成 `<figure class="article-figure">`，`alt` 文本会渲染为居中的 `<figcaption>`（支持 `$...$` 行内公式与行内代码）。

## 4. 浅色 / 深色模式适配原理

- **导出规范**：始终导出为**浅色（`--theme light`）+ 透明背景（`--transparent`）**的单份 `.svg`，不要导出深浅两份或带白底的图。
- **博客网页**：`docs/minimal.css` 在 `@media (prefers-color-scheme: dark)` 下对 `.article-body img[src$=".svg"]` 自动施加 `filter: invert(100%) hue-rotate(180deg) brightness(1.18) saturate(1.15);`，浅色底保持原图，深色底自动反白并保留色相。
- **VS Code Markdown 预览**：MPE with litvis（`~/.mume/style.less`）与 MPE（`~/.local/state/crossnote/style.less`）已配置仅在深色预览主题（如 `github-dark.css`、`atom-dark.css`）的屏幕预览下启用同一滤镜；切回浅色主题或打印导出 PDF 时自动关闭。
