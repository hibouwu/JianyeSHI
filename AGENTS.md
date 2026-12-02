# Repository Guide for AI Agents

本仓库是个人技术博客与作品站（GitHub Pages 直接从 `docs/` 发布，`docs/.nojekyll` 已启用）。动手修改前先确认以下约定。

## 1. 目录职责与禁止手改的生成产物

- **源码与内容**：
  - `posts/*.md`：中/英/法三语文章源稿（`.zh.md` / `.en.md` / `.fr.md`）。
  - `posts/res/<slug>/`：文章配图源文件（`.excalidraw`）与导出的图片（`.svg` 等）。
  - `scripts/`：静态构建脚本（`build.mjs`）、新建草稿脚本（`new-post.mjs`）、Excalidraw 批量导出脚本（`render-diagrams.mjs`）。
  - `docs/minimal.css`、`docs/contact*.html`、`docs/contact.js`、`docs/res/cv*.pdf`、`docs/favicon*`：手写维护的站点样式、联系页、公开简历与图标。
  - `tests/contact.test.mjs`：站点链接、三语切换、栏目导航、Feed 与联系页回归测试。
- **自动生成产物（禁止直接手动编辑，必须通过 `npm run build` 生成）**：
  - `docs/index.html`、`docs/en.html`、`docs/fr.html`
  - `docs/posts/**`（含文章 HTML 与同步过来的 `docs/posts/res/**`）
  - `docs/topics/**`
  - `docs/feed.xml`、`docs/feed-en.xml`、`docs/feed-fr.xml`

## 2. 六个栏目与 Front Matter

站点采用「5 个技术方向 + 1 个试验田」栏目体系：

| `topic` id | 分组 | 中文 | English | Français |
|---|---|---|---|---|
| `kernels` | `core` | 算子优化 | Kernels | Noyaux |
| `systems` | `core` | 训推系统 | Systems | Systèmes |
| `compilers` | `core` | 编译器 | Compilers | Compilateurs |
| `architecture` | `core` | 芯片架构 | Architecture | Architecture |
| `agent-harness` | `core` | Agent Harness | Agent Harness | Agent Harness |
| `lab` | `side` | 试验田 | Sandbox | Labo |

Front Matter 字段：`title`、`date`、`topic`（可选，单值且须在以上 6 个 id 中）、`summary`、`draft`（`true` 时不发布）、`translated`（`false` 时关闭译文页脚声明）。元笔记可不填 `topic`，仅出现在「全部」列表。

## 3. 配图与 Excalidraw 铁律

- **严禁删除或覆盖用户的 `.excalidraw` 源文件**（如非用户明确要求，不要修改其元素坐标或既有画布内容）。
- **严禁用手写几何 `<svg>` 替代用户的 Excalidraw 图**。必须使用官方 `@excalidraw/cli` 从 `.excalidraw` 原样导出浅色、透明背景的原生手绘 SVG：
  ```bash
  npm run diagrams
  ```
- 详细目录结构、引用路径写法（`res/<slug>/xxx.svg`）与深浅色反色机制见 [posts/res/README.md](posts/res/README.md)。

## 4. 常用命令与文档索引

- `npm run new <slug> "标题"`：在 `posts/` 新建中文草稿。
- `npm run diagrams`：扫描 `posts/res/` 中新增或修改过的 `.excalidraw`，导出同名透明浅色 `.svg`（支持 `--force` 或传入指定文件路径）。
- `npm run build`：从 `posts/` 重新生成全部首页、栏目页、文章页、Atom Feed，并同步 `posts/res/` 图片到 `docs/posts/res/`（跳过 `.excalidraw` 与 `.md`）。
- `npm test`：运行 `tests/contact.test.mjs` 验证页面链接与结构。
- 本地预览：`python3 -m http.server 8000 --directory docs`。
- 相关说明：
  - 写文章与中译英/法规范：[posts/README.md](posts/README.md)
  - 配图与 Excalidraw 手册：[posts/res/README.md](posts/res/README.md)
  - 历史署名核验记录：[AUTHORSHIP_AUDIT.md](AUTHORSHIP_AUDIT.md)（未经明确指示，不要把已撤下的第三方文档重新放回个人站点）
