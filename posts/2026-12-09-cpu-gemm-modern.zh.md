---
title: CPU 上的高性能稠密矩阵乘法 SGEMM（下）：多核建模、纯 C11 JIT 与现代自适应运行时
date: 2026-12-09
topic: kernels
draft: true
summary: 将分块参数的形式化建模体系扩展至多核波次、重复打包放大与双 CCD 缓存域分解（v10–v13，16 核锁频 2.401 GHz 下达 1122.47 GFLOPS，占理论峰值 91.3%），进而引入零外部依赖的纯 C11 硬件自省、解析求解微校准与 VEX/EVEX 运行时 JIT（v14–v15），并推进至无全局栅栏工作窃取、瘦长矩阵 BRGEMM + Split-K、寄存器级后处理融合与超 L3 流式写回（v16–v18）。
---

## 导言

> **[待撰写章节骨架]**
> - 承接上篇收尾的三道静态边界：单核 C intrinsics 与手写汇编虽已逼近 `2.401 GHz` 下理论峰值的 95%（`70.35 GFLOPS`），但离线宏锁参在跨拓扑（单核 → 单 CCD 8 核 → 双 CCD 16 核）、跨同架构不同代际处理器以及偏离规则大方阵的真实负载（极小矩阵、大模型解码瘦矩阵、后处理融合、超 64 MiB L3 大矩阵）上会系统性失配。
> - 明确本篇统一实验标尺：全程继续锁定 `AMD Ryzen 9 8940HX`（16 物理核，双 CCD 共 64 MiB Non-Inclusive Victim L3）于 `2.401 GHz`（8 核峰值 `614.66 GFLOPS`，16 核峰值 `1229.31 GFLOPS`），以真正的多线程 `OpenBLAS 0.3.29` 双架构后端（默认 `Cooperlake` AVX-512 与 `OPENBLAS_CORETYPE=Zen` AVX2）为公平参照，所有跨同架构 CPU 自适应能力均通过本机同频受控多态实验（强制 AVX2 降级、单/双 CCD、`8+2` 不对称绑核与单核背景干扰注入）严格验证。

## 静态多核与双 CCD 拓扑的形式化扩展模型

> **[待撰写章节骨架 · 对应 `cpu-sgemm/docs/BLOCKING_MODEL.md` §5]**
> 计划配图：Excalidraw 手绘机理图 `res/cpu-gemm-modern/gemm-mt-ccd-ownership.svg`（对比 2D 折叠跨行块边界重复 `pack_a` 与双 CCD 列域局部 `TEAM_B` 切分结构）。

### 多核符号扩充与缓冲区所有权矩阵

> - 增补多核形式化符号：工作线程数 $T$、活跃 L3/CCD 域数 $G \in \{1, 2\}$、第 $g$ 域线程数 $T_g$、行宏块数 $I = \lceil M / m_c \rceil$ 与列微面板数 $J = \lceil c / n_r \rceil$。
> - 列出表 5.1：`v10`（`omp_ic`，私有 `B_c` + 单屏障）→ `v11`（`omp_shared_b`，全队协作打包 `TEAM_B` + RAW/WAR 双全局屏障）→ `v12`（`omp_ic_jr`，二维字典序静态切片）→ `v13`（`omp_ccd`，按 L3/CCD 切分列域 + 域本地 `TEAM_B` + 64 B 对齐域内反向自旋屏障）的四级所有权与同步演进表。

### 1D `ic` 并行的波次利用率与全局屏障交叉

> - 推导 1D `ic` 静态划分下的理想波次利用率精确等式：$\eta_{\text{wave}}(M, m_c, T) = \frac{I}{T \lceil I / T \rceil}$，刻画多核必须剧烈压缩 $m_c$ 的一阶驱动力，并说明每 `(jc, pc)` 步新增全芯片全局屏障在中小尺寸与跨 CCD 拓扑下的固定开销交叉。

### 2D `(ic, jr)` 折叠调度的重复 `pack_a` 双口径精确计数

> - 从连续一维任务区间 $[a_t, b_t)$ 导出单线程跨越行块数 $D_t = \lfloor (b_t - 1)/J \rfloor - \lfloor a_t / J \rfloor + 1$、全队 `pack_a` 调用总数 $C_{\text{pack\_a}}^{(jc, pc)} = I + B_{\text{split}}$，以及按实际有效行高 $r_i$ 加权的源矩阵 `A` 读取字节放大倍数 $\alpha_{\text{bytes}}^{(jc, pc)}$。
> - 完整保留精确核算实例：`N=256, MC=120, T=16` 下调用放大率 `5.33×`、字节放大率 `4.25×`；收缩至 `MC=16` 时 $B_{\text{split}} = 0$，两项放大率双双降至精确的 `1.00×`。

### 双 CCD 列域分解与奇数微面板边界不对称

> - 导出按各域线程占比切分总列微面板 $P = \lceil N / n_r \rceil$ 的精确区间 $[p_g, p_{g+1})$ 与域本地 `TEAM_B` 截断请求体积。
> - 精确分析奇数面板数（如 `N=1025, NR=32, P=33`）在双域等线程（$G=2, T_0=T_1=8$）下产生的 `16 : 17`（`512 : 513` 列）跨域工作量不对称，以及单微面板等耗时算术比值 `-2.94%` 与 `v13 / v12` 配对基准之间的口径区分。

## 静态多核演进实证与跨拓扑参数漂移（`v10` → `v13`）

> **[待撰写章节骨架 · 数据源：`results/fedora/tonight_7h/20261208-231357/phase4/` 与 `search_mt/`]**

### 持久并行区开销、行块收缩与共享 `B_c` 的尺寸交叉：`v10` → `v11`

> - `step10_1t` 配对确认持久化 `#pragma omp parallel` 与线程局部工作区在 1T 下的框架损耗低于 `0.2%`（全部留出尺寸 `equivalent`）。
> - 展示 M-A 中 `v10@16T` 将 `MC` 从 `16` 放大至 `120` 导致五尺寸几何平均从 `933.65` 暴跌至 `395.06 GFLOPS`（`-57.69%`）的实测证据；对比 `step11` 在单 CCD `8T_8p0`（全留出尺寸 `+3.67%` 至 `+9.69%` `superior`）与双 CCD `16T_8p8`（`N=384, 768` 回落 `-13.88%, -5.42%`，`N >= 1023` 反转至 `+11.51%`）的拓扑交叉。

### 二维折叠与双 CCD 局部共享突破千 GFLOPS：`v12` → `v13`

> - 计划直铺图表：`h4_mt_v13_16T_8p8_mc_nc.svg`（对比单核深 `MC` 高原向多核 `MC=16` 窄带与宽 `NC` 平台的迁移），并嵌入交互组件 `res/cpu-gemm-modern/wave3-multicore-static.html`（集成 `8+0 / 4+4 / 16T` 全部 M-A/M-B 热力图、强扩展曲线与 `paired_mt` 结果）。
> - 解读 `v12` 在尾块不均尺寸 `N=1025` 上的 `+10.46%`（`8+0`）与 `+19.65%`（`16T`）提升，以及为何 2D 调度后 `MC=16` 仍比 `MC=120` 快 `+19.54%`。
> - 解读 `v13` 双 CCD 分域收益：单 CCD `8+0` 同参对照验证自旋屏障零额外损耗；双 CCD `16T` 下同参五尺寸均分跃升 `+13.91%`（`880.64 -> 1003.14 GFLOPS`），扩展曲线在 `N=2048` 达 **`1122.47 GFLOPS`**（相对单核 `v8` 强扩展 `15.31×`，达 16 核条件峰值的 `91.3%`），`N=1536..3840` 追平或小胜 `openblas_zen_mt`（附 `stepctrl_v13_asm` 证明多核下 C intrinsics 与手写汇编微块差异 `< 0.8%`）。

### 现有网格证据边界与离线锁参的死胡同

> - 如实声明 M-A/M-B 预限边界（未含 `4×32`、`KC > 256`、`MC = 8`）及多核反证探针补测结果。
> - 点明核心矛盾：即便在同一台机器上，从 `1T` 到 `16T` 最优配置也从 `4×32 / 128×2048×768` 彻底翻转到 `8×32 / 16×1536×256`（离线多核搜索又跑了 2448 个测量进程），同时 `N=64`、`N=384` 与 `N=1025` 暴露了静态分块与固定切分的结构性盲区。

## 终结离线暴搜：纯 C11 硬件自省、求解器与运行时 JIT（`v14` → `v15`）

> **[待撰写章节骨架 · 对应源码：`src/jit_solver.c`、`src/jit_x86.c`、`src/v14_jit_1t.c`、`src/v15_jit_ccd.c`]**
> 计划配图：Excalidraw 手绘架构图 `res/cpu-gemm-modern/gemm-jit-runtime-pipeline.svg`（`CPUID/sysfs` 自省 → 形式化求解与正逆序微校准 → `W^X` 只读代码表与打包/`SUP` 双路径分派）。

### 运行时硬件与缓存/CCD 拓扑自省

> - 详解 `CPUID`（Leaf `0x01 / 0x07 / 0x04 / 0x8000001D`）加 `_xgetbv(0)` 操作系统寄存器状态校验与零堆分配 `sysfs` 回退机制；宿主 C 编译单元保持 **0 条 `VEX/EVEX` 指令**，确保任意同架构低 ISA 主机在运行时降级前绝不触发 `SIGILL`。
> - 结合 `sched_getaffinity` 与 `thread_siblings_list` / `cache/index3/id` 自动剔除 SMT 兄弟逻辑核并归纳活跃 L3/CCD 域拓扑。

### 解析模型代码化求解与预热期 `ABBA` 微校准

> - 展示如何把形式化模型直接写成微秒级求解函数：根据实测缓存容量自动导出 `(mc, nc, kc)` 与小矩阵免打包阈值 `sup_max_n`（本机 AVX-512 下自动导出 `128×2048×768`，强制 `SGEMM_JIT_ISA=avx2` 降级模式下自动导出 `6×16 / 126×2048×768`）。
> - 阐述 `pthread_once` 初始化阶段在独立匿名 `mmap` 热缓冲上执行的毫秒级正逆序 `AB..BA` 微校准与 AVX-512 降频回退守卫，保证正式计时窗口内零编译、零锁、零堆分配且不干扰 `128 KiB mmap` 矩阵页对齐契约。

### `W^X` 只读代码缓存、反汇编对拍与 `SUP` 免打包快路径：`v14_jit_1t`

> - 聚焦架构设计与反汇编验证（不展开十六进制指令位编码）：展示 `PROT_READ | PROT_WRITE` 生成后 `mprotect` 封存为 `PROT_READ | PROT_EXEC` 的安全生命周期，贴出 JIT 生成的主块、`1..mr` 精确行尾块与单掩码列尾块反汇编，对比静态 `v8/v9` 说明为何确定性寄存器分配彻底淘汰了 `SCHEDULE_FENCE`。
> - 推导小/瘦矩阵打包亏损阈值并落地 `SUP` 免打包直算 JIT 微内核：单核 `N=64` 冲上 ~`74 GFLOPS`（理论峰值的 `98%` 以上），一举填平此前打包路径相对 OpenBLAS 小矩阵快路径的落差，同时在 `N=513` 等余数尺寸与大尺寸上全面持平或小胜 `v8`。

### 合流多核拓扑自适应与跨 CCD 奇偶均衡修复：`v15_jit_ccd`

> - 将 `(M, N, K, T, G)` 多核动态行块收缩、极小矩阵多核自动降线程直算保护与纯 C11 JIT 合流，并通过对余数微面板的跨域细粒度均衡拆分修复 `v13` 在 `N=1025`（33 面板）上的 `-2.54%` 回落（附 `N=1025 vs 1056` 对照）。

## 去全局栅栏的异步并发与异构大小核自适应（`v16_worksteal`）

> **[待撰写章节骨架 · 对应源码：`src/v16_worksteal.c` 与 `experiments/exp16_worksteal.sh`]**
> 计划配图：Excalidraw 手绘状态机与调度图 `res/cpu-gemm-modern/gemm-lockfree-worksteal.svg`（每 CCD 双槽位环形 `B_c[2]`、微面板三态原子按需打包与行块优先跨桶窃取）。

### 消除 RAW 与 WAR 全局屏障的三条并发不变量

> - **双槽位环形 `B_c[2]` 防 WAR 竞争**：分析直接删去 `COMPUTE` 尾屏障引发的快线程覆写风险，用奇偶双槽位与本域活跃读者归零确认无锁解耦相邻 `pc` 步。
> - **微面板三态原子按需打包防 RAW 栅栏**：每条 `NR` 微面板维护缓存行隔离的 `UNPACKED -> PACKING -> READY` 原子状态，消费者按需抢占打包或转向已就绪列带。
> - **按 CCD 分桶、完整 `ic` 行块优先的动态游标 + 跨桶尾部窃取**：在 $I \ge 2 T_g$ 时以完整 `ic` 行块为任务单元确保**唯一一次 `pack_a`**（根除 `v12` 跨行块重复打包），算完本域后跨 CCD 窃取剩余任务，无需手工配置核间算力权重。

### 同构提速与本机同频不对称核 / 背景受扰验证

> - 报告 `v15 -> v16` 在标准 `8+0 / 4+4 / 16T` 下消除中小尺寸硬屏障等待的配对收益。
> - 报告本机 `2.401 GHz` 同频下的 **`8+2` 跨 CCD 不对称核绑定（`CPU 0-7, 8-9`）** 与 **单核背景干扰注入** 两组受控实验，对比静态切片（`v15`）与动态工作窃取（`v16`）的中位吞吐及单次调用 `p95 / p99` 尾延迟分布。

## 走出方阵：推理瘦矩阵、算子融合与超 L3 流式收官（`v17` → `v18`）

> **[待撰写章节骨架 · 对应源码：`src/v17_brgemm_splitk.c`、`src/v18_prepack_nt.c`]**

### 非方阵并发、后处理往返与片外 RFO 流量的形式化判据

> - 引入向后兼容的通用矩形与融合接口 `sgemm_ex(M, N, K, lda, ldb, ldc, epilogue)` 及四类公平对比基线（双架构 OpenBLAS 矩形 `cblas_sgemm`、`OpenBLAS + omp simd` 两趟满宽向量化后处理基线、在线打包 `v17` vs 离线预打包 `v18` 双基线）。
> - 建立三项扩展形式化判据：① 输出瓦片密度门限 $N_{\text{tiles}, MN} = \lceil M / m_r \rceil \lceil N / n_r \rceil < 2 T$ 与 `Split-K` 切分数 $S_K$ 选择公式；② Non-Inclusive Victim L3 跨趟尾块保留机制；③ 绕过 x86 Write-Allocate（RFO）将片外冷 `C` 流量从 $8 M N$ 字节减半至 $4 M N$ 字节的条件式非临时写四道硬门禁。

### `BRGEMM` 批量归约、`Split-K` 与寄存器级 Epilogue 融合：`v17`

> - 纯 C11 JIT 生成 `BRGEMM` 跨块指针数组连续累加原语，在大模型解码瘦长矩阵族（`M ∈ {1, 4, 8, 16, 32}, K ∈ {2048, 4096, 8192}`）上驱动无锁对齐局部缓冲 `C_part[s]` 并行计算与 SIMD 向量规约，展示平均占核数与吞吐相对 `v16` 的量级提升。
> - 区分中间归约批次纯累加入口与末轮 Epilogue 入口，在累加寄存器落盘前原地融合 `alpha / beta / bias / ReLU`，实测对比 `OpenBLAS + omp simd` 两趟扫描省去一次 `C` 内存往返的净收益。

### 静态权重预打包、Victim L3 蛇形序与条件式 `vmovntps`：`v18`

> - `sgemm_prepack_b` 持久化句柄按当前机器求解的 `(nr, nc, kc, G)` 一次性并行预排右矩阵，量化推理重复调用下剥离 `pack_b` 与面板同步的端到端加速。
> - 在溢出 64 MiB 双 CCD L3 的超大矩阵（`N ∈ {3840, 4096, 5120, 6144}`，三矩阵达 `168–432 MiB`）上，分步实测奇偶正逆蛇形遍历序与四门禁只写 `vmovntps + _mm_sfence()` 的独立净收益，并解释为何在多趟读改写末轮对已驻留缓存的 `C` 行误用 `vmovntps` 会触发强制冲刷反优化。

## 全系列 `v0` → `v18` 跨负载总览与向低精度/Tile 指令的延展

> **[待撰写章节骨架]**
> - 计划嵌入终极交互组件：`res/cpu-gemm-modern/wave4-modern-workloads.html`（汇总规则方阵、小矩阵 `SUP`、强制 AVX2 降级与 `8+2` 不对称核自适应、LLM 瘦矩阵 `Split-K`、Epilogue 融合、权重预打包及超 L3 大矩阵全维度实测对比）。
> - 收束从 `v0`（`0.20 GFLOPS`）到 `v18`（千 GFLOPS 级全场景自适应引擎）的完整因果链。
> - 简述架构延展性：同一套「三层形式化建模 + 运行时自省微校准 + 纯 C11 JIT + 无锁分域工作窃取」框架，只需将微面板从单元素步进替换为 K-pair / K-quad 交错打包（VNNI 布局），即可平滑映射至现代 x86 的 `AVX512-BF16`（`vdpbf16ps`）、`AVX-VNNI` 以及 `AMX` 二维 Tile 矩阵乘指令。

## 参考文献

1. Tyler M. Smith, Robert A. van de Geijn, Mikhail Smelyanskiy, Jeff R. Hammond, and Field G. Van Zee, *Anatomy of High-Performance Many-Threaded Matrix Multiplication*, IEEE IPDPS, 2014.
2. Kamen Yotov, Xiaoming Li, Gang Ren, Maria Garzaran, David Padua, Keshav Pingali, and Paul Stodghill, *Is Search Really Necessary to Generate High-Performance BLAS?*, Proceedings of the IEEE, 93(2), 2005.
3. Alexander Heinecke, Greg Henry, Maxwell Hutchinson, and Hans Pabst, *LIBXSMM: Accelerating Small Matrix Multiplications by Runtime Code Generation*, ACM/IEEE SC16, 2016.
4. Field G. Van Zee, *The BLIS Approach to Skinny Matrix Multiplication*, UT Austin SHPC Technical Presentation, 2019.
5. Justine Tunney, *LLaMA Now Goes Faster on CPUs (`llamafile` `tinyBLAS`)*, 2024, [justine.lol/matmul](https://justine.lol/matmul/).
6. Sandra Catalán, Francisco D. Igual, Rafael Mayo, Rafael Rodríguez-Sánchez, and Enrique S. Quintana-Ortí, *Architecture-Aware Configuration and Scheduling of Matrix Multiplication on Asymmetric Multicore Processors*, Cluster Computing, 19(3), 2016.
7. Evangelos Georganas et al., *High-Performance Deep Learning via a Single Building Block* (arXiv:1906.06440, 2019) & *Tensor Processing Primitives: A Programming Abstraction for Efficiency and Portability in Deep Learning & HPC Workloads*, ACM/IEEE SC21, 2021.
8. H. T. Kung, Vikas Natesh, and Andrew Sabot, *CAKE: Matrix Multiplication Using Constant-Bandwidth Blocks*, ACM/IEEE SC21, 2021.
9. Adrián Castelló, Julian Bellavita, Grace Dinh, Yuka Ikarashi, and Héctor Martínez, *Tackling the Matrix Multiplication Micro-kernel Generation with Exo*, arXiv:2310.17408, 2023.
10. Marat Dukhan, *Accelerating TensorFlow Lite with XNNPACK Integration*, Google Research / TensorFlow Blog, 2020.
11. 本文完整源码与实验复现脚本：[github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm](https://github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm)。
