---
title: "High-Performance SGEMM on Modern CPUs (Part 2): Multicore Modeling, Pure C11 JIT, and Adaptive Runtime"
date: 2026-12-09
topic: kernels
summary: "Extends formal blocking models to multicore waves, duplicate packing amplification, and dual-CCD cache-domain decomposition (v10-v13, reaching 1122.47 GFLOPS on 16 cores at 2.401 GHz); implements zero-dependency pure C11 hardware probing, analytical micro-calibration, and W^X VEX/EVEX runtime JIT (v14-v15); and removes per-step double barriers via dual-slot work stealing (cutting p99 tail latency under single-core interference by 44.5%-46.1%, a 1.80x-1.86x reduction), skinny-matrix BRGEMM + Split-K / Column-SUP (1.80x-6.90x speedup over OpenBLAS Zen in online inference), epilogue fusion, and weight prepacking (v16-v18, reaching 1178.81 GFLOPS on square matrices at 95.9% of peak and 8.04x on prepacked skinny matrices)."
---

## Introduction

At the end of [Part 1 (Single-Core Memory Hierarchy Evolution and Microarchitectural Analytical Modeling)](cpu-gemm-en.html), single-precision matrix multiplication (SGEMM) on a single Zen 4 physical core locked at `2.401 GHz` reached `73.28 GFLOPS` (`95.4%` of the `76.83 GFLOPS` single-core theoretical peak). That static macro-compiled approach also hit three walls:

1. **Parameter mismatch under multicore and dual-chiplet topologies**: Applying the single-core optimal deep row block `MC=128` directly to 16 cores leaves only 2 row blocks at `N=256`, keeping 14 cores idle throughout the call. On this machine, the 16 physical cores are split across two physically separate compute dies (dual CCDs, each with 8 cores and a private `32 MiB` L3), so shared packing buffers and global barriers shift the optimal blocking parameters.
2. **Portability limits of static binaries**: An executable compiled with hardcoded `-mavx512f` and `-DMR/-DNR/-DMC` flags triggers `SIGILL` as soon as it runs on an AVX2-only processor. On small matrices such as `N=64`, unconditional packing also costs more in copy traffic than it saves in compute.
3. **Blind spots on non-square shapes and real inference workloads**: Skinny matrices in LLM autoregressive decoding (such as `M=4, N=4096, K=4096`), elementwise `bias + ReLU` fusion at the tail of linear layers, cross-request prepacking reuse for static weights, and low-traffic streaming stores for huge matrices that overflow the `64 MiB` L3 cannot be handled well by one fixed square five-loop nest.

Part 2 addresses these three problems in sequence. First, inside the static compilation framework, we extend the formal blocking model to multicore waves, 2D collapsed duplicate packing, and dual-CCD column-domain decomposition (`v10` to `v13`), measuring the parameter drift from 1 to 16 cores at a locked `2.401 GHz`. Next, we build runtime hardware probing, analytical micro-calibration, in-memory `VEX/EVEX` JIT code generation (sealing code pages from `RW` to `RX`), and an unpacked fast path for small matrices in pure C11 with zero external dependencies (`v14` to `v15`). Finally, we remove both synchronization barriers per `pc` step via domain-bucketed dynamic work stealing (`v16`), and add `BRGEMM + Split-K / Column-SUP` for skinny matrices, epilogue operator fusion, weight prepacking, and conditional streaming stores above L3 capacity (`v17` to `v18`). The static baseline (`v0`-`v13`) lives at [github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm](https://github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm), while the modern runtime implementations (`v14`-`v18`) and frequency-locked reproduction suite sit in the local `cpu-sgemm/` directory of the same repository (pending push alongside both experiment snapshots).

### Multicore Testbed, Dual-CCD Memory Hierarchy, and Fair Baselines

All formal benchmarks run on the same `AMD Ryzen 9 8940HX` workstation (Zen 4, 16 physical cores, 32 logical threads), with boost disabled and all participating physical cores locked to the base clock of `2.401 GHz`. At `32 FLOP` per core per cycle, the conditional theoretical peak for each thread count is:

$$
\text{Peak}(T) = 32 \times T \times 2.401 \text{ GFLOPS} = \begin{cases} 76.83 \text{ GFLOPS}, & T = 1 \\ 307.33 \text{ GFLOPS}, & T = 4 \\ 614.66 \text{ GFLOPS}, & T = 8 \\ 1229.31 \text{ GFLOPS}, & T = 16 \end{cases}
$$

Unlike single-core runs that only exercise the private `32 KiB` L1d and `1 MiB` L2, multicore execution is shaped by the **dual-CCD (Core Complex Die) package topology**:

- **Two separate `32 MiB` non-inclusive victim L3 caches**: Physical cores `CPU 0-7` reside on `CCD 0` and share the first `32 MiB` L3; physical cores `CPU 8-15` reside on `CCD 1` and share the second `32 MiB` L3. The chip's `64 MiB` total L3 is physically split across two dies.
- **Cross-CCD Infinity Fabric cost**: When cores on `CCD 1` read a shared buffer residing in `CCD 0`'s L3, or when all 16 cores spin on a single global atomic barrier, cache-coherency messages and cache lines cross the I/O Die interconnect on the package substrate. Latency is higher than an intra-CCD L3 hit, and cross-die bandwidth is bounded by the fabric links.
- **Non-inclusive victim L3 behavior**: Zen 4's L3 holds cache lines evicted from the private L2 caches of cores on the same CCD. When a shared micropanel is evicted from one core's private L2, it stays in the local `32 MiB` L3 for other cores in the same domain to reuse, avoiding main-memory round-trips.

![AMD Ryzen 7000 Series (Zen 4) dual-CCD and central I/O die (cIOD) package interconnect topology: the two independent CCDs on the left each contain 8 cores sharing a 32 MiB L3, connected via Infinity Fabric die-to-die links rated at 32 B/cycle read (cIOD to CCD) and 16 B/cycle write (CCD to cIOD) to the central cIOD memory controllers and dual-channel DDR5 DRAM](res/cpu-gemm-modern/amd-zen4-2ccd-ciod-topology.png)

<details>
<summary>Details: Core-pinning topologies, dual-ISA multithreaded OpenBLAS baselines, and controlled polymorphic validation</summary>

- **Four physical-core pinning topologies**: SMT siblings are disabled throughout (binding only physical cores `0-15`), with `OMP_PLACES=cores` and `OMP_PROC_BIND=close`. We test `4T (4+0)` (`CPU 0-3`), single-CCD full load `8T (8+0)` (`CPU 0-7`, active domain count $G=1$), cross-CCD split `8T (4+4)` (`CPU 0-3, 8-11`, still 8 cores but spanning two `32 MiB` L3 caches, $G=2$), and full-chip `16T (8+8)` (`CPU 0-15`, $G=2$). Comparing `8+0` against `4+4` at identical core count isolates the hardware cost of cross-CCD shared buffers and cross-die synchronization.
- **Dual-ISA multithreaded `OpenBLAS 0.3.29` baselines**: To avoid unfair comparisons against single-threaded libraries or poorly matched code paths, multicore tests include two genuine multithreaded OpenBLAS baselines: (1) `openblas` (default OpenMP build, auto-dispatching to the `Cooperlake` AVX-512 multithreaded kernel); (2) `openblas_zen` (the same OpenMP library forced via `OPENBLAS_CORETYPE=Zen` onto the hand-written `Zen` AVX2 multithreaded assembly path). On 16-core Zen 4, `openblas_zen` consistently outperforms default `Cooperlake` by `4%-7%` for `N >= 1023`, so large-matrix comparisons below use the stronger `openblas_zen` as the primary reference.
- **Controlled polymorphic tests at locked clock**: Because all measurements run on one frequency-locked workstation, runtime hardware probing and dynamic scheduling are tested via controlled mode switches at `2.401 GHz` to isolate each software mechanism: setting `SGEMM_JIT_ISA=avx2` disables AVX-512 to check solver fallback to `6x16`; switching among `1T / 8+0 / 4+4 / 16T` checks cache-domain adaptation; and `taskset -c 0-7,8-9` creates an asymmetric `8+2` cross-CCD topology alongside single-core background interference to measure tail-latency absorption under lock-free work stealing.
</details>

## Formal Extension to Multicore and Dual-CCD Topologies

The single-core GotoBLAS five-loop nest (outer `jc` over column macroblocks $n_c$, `pc` over depth blocks $k_c$, `ic` over row macroblocks $m_c$, and inner `jr / ir` calling the $m_r \times n_r$ microkernel) performs two packing steps: every `(jc, pc)` step packs a $k_c \times n_c$ submatrix of $B$ into `B_c`, and every `ic` step packs an $m_c \times k_c$ submatrix of $A$ into `A_c`.

Scaling this loop nest to $T$ physical cores requires preventing write conflicts on output tiles of $C$, while deciding who packs `B_c` and `A_c`, who reuses them, and where threads synchronize. Across `v10` to `v13`, we test four static parallel schemes using the following notation:

- **Worker threads and cache domains**: total active worker threads $T$, number of active L3/CCD cache domains $G \in \{1, 2\}$, and thread count $T_g$ in domain $g$ (with $\sum_{g=0}^{G-1} T_g = T$).
- **Macroblock and micropanel task counts**: total row macroblocks $I = \lceil M / m_c \rceil$; column micropanels $J = \lceil c / n_r \rceil$ within the current column macroblock's effective width $c = \min(N - j_c, n_c)$; and total column micropanels $P = \lceil N / n_r \rceil$ across the full matrix.

![Evolution of buffer ownership and barrier synchronization across four static multicore versions: left (v10) uses per-thread private B_c, causing idle cores per wave and up to 16 redundant pack_b calls; center (v11 and v12) shares a single chip-wide TEAM_B, causing cross-CCD fabric reads and duplicate pack_a at 2D split boundaries; right (v13) partitions column micropanels per CCD and synchronizes via intra-domain spin barriers](res/cpu-gemm-modern/gemm-mt-ccd-ownership-en.svg)

The ownership matrix below summarizes the differences across the four versions:

| Version | `B_c` Ownership and Packing | `A_c` Ownership and Task Partitioning | Barriers per `(jc, pc)` Step | Resolved Issue and Remaining Bottleneck |
| --- | --- | --- | --- | --- |
| `v10` (`omp_ic`) | Private `PRIVATE_B` per thread; every thread assigned at least 1 `ic` block runs a full `pack_b` | Private `PRIVATE_A` per thread; 1D static split over `ic` | 1 chip-wide barrier (end of `ic` loop) | Simplest implementation; repeats `pack_b` up to $T$ times and leaves cores idle when $I$ is not a multiple of $T$ |
| `v11` (`omp_shared_b`) | Single team-wide `TEAM_B`; all threads cooperate once in parallel along `jr` | Private `PRIVATE_A` per thread; 1D static split over `ic` | 2 chip-wide barriers (post-`pack_b` RAW guard + post-`ic` WAR guard) | Removes redundant `pack_b`; dual-CCD suffers cross-die `TEAM_B` reads and an extra 16-core global barrier |
| `v12` (`omp_ic_jr`) | Same as `v11` (single team-wide `TEAM_B`) | Private `PRIVATE_A` per thread; `(ic, jr)` collapsed into 2D static tasks | 2 chip-wide barriers | Eliminates idle cores from small $I$ or remainder waves; threads crossing an `ic` boundary repeat `pack_a` |
| `v13` (`omp_ccd`) | Per-CCD local `TEAM_B[g]`; only the $T_g$ cores in domain $g$ pack its column band | Private `PRIVATE_A` per thread; independent 2D `(ic, jr)` static split within each domain's panel range | 2 **intra-CCD** `64 B`-isolated atomic spin barriers | Removes cross-CCD `B_c` fabric traffic and chip-wide hot-loop barriers; leaves a `16:17` imbalance for odd panel counts $P$ |

Three closed-form formulas account for the parameter drift observed from 1 core to 16 cores.

### 1. Wave Utilization Under 1D `ic` Parallelism and Row-Block Shrinkage

In `v10` and `v11`, each `(jc, pc)` step distributes $I = \lceil M / m_c \rceil$ row macroblocks statically across $T$ cores. Treating each row block as one unit of work, completing $I$ blocks requires at least $\lceil I / T \rceil$ rounds (waves), yielding the **1D wave utilization** $\eta_{\text{wave}}$:

$$
\eta_{\text{wave}}(M, m_c, T) = \frac{I}{T \left\lceil I / T \right\rceil}, \qquad I = \left\lceil \frac{M}{m_c} \right\rceil
$$

Plugging the single-core optimal row block height $m_c = 128$ (or the nearby `8x32`-aligned value $m_c = 120$) into $T = 16$ cores gives:

- At $M = 256$, $I = \lceil 256 / 120 \rceil = 3$, so only 3 cores compute while 13 sit idle at the barrier, giving $\eta_{\text{wave}} = 3 / 16 = \mathbf{18.75\%}$.
- At $M = 2048$, $I = \lceil 2048 / 120 \rceil = 18$: wave 1 saturates all 16 cores, and wave 2 runs on only 2 cores while 14 wait, giving $\eta_{\text{wave}} = 18 / 32 = \mathbf{56.25\%}$. In `v10`, all 16 active threads also repeat `pack_b` over the entire `B_c` block.
- Shrinking the row block sharply to $m_c = 16$ (just two `8x32` microtiles high) produces $I = 16$ at $M = 256$ (1 full wave, $\eta_{\text{wave}} = 100\%$) and $I = 128$ at $M = 2048$ (8 full waves, $\eta_{\text{wave}} = 100\%$).

This wave-filling constraint is the first force driving $m_c$ down from over a hundred rows on 1 core to `16` rows on 16 cores.

<details>
<summary>Note: Why replacing up to 16 pack_b calls with 1 collaborative pack_b in v11 slows down small matrices on dual CCDs</summary>

Having 16 cores pack one shared `TEAM_B` in `v11` removes redundant packing work, but adds two fixed costs in the hot loop:

1. **Doubled hot-loop barriers (RAW + WAR)**: In `v10`, each thread writes its own `PRIVATE_B` and only waits at one barrier after the `ic` loop. In `v11`, threads must hit a chip-wide barrier right after collaborative `pack_b` (preventing fast threads from reading uninitialized `B_c`, a Read-After-Write hazard) and a second chip-wide barrier after the `ic` loop (preventing fast threads in the next `pc` step from overwriting `B_c` while slow threads still read it, a Write-After-Read hazard).
2. **Cross-CCD memory traffic**: Although the OS sees a single NUMA node on this machine, cache lines written to `TEAM_B` by cores on one CCD must cross Infinity Fabric when read by cores on the other CCD. For smaller matrices (`N=384, 768`), a `(jc, pc)` step takes only tens of microseconds, so two 16-core cross-die barriers plus fabric reads cost more than the packing work saved. Collaborative packing only pays off once $N \ge 1023$, where each `B_c` panel is reused across a hundred or more row blocks.
</details>

### 2. Dual Accounting for Duplicate `pack_a` Under 2D `(ic, jr)` Collapse

To eliminate idle cores in 1D `ic` scheduling, `v12` (`omp_ic_jr`) flattens the $I$ row macroblocks and $J$ column micropanels into $I \cdot J$ two-dimensional tasks via `#pragma omp for collapse(2) schedule(static)`, assigning each thread $t$ a contiguous 1D index range $[a_t, b_t)$ in lexicographical order (`ic` outer, `jr` inner). At `M=N=256` with $I = 3, J = 8$, all 16 cores now receive work out of the 24 subtasks.

However, because `PRIVATE_A` is thread-private, **if thread $t$'s slice $[a_t, b_t)$ touches even 1 `jr` micropanel of row block $i$, thread $t$ must run a full `pack_a` over all $k_c$ depth elements of row block $i$**. For a non-empty slice $[a_t, b_t)$, the number of distinct `ic` blocks $D_t$ touched by thread $t$ and the team-wide `pack_a` call count per `(jc, pc)` step are:

$$
D_t = \left\lfloor \frac{b_t - 1}{J} \right\rfloor - \left\lfloor \frac{a_t}{J} \right\rfloor + 1, \qquad C_{\text{pack\_a}}^{(jc, pc)} = \sum_{t:\, a_t < b_t} D_t = I + B_{\text{split}}
$$

Here $B_{\text{split}} \in [0, T - 1]$ counts the split points that land inside a row block ($a_t \bmod J \neq 0$), dividing that row block across multiple threads. Since the trailing remainder block may have an effective height $r_i = \min(M - i m_c, m_c) < m_c$, real bandwidth inflation must also weight each `pack_a` call by row height, giving the **effective source-`A` read byte amplification** $\alpha_{\text{bytes}}^{(jc, pc)}$:

$$
\alpha_{\text{bytes}}^{(jc, pc)} = \frac{1}{M} \sum_{t:\, a_t < b_t}\ \sum_{i = \lfloor a_t / J \rfloor}^{\lfloor (b_t - 1) / J \rfloor} r_i
$$

Evaluating square `M=N=256, MR=8, NR=32, NC=512, T=16` under two row-block heights yields:

- **Single-core-style `MC=120`**: $I = 3$ (actual row heights $r_0 = 120, r_1 = 120, r_2 = 16$) and $J = 256 / 32 = 8$, giving $3 \times 8 = 24$ tasks. Under GCC `libgomp`'s static partition, the first 8 threads take 2 tasks each and the last 8 threads take 1 task each, so row blocks $i = 0, 1, 2$ are touched by **4, 4, and 8 threads** respectively (tasks `0..7` and `8..15` each span 4 two-task threads, while `16..23` go to 8 one-task threads). `pack_a` calls jump from 3 to $4 + 4 + 8 = 16$ (**`5.33x` call amplification**), and weighted source reads reach $4 \times 120 + 4 \times 120 + 8 \times 16 = 1088$ rows (**`4.25x` byte amplification** over 256 rows).
- **Fine-grained `MC=16`**: At the same `N=256`, $I = 16$ and $J = 8$ yield 128 tasks, so thread $t$ gets the exact full row band $a_t = 8t$ to $8t + 8$ ($a_t \bmod 8 = 0$). With zero intra-block splits ($B_{\text{split}} = 0$), **both call amplification and byte amplification drop back to `1.00x`**.

Even after 2D collapse removes wave starvation, duplicate `pack_a` amplification still keeps the multicore optimum pinned at small `MC`.

![Coupled comparison of 1D wave starvation and 2D-collapsed duplicate pack_a across 16 cores (M=N=256, NR=32): left, 1D row parallelism with MC=120 produces only 3 blocks, stalling 13 cores at the barrier (18.75% wave utilization at N=256, and -57.69% 5-size geometric mean vs MC=16 at 16T); center, 2D collapse spreads 24 tasks across all 16 cores, but threads sharing a row block re-pack private A_c, driving 5.33x pack_a call amplification and 4.25x byte amplification; right, shrinking to MC=16 aligns each core to full row bands with 100% wave utilization and 1.00x packing amplification](res/cpu-gemm-modern/gemm-mt-wave-packa-amplification-en.svg)

### 3. Dual-CCD Column-Domain Decomposition and Odd-Panel Boundary Asymmetry

To eliminate cross-CCD reads of a shared `TEAM_B` and chip-wide barriers in `v11 / v12`, `v13` (`omp_ccd`) reads each thread's physical core ID at parallel-region entry and groups the $T$ workers into $G$ compact L3 cache domains (with cumulative thread counts $C_0 = 0, C_{g+1} = C_g + T_g$). It then partitions the $P = \lceil N / n_r \rceil$ total column micropanels into disjoint ranges $[p_g, p_{g+1})$ proportional to each domain's thread share:

$$
p_g = \left\lfloor \frac{P \cdot C_g}{T} \right\rfloor, \qquad \text{col\_begin}_g = \min(N,\, p_g n_r), \qquad \text{col\_end}_g = \min(N,\, p_{g+1} n_r)
$$

Once partitioned, the two CCDs are decoupled along the column dimension for the entire GEMM call: the lead thread of `CCD 0` allocates `TEAM_B[0]` only for its own column width, and its 8 cores pack, read, and synchronize exclusively inside `CCD 0`'s `32 MiB` L3 using a `64 B`-aligned C11 atomic sense-reversing barrier. `CCD 1` runs independently inside the second `32 MiB` L3. There is no shared `B_c` buffer between CCDs, no write overlap in $C$, and no chip-wide barrier inside the compute loop.

The floor operation $\lfloor P \cdot C_g / T \rfloor$, however, leaves a predictable boundary imbalance whenever $P$ is odd. At `N=1025`, `NR=32`, and equal dual-CCD pinning ($G=2, T_0 = T_1 = 8$):

- The matrix has $P = \lceil 1025 / 32 \rceil = \mathbf{33}$ column micropanels (odd), placing the cut at $p_1 = \lfloor 33 \times 8 / 16 \rfloor = 16$.
- `CCD 0` gets `16` micropanels (`512` columns), while `CCD 1` gets `17` micropanels (`513` columns; micropanel 33 has only 1 active column and 31 zero-padded columns, yet still runs full `pack_b` and dual-vector masked microkernels).

Wall-clock time is governed by the slower `CCD 1` (17 panels). Assuming equal time per micropanel, the slow-domain bottleneck incurs a pure arithmetic throughput penalty of $\frac{33}{2 \times 17} - 1 = -2.94\%$. The experiments below directly capture this odd-even micropanel effect at `N=1025`, and `v15` eliminates it by splitting the boundary micropanel along rows.

<details>
<summary>Note: How the C11 atomic sense-reversing barrier avoids cross-round deadlocks inside a single CCD</summary>

Standard OpenMP `#pragma omp barrier` synchronizes all 16 threads in the parallel region and offers no syntax to synchronize only the 8 threads on one CCD. Therefore `v13` allocates one `64 B` cache-line-aligned `struct ccd_group_state` per active cache domain, holding `size`, an atomic countdown `count` (initialized to `size`), and a phase polarity bit `sense` (initialized to `0`).

A single countdown reset to `size` on zero suffers from a re-entry race: if the last arriving thread resets `count` to `size` and a fast thread immediately enters the next barrier and decrements `count`, a slow thread that has not yet exited the previous spin loop sees `count != size` (or misses the zero transition) and deadlocks. In a sense-reversing barrier, each thread first flips its thread-local target polarity `my_sense = !*local_sense`. If `atomic_fetch_sub(&g->count, 1) == 1` (identifying the last thread in the domain to arrive), it resets `g->count` to `g->size` and flips `g->sense` to `my_sense` with `memory_order_release`, waking all peers in the domain at once. The first $T_g - 1$ threads execute `pause` while spinning on `atomic_load_explicit(&g->sense, memory_order_acquire) != my_sense`. Alternating target polarity between odd and even rounds prevents cross-round re-entry races and confines all atomic traffic to the local CCD's L3 (domains with `size <= 1` return immediately without waiting).
</details>

## Empirical Multicore Evolution and Cross-Topology Drift (`v10` to `v13`)

To prevent stale single-core parameters from masking multicore performance, we ran independent multi-stage parameter searches for `v10` through `v13` across `8T (8+0)`, `8T (4+4)`, and `16T (8+8)` (compiling 248 candidate configurations and running 2,528 search processes): Stage M-A screened microkernel shapes and `KC` on `{256, 512, 1024, 2048, 3072}`, Stage M-B swept a `7x6` `MC x NC` grid, Stage M-C swept microkernel and packing prefetch distances, Stage M-D locked the winner with 8 forward/reverse verification rounds, and finally 12-process `ABBA` paired confidence intervals were measured on **7 held-out sizes never seen during search**: `{384, 768, 1023, 1025, 1536, 2560, 3840}`.

### 1. Row-Block Contraction and Single/Dual-CCD Crossover (`v10` to `v11`)

First, a single-thread same-parameter control (`step10_1t`) checks parallel framework overhead by running `v10` at `1T` with the exact `v8` blocking. Across the 7 held-out sizes, differences stay between `-0.20%` and `-0.05%`, and all 95% confidence intervals lie inside the `±1.0%` equivalence band. This confirms that the persistent OpenMP parallel region and thread-local `mmap` workspace add negligible overhead.

Moving to 16 cores (`16T, 8+8`) immediately shifts the optimal microkernel and blocking from single-core `v8`'s `4x32 / MC=128, NC=2048, KC=768` to **`8x32 / MC=16, NC=1024..1536, KC=256`**:

![Row-block MC migration from single-core deep blocking to fine-grained values on 16 cores (dual CCD): left shows throughput decay of v10, v12, and v13 as MC increases at fixed NC=1536; right shows the 16T MC x NC response surface and >=99% peak plateau for v13](res/cpu-gemm-modern/data-mt-mc-drift-en.svg)

Comparing the left panel above with the held-out `ABBA` paired plot below confirms both predictions from the previous section:

- **Large row blocks collapse 16-core throughput**: In Stage M-A at fixed `8x32, NC=512, KC=256`, `v10@16T` reaches a 5-size geometric mean of `933.65 GFLOPS` at `MC=16`; raising `MC` to the single-core preference `120` drops the geometric mean to `395.06 GFLOPS` (**`-57.69%`**, with `N=256` falling from `797.0` to `142.7 GFLOPS` due to 13 idle cores). The M-B curve at fixed `NC=1536` (orange line, left panel) reproduces the same steep decline from `MC=16` (`933.3`) down to `MC=192` (`325.7`).
- **Single- vs. dual-CCD crossover of shared `TEAM_B` (dashed brown vs. solid orange below)**: Inside a single CCD `8T (8+0)` (dashed brown), all 8 cores share one `32 MiB` L3, so removing 7 redundant `pack_b` passes in `v11` yields a consistent **`+3.67%` to `+9.69%`** speedup across all 7 held-out sizes. Expanding to dual CCD `16T (8+8)` (solid orange), the added chip-wide barrier and cross-CCD `TEAM_B` reads make `v11` slower than private-buffer `v10` at `N=384` (**`-13.88%`**) and `N=768` (**`-5.42%`**), reversing into a **`+1.27%` to `+11.51%`** net gain only at `N >= 1023` where reuse amortizes the cross-die cost.

![Held-out 12-process ABBA paired comparisons across multicore versions: shows the single- vs. dual-CCD crossover from v10 to v11, v12 fixing remainder-wave sizes, and v13 dual-CCD domain splitting lifting all sizes except the N=1025 odd-panel drop](res/cpu-gemm-modern/data-mt-paired-abba-en.svg)

### 2. Fixing Remainder Waves via 2D Collapse and Breaking 1100 GFLOPS via Dual-CCD Domains (`v12` to `v13`)

Following the blue (`v11 -> v12`) and green (`v12 -> v13`) curves above alongside the full-range trend plot below shows how the next two versions remove the remaining bottlenecks:

- **`v12` 2D collapse eliminates remainder-wave stalls (blue line)**: When the row-block count is a multiple of 16 ($I \bmod 16 = 0$, at `768, 1536, 2560, 3840`), `v12` matches `v11` within `±0.4%`. On uneven row-block counts such as `N=384` ($I=24$ at `MC=16`, i.e., 1.5 waves across 16 cores) and the odd boundary `N=1025` ($I=65$, leaving 15 cores idle after 4 full waves), 2D `(ic, jr)` splitting yields **`+19.19%`** and **`+19.65%`** jumps at 16 cores (and `+10.46%` at `N=1025` on single-CCD `8+0`). Even with wave starvation gone, `v12@16T` in Stage M-A at `MC=16` (`868.50 GFLOPS`) still beats `MC=120` (`726.55 GFLOPS`) by **`+19.54%`**, matching the duplicate `pack_a` byte-amplification formula.
- **`v13` dual-CCD column decomposition reaches `1122 GFLOPS` (green line and solid green curve below)**: In the single-CCD `8T (8+0)` same-parameter check (`stepctrl_v13_8p0_same`, $G=1$), `v13` differs from `v12` by only `-0.08%` to `+0.27%` over `N=768..3840`, showing near-zero overhead from topology probing and intra-domain atomic barriers. Under dual-CCD `16T (8+8)` with the **exact same blocking parameters** `8x32 / 16x1536x256`, confining `TEAM_B` and hot-loop barriers inside each CCD lifts the 5-size search geometric mean from `v12`'s `880.64` to **`1003.14 GFLOPS` (`+13.91%`)**. On held-out `N=384` and `N=768`, `v13` gains **`+25.54%`** and **`+14.25%`**, recovering the small- and medium-matrix throughput lost in `v11`.

![Scaling trends from v10 to v13 vs. dual-ISA multithreaded OpenBLAS on 16 cores at 2.401 GHz (left) and cross-domain / odd-panel boundary neighbor comparisons (right)](res/cpu-gemm-modern/trend-mt-v10-v13-en.svg)

On the full scaling curve (left panel above), `v13` at `16T` hits **`1122.47 GFLOPS`** at `N=2048` (`15.31 ms` per call), a **`15.31x`** strong-scaling speedup over single-core `v8` (`73.29 GFLOPS`), corresponding to **`95.7%`** parallel efficiency and **`91.3%`** of the `1229.31 GFLOPS` 16-core theoretical peak at `2.401 GHz`. Against multithreaded hand-written assembly OpenBLAS, `v13` leads both baselines across `N=128..1024` (`752.1` vs. `328.7 GFLOPS` at `N=256`, `2.29x` faster), matches the stronger `openblas_zen` statistically at `N=2048` (`1122.47 vs 1122.04`) and held-out `N=1536, 2560`, and trails by `1.85%-2.95%` at `N=3072, 3840, 4096`. In addition, a 4-process same-shape control (`stepctrl_v13_asm`, locked at `12x32 / 12x1536x256`) replacing `v13`'s C intrinsics microkernel with hand-written assembly differs by only `+0.12%` to `+0.78%` across the 7 held-out sizes at `16T` (`1023, 1025` statistically equivalent; the other five CIs straddle `+1.0%`), showing that the C microkernel with a zero-instruction compiler barrier performs close to hand-written assembly at 16 cores as well.

The interactive dashboard below gathers the throughput and peak-utilization curves for `v10` through `v13` across all four pinning topologies (`16T 8+8`, `8T 8+0`, `8T 4+4`, `4T 4+0`), 9 `ABBA` paired confidence-interval sets, all 10 `MC x NC` search heatmaps, and strong-scaling efficiency charts:

![Interactive dashboard for static multicore v10-v13 at 2.401 GHz: cross-topology throughput curves, ABBA paired tests, dual-CCD heatmaps, and strong-scaling efficiency](res/cpu-gemm-modern/wave3-multicore-static-en.html)

Median throughput (in GFLOPS) across 10 standard sizes on 16-core dual-CCD (`16T, 8+8`) and 8-core single/cross-CCD (`8T, 8+0` / `8T, 4+4`):

| Version and Locked Config | N=64 | N=128 | N=256 | N=512 | N=1023 | N=1024 | N=1025 | N=2048 | N=3072 | N=4096 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v8` (`1T` baseline, `4x32 / 128x2048x768`) | 57.15 | 65.00 | 69.25 | 71.94 | 72.67 | 73.05 | 70.44 | 73.29 | 72.87 | 72.82 |
| `v10` (`16T`, `8x32 / 16x1024x256`) | 73.57 | 298.96 | 798.28 | 925.32 | 985.12 | 1005.12 | 763.51 | 978.82 | 986.56 | 1013.55 |
| `v11` (`16T`, `8x32 / 16x1536x256`) | 64.49 | 280.67 | 506.29 | 877.47 | 996.36 | 1013.12 | 788.89 | 1076.43 | 1095.53 | 1098.58 |
| `v12` (`16T`, `8x32 / 16x1536x256`) | 72.77 | 240.97 | 496.87 | 877.42 | 999.08 | 1013.58 | 946.15 | 1077.13 | 1096.37 | 1098.83 |
| `v13` (`16T` dual-CCD, `8x32 / 16x1536x256`) | 51.00 | 279.89 | 752.12 | 1009.97 | 1051.56 | 1071.25 | 921.97 | **1122.47** | 1114.71 | 1102.15 |
| `openblas` (`16T`, default `Cooperlake` AVX-512) | 73.15 | 85.66 | 328.68 | 773.48 | 910.62 | 976.19 | 940.38 | 1065.47 | 1095.30 | 1064.05 |
| `openblas_zen` (`16T`, `Zen` AVX2 asm) | 49.55 | 82.74 | 316.53 | 781.04 | 945.76 | 1034.56 | 991.41 | 1122.04 | **1138.13** | **1135.65** |
| `v13` (`8T 8+0` single-CCD, `8x32 / 16x1536x256`) | 80.83 | 290.70 | 479.13 | 545.73 | 558.53 | 565.17 | 527.20 | 561.54 | 563.99 | 559.47 |
| `v13` (`8T 4+4` cross-CCD, `8x32 / 16x1536x256`) | 70.51 | 261.55 | 468.42 | 531.62 | 535.44 | 548.10 | 475.89 | 566.24 | 563.56 | 557.45 |

### 3. Grid Boundaries and Structural Limits of Compile-Time Macros

Two methodological boundaries apply to the dataset above, and they also expose the structural limits of compile-time macros:

<details>
<summary>Details: Pre-bounded ranges of the M-A/M-B grids and the two metrics for the N=1025 odd-panel drop</summary>

- **Pre-bounded multicore search grids**: Stage M-A only covered `{8x32, 10x32, 12x32, 16x16} x KC in {128, 160, 256}`, omitting the single-core shape `4x32` and `KC > 256` (the winning `KC=256` hit the upper boundary). Stage M-B started `MC` at `2*MR = 16` (`{16, 32, 48, 64, 96, 128, 192}`) without probing `MC = 1*MR = 8`. Strictly speaking, the data shows that within `[16, 192]`, optimal `MC` pushes toward the fine-grained `16-32` lower edge (`exp15` later adds counter-probe checks for `4x32`, `MC=8`, and `KC=384, 512` to close these boundaries).
- **Two baselines for the `N=1025` `-2.54%` drop**: The earlier arithmetic figure $\frac{33}{2 \times 17} - 1 = -2.94\%$ compares a `16:17` slow domain against an ideal `16.5:16.5` split within `v13` alone. In contrast, the `-2.54%` drop on the green paired curve at `N=1025` (`-5.48%` under `8T 4+4`) compares `v13` against `v12`, mixing the efficiency difference on the single-column masked tail panel `p=32` with `v12`'s cross-die shared `B_c` baseline. Under either definition, whole-panel partitioning cannot balance an odd panel count, which explains why static `v13` falls below `v12` at `N=1025` (verified directly in `v15` once the boundary panel is split by row).
</details>

Comparing single-core `v8` against 16-core `v13` highlights two hard limits of compile-time macro tuning:

1. **Opposite constraints on the same machine across thread counts and matrix sizes**: Single-core execution wants `4x32 / MC=128, KC=768` for deep amortization, while 16-core medium-to-large matrices want `8x32 / MC=16, KC=256` for wave balance and zero duplicate `pack_a`. Yet at `N=64`, waking 16 cores plus packing drops throughput to `51.00 GFLOPS`, slower than single-core `v8` (`57.15 GFLOPS`) and unpacked `openblas` (`73.24 GFLOPS`). One static compile-time configuration cannot serve both `N=64` and `N=4096`, or `1T` and `16T`.
2. **Offline exhaustive search does not scale across machines**: Tuning just these versions compiled and ran thousands of binaries. Deploying onto a machine with a different cache hierarchy, core count, or ISA cannot wait for a seven-hour offline grid sweep.

The solution is direct: **encode the analytical model directly in C, probe the CPU's ISA, caches, and CCD topology at startup, compute blocking parameters online in microseconds, and JIT-compile the matching machine-code microkernels in memory.**

## From Offline Search to Pure C11 Hardware Probing, Solver, and Runtime JIT (`v14` to `v15`)

Runtime JIT code generation often brings to mind tens of thousands of lines of C++ dependencies such as LLVM, `asmjit`, or `Xbyak`. In reality, a GEMM microkernel uses a narrow, regular set of instructions: general-purpose counter arithmetic, vector zeroing, vector loads and stores, scalar broadcasts, and FMA multiply-adds. In `src/jit_solver.c` and `src/jit_x86.c`, roughly 2,200 lines of standard C11 with zero external dependencies implement a complete **hardware probe -> analytical solver & micro-calibration -> `W^X` machine-code emitter** pipeline:

![Pure C11 runtime probing, analytical solver, and W^X JIT pipeline: stage 1 uses a zero-VEX host to probe CPUID/XGETBV and cache/CCD topology; stage 2 runs the analytical solver and ABBA warmup micro-calibration on isolated anonymous mmap buffers; stage 3 emits machine code, seals pages with mprotect to read-execute, and dispatches either the SUP direct path or the five-loop packed path](res/cpu-gemm-modern/gemm-jit-runtime-pipeline-en.svg)

Below we trace each stage of the pipeline to show how it maintains cross-generation safety and microkernel speed without external libraries.

### 1. Zero-`VEX/EVEX` Host Binary and Hardware/Topology Probing

Compiling an entire `.c` file with `-march=native` or `-mavx512f` lets the compiler emit `EVEX` or `BMI2` instructions even for struct initialization or workspace zeroing inside `main()`. On an older AVX2 CPU, the process crashes with `SIGILL` before the CPU detection function even executes.

In `CMakeLists.txt`, all 13 modern runtime host and shared compilation units (`jit_*.c`, `v14`-`v18`, `workspace.c`, `registry.c`, and the benchmark/validation harnesses) are compiled under strict `-march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -mno-avx512f` flags. Byte-level scanning of all 13 object files via `objdump -dr` confirms **strictly 0** `VEX / EVEX / BMI2` instructions outside `target`-attributed functions dispatched only after `CPUID + XGETBV` validation. After starting safely on baseline x86-64 instructions, runtime probing runs in three steps:

1. **Dual verification of ISA and OS register context (`CPUID + XGETBV`)**: Hardware AVX-512 support does not guarantee that the OS kernel saves `ZMM` and opmask state on context switches. `jit_detect_hw` queries `CPUID` Leaf `1` for `OSXSAVE`, `AVX`, and `FMA`, then executes the unprivileged `xgetbv(0)` instruction to read `XCR0`: AVX2 is enabled only if `0x6` (`XMM + YMM` state) is set, and AVX-512 is enabled only if `0xE6` (`opmask k0-k7`, `ZMM_Hi256`, and `Hi16_ZMM` state) is set alongside the `AVX512F` bit in `CPUID` Leaf `7`.
2. **Heap-free cache geometry probing**: `jit_detect_hw` first reads `CPUID` Leaf `0x04` (Intel) and `0x8000001D` (AMD extended cache topology) directly from registers to compute L1d, L2, and per-domain L3 sizes, associativity, and line sizes. In virtualized environments where cache leaves are masked, it falls back to raw `open / read / close` syscalls on `/sys/devices/system/cpu/cpu0/cache/index*`, avoiding `fopen` and `malloc` completely so the glibc heap allocator is untouched and the `+64 B` intra-page alignment contract for matrices under `128 KiB` stays intact.
3. **Physical-core identification and active CCD grouping**: `jit_get_topology` reads `sysfs` entries `physical_package_id`, `core_id`, and `cache/index3/id` to distinguish physical cores from SMT siblings sharing one FMA pipeline and map L3 domain membership. At parallel-region entry, `sched_getcpu()` dynamically packs the active worker threads into a compact array of L3/CCD domains (automatically detecting `16` physical cores and `2` active `32 MiB` L3 domains on this machine).

<details>
<summary>Note: Why CPUID alone is not enough and XGETBV on XCR0 is mandatory</summary>

`CPUID` only reports which execution units exist in silicon, not whether the OS kernel or hypervisor has allocated context-save space for extended registers. AVX-512 adds 8 mask registers `k0-k7`, the upper 256 bits of `zmm0-zmm15`, and 16 new `zmm16-zmm31` registers, totaling `1.5 KiB` of per-thread state. If the OS disables those `XSAVE` state bits at boot (such as in stripped-down container kernels or older hypervisors), executing any `EVEX` instruction in user space immediately raises `#UD` (invalid opcode, `SIGILL`).

Standard x86 runtime probing therefore checks two things in order: (1) `CPUID.(EAX=1):ECX.OSXSAVE[bit 27]` to confirm the kernel enabled `XSAVE/XGETBV`; (2) user-mode `xgetbv(0)` on `XCR0` to confirm bits `1-2` (`XMM + YMM`, mask `0x6`) for `VEX`, or bits `1-2` and `5-7` (`opmask + ZMM_Hi256 + Hi16_ZMM`, mask `0xE6`) for `EVEX`.
</details>

### 2. Analytical Solver and `pthread_once` Warmup Micro-Calibration

Given the probed tuple `(has_avx512f, L1d, L2, L3, physical_cores, num_domains)`, `jit_solver.c` evaluates the analytical models from Part 1 and this part directly in C:

- **Dual-regime analytical candidate generation (1T vs. MT)**: When private $S_{L2} \ge 512\text{ KiB}$ ($S_{L2}$ and $S_{L3}$ denote per-core private L2 and per-domain shared L3) and AVX-512 is present, the single-core solver generates double-pumped streaming deep-blocking candidates (`4/6/8/12x32`, anchored around $m_c \approx 128$, deriving `126x2048x768` or `128x2048x768` from $4(m_c + n_r)k_c \approx 0.43 S_{L2}$ and $4 k_c n_c \approx 0.20 S_{L3}$ capped at `2048`; if $S_{L2} < 512\text{ KiB}$, it falls back to the classic L1d-anchored formula). Under AVX2-only execution, it switches to the spill-free dual-column `6x16` shape and derives `126x2048x768`. On the multicore path (`make_mt_candidate`), because `MC` shrinks to $m_c \le 4 m_r \le 32$, even doubling depth to $k_c = 512$ leaves private $|A_c| + |B_r| = 4(32 + 32) \times 512 = 128\text{ KiB}$, just `12.5%` of a `1 MiB` L2. On large-L3 machines, the solver uses $k_c \approx \min(S_{L2}/2048,\ 0.10 S_{L3}/2048)$ (with `64`-alignment, `[96, 512]` clamping, and small-L3 down-scaling) alongside per-domain shared $|B_c| = 4 k_c n_c \le 0.10 S_{L3}$ (aligned to $8 n_r$ and clamped at `1536`) to emit **`8x32 / NC=1536, KC=512`** (or **`6x16 / NC=1536, KC=512`** under pure AVX2), cutting outer $C$ load/store passes and queue switches in half relative to the old static `KC=256` ceiling.
- **Millisecond `AB..BA` warmup calibration and downclocking guard**: During one-time `pthread_once` initialization, the solver tests 3-5 analytical candidates (including an AVX2 `6x16` reference) on an isolated anonymous `mmap` buffer using 3 pairs of `120x192x256` micro-runs (choosing a common multiple of all candidates' `MR/NR` to avoid tail bias), taking only a few milliseconds in total. On older Intel CPUs where heavy AVX-512 execution triggers severe frequency downclocking below AVX2 `6x16`, the calibration guard automatically selects the AVX2 kernels; on Zen 4, it locks AVX-512 and unmaps the temporary calibration buffer. After warmup, formal calls reuse the sealed code table and existing thread-local anonymous `mmap` workspaces with no further JIT compilation or lock contention.
- **Per-call dynamic row-block selection `jit_choose_mt_blocking(M, N, K, T, G)`**: Given matrix height $M$ and active thread/domain counts, the runtime estimates average threads per domain $t_g = \lceil T / G \rceil$ (`8` for `16T` dual-CCD, `5` for `10T 8+2`), chooses $m_c \in \{1, 2, 4\} \cdot m_r$ (`8-32` rows) to balance wave fill and task granularity, and pairs it with the L3/L2-derived $(n_c, k_c)$.

### 3. `W^X` Sealed Code Tables, Disassembly Verification, and Small-Matrix `SUP` Fast Path (`v14_jit_1t`)

Production operator libraries (`oneDNN`, `XNNPACK`, `BLIS`, `LIBXSMM`) favor runtime machine-code generation over compiler intrinsics for three structural reasons visible directly in `src/jit_x86.c` and its emitted disassembly:

1. **Strict `W^X` (Write XOR Execute) memory safety**: `jit_arena_init` allocates an anonymous `mmap` region with `PROT_READ | PROT_WRITE` only. After emitting all microkernels sequentially, `jit_arena_seal` calls `mprotect(base, cap, PROT_READ | PROT_EXEC)`, permanently stripping write permission and granting execute permission. No `RWX` page exists at any point in the process lifetime.
2. **Deterministic register allocation without `SCHEDULE_FENCE`**: The emitter hard-assigns architectural registers: under AVX-512, `zmm0..zmm(2*mr-1)` hold accumulators (`zmm0..15` for `8x32`, up to `zmm0..23` for `12x32`), `zmm28, zmm29` hold the preloaded left and right halves of $B$, and `zmm30, zmm31` alternate for adjacent-row broadcasts of $A$ (under AVX2, `ymm0..11` accumulate, `ymm12..13` load $B$, and `ymm14` broadcasts $A$). The compiler never reorders instructions to hoist broadcasts early across rows, preventing register spills at the source.
3. **Branchless specialized microkernels for every row count from `1` to `MR`**: In statically compiled `v8` (`MR=4`), a trailing `rows = 3` block still zero-pads row 4 during packing, runs all 4 rows of FMAs, and branches `if (r < rows)` on store-back. In contrast, `jit_compile_ukernel_set` compiles every combination of `rows = 1..mr` and the three column-tail modes (`FULL`, `TAIL_LO` for `<= 16` columns, `TAIL_HI` for `17..31` columns) inside a single `256 KiB` arena, populating `uk.packed[rows][col_mode]`.

Disassembling the live `rows = 3, nr = 32` right-edge masked microkernel emitted by `jit_x86.c` with `objdump -D -b binary -m i386:x86-64` matches this register map instruction for instruction:

```text
# Live disassembly of the 3x32 right-edge masked microkernel emitted by jit_x86.c
# (4x unrolled main loop omitted; below is the 1x tail loop from 0x1c5 and masked store)
# zmm0..5: exact 3 rows x 2 accumulators | zmm28..29: B vectors | zmm30..31: alternating A broadcasts | k1: right-half mask
 1c5: 62 61 7c 48 28 22       vmovaps (%rdx),%zmm28               # aligned load B[p, 0..15]
 1cb: 62 61 7c 48 28 6a 01    vmovaps 0x40(%rdx),%zmm29           # aligned load B[p, 16..31]
 1d2: 62 62 7d 48 18 36       vbroadcastss (%rsi),%zmm30          # broadcast A[0, p] -> zmm30
 1d8: 62 92 0d 40 b8 c4       vfmadd231ps %zmm28,%zmm30,%zmm0     # row 0, left 16 cols
 1de: 62 92 0d 40 b8 cd       vfmadd231ps %zmm29,%zmm30,%zmm1     # row 0, right 16 cols
 1e4: 62 62 7d 48 18 7e 01    vbroadcastss 0x4(%rsi),%zmm31       # broadcast A[1, p] -> zmm31
 1eb: 62 92 05 40 b8 d4       vfmadd231ps %zmm28,%zmm31,%zmm2     # row 1, left 16 cols
 1f1: 62 92 05 40 b8 dd       vfmadd231ps %zmm29,%zmm31,%zmm3     # row 1, right 16 cols
 1f7: 62 62 7d 48 18 76 02    vbroadcastss 0x8(%rsi),%zmm30       # reuse zmm30 to broadcast A[2, p]
 1fe: 62 92 0d 40 b8 e4       vfmadd231ps %zmm28,%zmm30,%zmm4     # row 2, left 16 cols
 204: 62 92 0d 40 b8 ed       vfmadd231ps %zmm29,%zmm30,%zmm5     # row 2, right 16 cols (no padded row)
 20a: 48 83 c6 0c             add    $0xc,%rsi                    # compact A advance: 3*4 = 12 bytes
 20e: 48 81 c2 80 00 00 00    add    $0x80,%rdx                   # B advance: 32*4 = 128 bytes
 215: ff cf                   dec    %edi
 217: 0f 85 a8 ff ff ff       jne    0x1c5
 21d: 62 f1 7c 48 11 01       vmovups %zmm0,(%rcx)                # store full left 16 cols to C
 223: 62 f1 7c 49 11 49 01    vmovups %zmm1,0x40(%rcx){%k1}       # masked store right tail cols via k1
 ...
 24a: c5 f8 77                vzeroupper
 24d: c3                      ret
```

On top of JIT code generation, `v14` (`jit_1t`) fixes the small-matrix packing regression from Part 1. At `N=64`, the five-loop packed path (`57.48 GFLOPS`) trailed OpenBLAS (`73.33 GFLOPS`) because packing amortization collapsed:

- Packing `A` and `B` writes $2 N^2$ floats for only $2 N^3$ FLOPs. At $N = 64$, all three matrices occupy `48 KiB`, fitting inside the `1 MiB` private L2 (`256 B` row stride across 12 `4 KiB` pages, well below the 72-entry L1 DTLB), so packing gives zero locality gain while adding $2 N^2$ extra reads/writes and loop overhead.
- To fix this, `src/v14_jit_1t.c` adds three strategies for small and skinny shapes: (1) **`SUP` (Small/Skinny Unpacked) in-place direct path**: `jit_x86.c` emits `uk.sup[1..6][col_mode]` (iterating with `sup_mr = 6`), using general `lda_bytes` and `ldb_bytes` strides to run a 4x-unrolled register outer product directly on $A$ and $B$. When using default scalar epilogue (`alpha=1, beta in {0, 1}`, no `bias/ReLU`), `sup_max_n > 0`, no `4 KiB` set-conflict stride on `lda`, and any of three triggers holds (all three dimensions `<= N_sup = 128`, skinny height $M \le 6$, or narrow width $N \le n_r$), `v14` runs `SUP` directly and returns; (2) **Balanced `M in {7, 8}` tiling on AVX2**: when taking the packed path under AVX2 (`mr = 6`) without forced `MC` locking and $M \in \{7, 8\}$, `v14` switches packed `mr` to `4` (splitting `7` as `4+3` and `8` as `4+4` instead of `6+1` or `6+2` tails); (3) **Two-level L2 sub-blocking for wide-`N` skinny packed shapes**: on the packed path without forced `MC`, when a matrix fits in one row macroblock but is very wide ($M \le m_c$ and $N > 8 n_r$, such as `8x2048x256` or `16x4096x512`), `v14` flips to outer `pc` ($k_{c,\text{eff}} \le 256$) and inner column bands `jc = 8 * n_r`, packing each `A_c` slice once and keeping it resident in L1d/L2 across the width of $B$.

<details>
<summary>Note: W^X page lifecycle and zero-branch dispatch via the JIT function table</summary>

- **Why strict `W^X` matters**: Naive JIT tutorials allocate `PROT_READ | PROT_WRITE | PROT_EXEC` (`RWX`) pages. Any out-of-bounds write elsewhere in the process can overwrite instructions in that page, and hardened Linux policies (such as SELinux `execmem`) reject `RWX` mappings. `jit_x86.c` emits all bytes into `PROT_READ | PROT_WRITE` memory during `pthread_once`, aligns every entry point to `64 B` with `0xCC` (`int3` trap) padding in between, and calls `mprotect(..., PROT_READ | PROT_EXEC)` once to freeze the arena as read-only code. Any subsequent stray write raises a segmentation fault immediately.
- **How 2D function tables eliminate inner branches**: `jit_compile_ukernel_set` compiles `packed[1..mr][0..2]`, `sup[1..6][0..2]`, and `brgemm[1..mr][0..2]` into one contiguous `256 KiB` arena. The outer `ir` loop computes `tile_rows = min(mr, rows - ir)` (`1..mr`) and `col_mode` (`0/1/2`), then dispatches via a single table lookup `uk->packed[tile_rows][col_mode](...)` with no row-count branches inside the microkernel.
</details>

### 4. Multicore Topology Adaptation and Cross-CCD Boundary Row Splitting (`v15_jit_ccd`)

`v15` (`omp_jit_ccd`) combines `v14`'s pure C11 JIT with `v13`'s dual-CCD domain framework and fixes two remaining static multicore defects:

1. **Single-thread direct guard for tiny matrices**: At `16T`, `N=64` performs only `262.1k` multiply-adds (`524.3k` FLOPs), which takes about `7 µs` on a single core running `SUP`. Waking 16 cores across two CCDs spends more than `10 µs` on thread synchronization and cache-line migration alone, explaining why static `v13@16T` dropped to `51.00 GFLOPS`. `v15` checks at entry whether all three dimensions are at most `sup_max_n` (`128` for 1T; multicore adds $M N K \le 64^3$ so `N=128` still uses 16 cores) without `4 KiB` set conflicts, and executes single-thread `SUP` directly on the caller thread to avoid negative scaling.
2. **Exact row splitting of the boundary micropanel (fixing the `N=1025` odd-panel drop)**: Whole-panel assignment on `N=1025` ($P = 33$ panels across `8+8` threads) gave `CCD 0` 16 panels and `CCD 1` 17 panels. Splitting the center panel `16` (columns `512..543`) along the row dimension so `CCD 0` computes the upper half and `CCD 1` computes the lower half restores balance.

In `jit_partition_ccd_panels` (`src/jit_mt_common.h`), this fractional panel split is computed via **1D continuous interval intersection**: treat global micropanel $p$ as interval $[p T, (p+1) T)$ of length $T$, and CCD domain $g$ as interval $[P \cdot C_g, P \cdot C_{g+1})$. Interior panels entirely inside a domain receive all rows $[0, M)$; any shared boundary panel maps its intersection fraction monotonically onto `MR`-aligned row bounds `[r_lo, r_hi)`:

```c
/* src/jit_mt_common.h: split total panels P across domain thread intervals [P*C_g, P*C_{g+1}) on MR-aligned row bounds */
static inline int jit_row_cut(size_t u, size_t total_t, int M, int align_r) {
    if (u == 0u) return 0;
    if (u >= total_t) return M;
    int raw = (int)(((size_t)M * u) / total_t);
    int q = ((raw + align_r / 2) / align_r) * align_r;
    return q < 0 ? 0 : (q > M ? M : q);
}

/* For boundary micropanel p (g0 = P * C_g, g1 = P * C_{g+1}, align_r = MR): map domain row range [r_lo, r_hi) */
size_t p0 = (size_t)p * (size_t)nthreads, p1 = p0 + (size_t)nthreads;
size_t lo = (g0 > p0) ? (g0 - p0) : 0u;
size_t hi = (g1 < p1) ? (g1 - p0) : (size_t)nthreads;
int r_lo = jit_row_cut(lo, (size_t)nthreads, M, align_r);
int r_hi = jit_row_cut(hi, (size_t)nthreads, M, align_r);
```

Plugging `M=N=1025, MR=8, NR=32` ($P=33, T=16, C_1=8$) into this formula puts the cut at $33 \times 8 = 264 = 16 \times 16 + 8$, right in the middle of panel `16` ($hi/T = 8/16 = 0.5$ on `CCD 0`, $lo/T = 8/16 = 0.5$ on `CCD 1`), aligning on `MR=8` to `r_cut = 512`. `CCD 0` executes full panels `0..15` plus rows `[0, 512)` of panel `16` ($16 + 512/1025 \approx \mathbf{16.50}$ panel-equivalents), while `CCD 1` executes rows `[512, 1025)` of panel `16` plus full panels `17..32` ($16 + 513/1025 \approx \mathbf{16.50}$ panel-equivalents; actual compute time still differs slightly because trailing panel `p=32` runs a single-column masked kernel). Both CCDs pack panel `16` independently into their local `TEAM_B` (`1/33 ≈ 3%` extra single-panel pack), keeping compute-phase buffers isolated with zero cross-CCD barriers and disjoint output rows in $C$.

![Dual-CCD boundary splitting for odd panel count P=33 and hard-barrier tail imbalance: left, v13 whole-panel split creates a 16:17 imbalance at N=1025; center, v15 splits boundary panel 16 at r_cut=512 to restore ~16.50:16.50 panel-equivalents (+6.29% over v13 on Suite B scaling); right, CCD 0 at full-width neighbor N=1056 (I=66 row blocks) shows per-step hard-barrier tail waits under 1D static scheduling (-6.34% for v15 vs v13 on Suite A, recovered by +12.64% in v16 after removing per-step double barriers on Suite B)](res/cpu-gemm-modern/gemm-ccd-panel16-row-split-en.svg)

### 5. Single-Core JIT, Auxiliary Ablations (`S2 / S3`), and Multicore Verification

At locked `2.401 GHz`, two single-variable ablations (`S2`, `S3`) establish the default memory and packing setup before running 12-pair verification suites and staged multicore grid checks on `v14` and `v15`:

<details>
<summary>Details: Data provenance of the two locked-clock archives (Suite A and Suite B), pairing design, and effective-frequency ratio checks</summary>

Empirical data for `v14` through `v18` comes from two formal locked-clock archives on the same `2.401 GHz` machine: **Suite A** (the 6-hour full run `modern_suite/20261212-074532`, duration `5h 20m`, `64` `ci.csv` files and `21` heatmaps, using pre-patch multicore default `KC=256`) and **Suite B** (the incremental patch-verification suite `modern_patch_verify/20261212-205304`, duration `24m 21s`, `22` `ci.csv` files, recorded after applying four targeted optimizations guided by the heatmaps: multicore `KC=512`, adaptive `kc_sup=32/256`, `M=32 Split-K`, and L2-segmented prepacking). Experiment assignments are kept strictly separate:

- **Suite A**: `S1 / S2 / S3` ablations, all 21 modern search and mechanism-sweep heatmaps, `v14` 1T scaling / `SUP` / `perf` PMU / 7-size AVX-512 held-out set, `v15` pre-patch `KC=256` vs. `v13` at `N=1056`, `v16` on asymmetric `10T (8+2)` and `16T CPU 7` interference plus all `K=1` tail-latency samples, and `v18` at `N=5120 / 6144` and `4096..6144` vs. online `openblas_zen`.
- **Suite B**: `v14` wide-`N` skinny / AVX2 epilogue fusion / 5-size pure-AVX2 held-out supplement `{511, 513, 1023, 1025, 1536}`, main `16T` scaling curves for `v15`-`v18` (`KC=512`), `v16` homogeneous `16T` and `8T (4+4)` pairs, all `v17` skinny / square non-regression / `16T` fusion tests, all `v18` prepacking tests, and single-variable `openblas` / `vmovntps` pairs at `N=3840 / 4096`.
- **Pairing design**: Comparisons between our own versions, default multithreaded `openblas` (`Cooperlake` AVX-512), and single-threaded `openblas_avx2` (`Zen` AVX2 loaded in an isolated `dlmopen` namespace) use **12 independent processes running alternating `ABBA/BAAB` measurements inside each process**. Comparisons against multithreaded `openblas_zen` (`OPENBLAS_CORETYPE=Zen` OpenMP) require process-level environment and symbol isolation, so they use **12 alternating forward/reverse independent process pairs** (preserving `n = 12` independent paired blocks). `K=1` single-call latency samples come from standalone single-invocation streams (`120` calls vs. `v15`, `60` calls vs. `openblas_zen`).
- **Effective frequency ratio diagnostic**: Both suites ran at the locked `2.401 GHz` hardware P-state (`0` discarded blocks). On short calls lasting hundreds of microseconds to a millisecond (skinny matrices or short prepacked calls), some paired blocks showed `perf task-clock` effective frequency ratios exceeding the `0.25%` advisory flag (up to ~`1.7%` median deviation). We report the exact wall-clock throughput and note this timing diagnostic as an attribution boundary for differences on the order of one percent on short calls.
</details>

- **Transparent hugepages (`S2`) and vectorized packing / panel padding (`S3`)**: (1) Enabling `MADV_HUGEPAGE` on the workspace (verified as `2 MiB` transparent hugepages via `/proc/self/smaps`) cuts L1 DTLB misses on `v8` at `N=1024..2048` by `35%-47%` (`35.04%-46.54%`, dropping from `3.219` to `1.743` per thousand cycles at `N=2048`) and L2 DTLB page walks by `10%-70%`, yet paired throughput moves by only `+0.10%` to `+0.12%` (`73.33 -> 73.41 GFLOPS`). Even though a full `A_c` at `MC=128, KC=768` (`384 KiB`) spans `96` `4 KiB` pages (exceeding the 72-entry L1 DTLB), sequential unit-stride micropanel scans hide page-walk latency behind hardware prefetching and out-of-order execution, so the runtime does not depend on host hugepage configuration. (2) Replacing scalar `pack_a` with in-register `128-bit SSE` `4x4` transposes (plus 4-panel streaming `pack_b`) puts all 7 tested 95% CIs above zero under AVX-512, gaining **`+0.58%` to `+1.99%`** (under the `±1.0%` equivalence rule: `511/512/513` clear wins, `1023/1024` positive straddling, `1025/2048` equivalent), and **`+0.49%` to `+1.69%`** under AVX2. Adding `+64 B` stagger padding between micropanels (`pad64/simd`) is neutral under AVX-512 (`-0.09%` to `+0.03%`), while under AVX2 `8x8, KC=1024` it breaks `32 KiB` micropanel alignment to `4 KiB` page boundaries and regresses 6 of 7 sizes by **`-1.49%` to `-2.03%`** (`N=513` is equivalent at `-0.02%`). Versions `v14`-`v18` therefore enable `SSE` vectorized packing and keep stagger padding off.
- **PMU evidence for single-core `v14` unpacked `SUP` and cross-ISA verification**: Under AVX-512 and forced pure AVX2 (`SGEMM_JIT_ISA=avx2`), the analytical solver locks `6x32 / 126x2048x768` (`71.88 GFLOPS` geometric mean on `J1` `{256, 512, 1024, 2048}`, `-0.49%` from the `72.24` grid maximum) and `6x16 / 126x2048x768` (`70.99 vs 71.55 GFLOPS`, `-0.78%`). On the small-matrix five-point set `{32, 48, 64, 96, 128}`, `v14` (AVX-512) `SUP` delivers `64.42..74.98 GFLOPS`, beating static packed `v8` on all 5 sizes (**`+15.29%` to `+59.48%`**) and single-threaded default `openblas` on 4 of 5 (`+1.34%..+16.13%` on `32/64/96/128`, trailing at `N=48` with `64.42 vs 71.57 GFLOPS`, `-9.99%`). Under pure AVX2, `v14` reaches `68.35..74.73 GFLOPS`, beating `openblas_avx2` on all 5 sizes (**`+23.29%` to `+86.39%`**). Computed from locked `2.401 GHz` median times, effective throughput at `N=64 / 128` rises from `v8`'s `23.56 / 27.22` to **`30.91 / 31.30 FLOP/cycle` (`96.6% / 97.8%` of theoretical peak)**, while `perf` PMU **Store Queue Full stalls (`sq_full`) drop from `7.86% / 5.34%` to `0.09% / 0.01%`**. On medium-to-large held-out sizes and wide-`N` skinny shapes, `v14` matches static `v8 / v7` (winning `+2.76%` and `+1.84%` at non-divisible `N=513` via exact-row microkernels) and beats `openblas` and `openblas_avx2` across both ISAs.
- **Multicore staged sweep reaching `KC=512`, `N=1025` recovery, and `N=1056` static barrier imbalance**: In the staged multicore search, all 3 `Shape x KC` heatmaps (AVX-512 `{4, 6, 8, 10, 12}x32` and AVX2 `{4x8..8x8}`) peak at **`KC=512`** across `KC in [128, 512]`, and all 7 `MC x NC` topology sweeps at fixed `KC=512` (`8+0 / 4+4 / 8+2 / 16T`, both ISAs) peak at the upper bound **`NC=1536`**. Updating `jit_solver` with this anchor (Suite B), `v15@16T` achieves an auto-selected geometric mean of **`1048.96 GFLOPS`** (`-0.15%` median pair ratio vs. the fixed-grid optimum `1051.07`) and reaches **`1152.98 GFLOPS` at `N=2048` (`93.8%` of peak)**. The `1T-SUP` guard (cutover verified at `mt_sup_max_n=64` in heatmap `HM17`) lifts `16T` at `N=32 / 64` from `v13`'s `7.65 / 50.83` to **`71.86 / 74.24 GFLOPS` (`9.39x / 1.46x`)**, while boundary row splitting raises `N=1025` from `919.61` to **`977.45 GFLOPS` (`+6.29%`)**. Meanwhile, the full-width 33-panel neighbor **`N=1056`** ($33 \times 32 = 1056$) exposes the remaining hard-barrier weakness of static scheduling: in Suite A (`KC=256`) at matched parameters, `N=1056` with `MC=16` has `66` row blocks (`num_ic >= 2 * 8`), causing `v15` to use 1D static row scheduling (`row_only_sched`). Because `66` blocks do not divide evenly by `8` threads per CCD, and row blocks above vs. below `r_cut=528` carry different panel widths (`16` vs. `17`), threads finishing early wait at two intra-domain barriers every step, pulling `v15` down from `v13`'s `1055.44` to **`988.11 GFLOPS` (`-6.34%`, 95% CI `[-6.48%, -6.21%]`)**. Under Suite B (`KC=512`), `v15` sits at `991.52 GFLOPS` on `N=1056`, motivating the barrier-free `v16` work-stealing runtime (`1116.57 GFLOPS`, `+12.64%`).

| Experiment & Hypothesis | Versions & Conditions (`2.401 GHz` locked, 12 pairs) | Validation Sizes | Measured Median GFLOPS & Paired Gain `[95% CI]` |
| --- | --- | --- | --- |
| `exp14` 1T `SUP` unpacked fast path (Suite A) | `v14 (jit_1t)` vs `v8` / `openblas`; pure AVX2 `v14` vs `openblas_avx2` (1T) | `N in {32, 48, 64, 96, 128}` | `v14(512)` hits **`64.42..74.98 GF`**, **`+15.29%..+59.48%`** vs `v8` (5/5 wins), 4 wins 1 loss vs `openblas` (`-9.99%` at `N=48`, `+1.34%..+16.13%` elsewhere); pure AVX2 hits **`68.35..74.73 GF`**, **`+23.29%..+86.39%`** vs `openblas_avx2` (5/5 wins) |
| `exp14` 1T held-out & locked-clock AVX2 fallback (Suites A+B) | `v14(512)` vs `v8` / `openblas` (A); pure AVX2 `v14` vs `v7` / `openblas_avx2` (B 5-pt supplement + A `384/768`) | `{384, 511, 513, 768, 1023, 1025, 1536}` | `v14(512)` vs `v8`: 5 equiv, 2 wins (`513/1025`: `+2.76%/+1.10%`); vs `openblas`: **7/7 wins (`+3.14%..+9.11%`)**. Pure AVX2 on B 5-pt vs `v7`: 4 equiv, 1 win (`513`: `+1.84%`); vs `openblas_avx2`: **5/5 wins (`+1.38%..+6.45%`, plus A `384/768` `+7.87%/+2.91%`)** |
| `exp14` 1T wide-`N` 2-level L2 sub-blocking (Suite B) | `v14(512)` vs `openblas`; pure AVX2 `v14` vs `openblas_avx2` (1T) | `{4x2048x256, 6x4096x512, 8x2048x256, 16x4096x512}` | `v14(512)` hits `39.01..62.99 GF`, **`+33.51%..+163.68%` (`1.34x-2.64x`)** vs `openblas`; pure AVX2 `v14` **4/4 wins (`+11.14%..+99.26%`)** vs `openblas_avx2` |
| `exp15` MT `KC=512` calibration & odd-panel check (Suites B+A) | `v15 (omp_jit_ccd)` vs `v13`, `openblas_zen` (`16T 8+8`) | `N=32..4096` curve & `N=1025 / 1056` | Suite B `J3_lock_mt` `1048.96 GF` (`-0.15%` median pair ratio); `16T` curve jumps **`9.39x/1.46x`** at `N=32/64`, `N=1025` rises to `977.45 GF` (`+6.29%`), `N=2048` hits **`1152.98 GF`**; Suite A `KC=256` at `N=1056` gives `988.11 vs 1055.44 GF (-6.34%)` |

![Modern scaling trends for v13-v18 on 16 cores at 2.401 GHz (left, prepacked v18 peaking at 1178.81 GFLOPS or 95.9% of theoretical peak) and transitions at small-matrix 1T-SUP guard, N=1025 odd panel, and N=1056 wave boundary (right)](res/cpu-gemm-modern/trend-modern-v14-v18-en.svg)

## Barrier-Free Asynchronous Concurrency and Asymmetric Core Adaptation (`v16_worksteal`)

Although `v15` shrinks barriers inside each CCD (groups of 8 cores), every `(jc, pc)` depth step still blocks the 8 cores in a domain twice: first waiting for the slowest thread to finish packing `B_c` (RAW guard), then waiting for the slowest thread to finish computing its tiles (WAR guard).

On an idle frequency-locked benchmark machine, 8 homogeneous cores run in lockstep and barrier wait time stays small. In real deployments, two conditions degrade static slicing with hard barriers:

1. **Asymmetric core topologies or unequal CCD pinning**: Hybrid client CPUs (P-cores + E-cores), container CPU quotas giving a process **`8+2` asymmetric physical cores across CCDs** (8 cores on `CCD 0`, 2 cores on `CCD 1`), or local thermal throttling dropping one core's clock by `15%`.
2. **OS background jitter**: Even on a homogeneous 16-core server, if a logging daemon, NIC softirq, or neighboring container preempts just 1 of the 16 cores for `1 ms`, the intra-domain hot-loop barrier forces the other 7 idle cores on that CCD to spin-wait every step, while the other CCD stalls at the call-end join. Total call latency follows the single slowest core.

Simply deleting the barriers and swapping in `#pragma omp for nowait` produces `NaN`s and corrupted outputs immediately because removing barriers from the five-loop nest exposes **three concurrent data races**. In `src/v16_worksteal.c`, we keep only the parallel-region entry barrier for topology/slice setup (plus joins between column windows when multiple `NC` windows exist) and replace both hard barriers inside every `pc` step with **three fine-grained atomic invariants**:

![Barrier-free domain-bucketed asynchronous work-stealing runtime v16: top left, per-CCD even/odd dual-slot ring buffers eliminate inter-step WAR overwrite races; top right, 64B cache-line-isolated three-state Epoch state machines per micropanel eliminate the RAW barrier; bottom, full-ic row-block queue, task_done cross-step ordering gate, and cross-CCD tail work stealing](res/cpu-gemm-modern/gemm-lockfree-worksteal-en.svg)

### 1. Three Concurrency Invariants Replacing Per-Step RAW and WAR Barriers

#### Invariant 1: Per-CCD Even/Odd Dual-Slot Ring Buffer `B_c[2]` Eliminates the WAR Tail Barrier

With a single `TEAM_B`, a fast thread `T0` finishing step `s = 0` (`pc = 0`) cannot enter step `s = 1` (`pc = KC`) to pack new `B` data while slow thread `T7` is still reading step `0`'s `B_c` (a Write-After-Read race).

The fix equips each CCD with **two alternating ring slots**, `b_buf[0]` (`TEAM_B`) and `b_buf[1]` (`TEAM_B_ALT`), indexed by step parity `slot = s & 1`. In step `s = 0`, the domain reads only `Slot 0`; any thread finishing step `0` moves straight into step `1` to pack and compute from the idle `Slot 1` without touching `Slot 0`. Only when a fast thread prepares to enter step `s = 2` (reusing `Slot 0`) does it wait until the atomic `step_remaining[0]` counter for step `0` reaches zero. At default `NC=1536, KC=512`, one `B_c` slot takes at most `3 MiB`, so the second slot adds at most **`3 MiB`** per CCD (`6 MiB` total for both slots, `18.75%` of the `32 MiB` local L3; under `KC=256`, one slot was `1.5 MiB`) in exchange for asynchronous pipelining across `pc` steps.

#### Invariant 2: `64 B`-Isolated Three-State Micropanel Epoch Eliminates the RAW Barrier

Without a post-`pack_b` barrier, consumer threads must verify individually whether micropanel `jp` of `B_c` is ready. Per-panel mutexes across 16 cores incur heavy contention and syscall overhead, while calling `memset` to clear a status array before each step requires a barrier of its own.

`v16` uses a **monotonically increasing three-state Epoch state machine** per micropanel `jp` with no resets between steps. For step `s` ($s = 0, 1, 2, \dots$) using `slot = s & 1`, the integer state encodes three phases relative to `2s`:

- **`st <= 2s` (`UNPACKED`, not yet packed for step `s`)**: Any leftover state from step `s - 2` (at most `2(s - 2) + 2 = 2s - 2`) is naturally `<= 2s`. The first thread reaching panel `jp` claims it by swapping `st` to `2s + 1` via `atomic_compare_exchange_strong` (CAS).
- **`st == 2s + 1` (`PACKING`, one core is packing this panel)**: The winning thread packs the panel via `jit_ws_pack_one_b_panel` and publishes `2s + 2` with `memory_order_release`. **Other threads seeing `PACKING` do not spin in place**: on the first non-blocking pass, they skip ahead to compute panels that are already `READY` or claim later `UNPACKED` panels (two-pass lookahead), turning potential spin time into compute.
- **`st == 2s + 2` (`READY`, packed and visible)**: Consumer threads reading `2s + 2` with `memory_order_acquire` are guaranteed by hardware memory ordering to see all writes to `B` micropanel `jp`, and run the JIT microkernel immediately.

To prevent atomic states of adjacent micropanels from sharing a `64 B` cache line and causing false sharing, each status word is padded with `_Alignas(64)` and checked at compile time via `_Static_assert(sizeof(struct jit_ws_aligned_atomic) == 64)`.

<details>
<summary>Note: Hardware mechanics of C11 acquire/release ordering and 64 B isolation against false sharing</summary>

- **Why plain `volatile int` fails where `memory_order_release` / `memory_order_acquire` succeeds**: `volatile` only stops the compiler from caching reads/writes in registers; it neither forbids reordering ordinary array writes (such as `jit_ws_pack_one_b_panel` writing `b_slot`) around the flag store, nor orders core store buffers. C11 `atomic_store_explicit(..., ready_val, memory_order_release)` establishes a one-way publication contract: all writes to `b_slot` prior to the release store become visible to any thread whose `atomic_load_explicit(..., memory_order_acquire)` reads `ready_val`. Under x86-64's strong TSO (Total Store Order) memory model, `release / acquire` compiles to plain `mov` instructions with no `mfence` penalty, giving portable C11 correctness at zero x86 barrier instruction cost.
- **How false sharing hurts**: An `atomic_int` takes only `4 B`. Placing 48 panel epochs `panel_epoch[0..47]` in a packed array puts 16 distinct panels on a single `64 B` cache line. When cores update different panels on the same line via CAS, acquiring exclusive ownership invalidates peers' copies of the entire `64 B` line, generating coherency traffic. `_Alignas(64)` gives each panel its own cache line and removes false sharing across panel states.

![False sharing across two cores (source: Denis Bakhvalov, Performance Analysis and Tuning on Modern CPUs, 2nd Ed., 2024, Fig. 13.11): Core 0 and Core 1 access disjoint blue and red variables, but because both reside in the same 64 B cache line, a write by one core invalidates the other core's cached copy](res/cpu-gemm-modern/bakhvalov-fig13-11-false-sharing.png)

</details>

#### Invariant 3: Domain-Bucketed Full-`ic` Queue + `task_done[u]` Ordering Gate + Cross-CCD Stealing

One subtle data race remains: **cross-`pc`-step write conflicts on output matrix $C$**. In both step `s = 0` and step `s = 1`, output task `u` (identifying a tile $C_{ic, jc\_sub}$) is claimed dynamically via `atomic_fetch_add(&dr->cursor[s].val, 1)`. If thread `T2` claimed `u = 5` in step `0` and has not yet written its update back to $C$, while fast thread `T0` enters step `1`, claims `u = 5`, and reads $C$ to accumulate, `T0` will overwrite and lose `T2`'s step `0` contribution.

To prevent this, each task `u` carries a lightweight progress stamp `task_done[u]`, and the dynamic queue prioritizes **complete `ic` row blocks**:

```c
/* src/jit_mt_common.h (shared work-stealing engine for v16/v17/v18): pack A once, then gate C access across pc steps */
int raw_u = atomic_fetch_add_explicit(&dr->cursor[s].val, 1, memory_order_relaxed);
if (raw_u >= ntasks) break;
int u = reverse_tasks ? (ntasks - 1 - raw_u) : raw_u; /* canonical spatial ID aligned across serpentine sweeps */

/* 1. Pack this ic row block into thread-private PRIVATE_A (jr_chunks=1 when I >= 2*T_g: 1 pack_a per block) */
jit_pack_a_exact(lda, rows, depth, mr, A + (size_t)ic * (size_t)lda + pc, a_buf);
bool c_gate_passed = (s == 0); /* step s=0 has no predecessor; subsequent steps check once before touching C */

/* 2. Pass 1 non-blocking scan: CAS UNPACKED -> pack_b, skip PACKING, gate C and compute on READY */
if (st == ready_val) {
    if (!c_gate_passed) {
        while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
            jit_cpu_pause(); /* never touch C before step s-1 finishes writing back */
        }
        c_gate_passed = true;
    }
    jit_mt_compute_panel(uk, ldc, ir_lo, ir_hi, tile_cols, ...);
}
...
/* 3. After storing all panels of task u to C, release task_done[u] = s + 1 for the next step */
atomic_store_explicit(&dr->task_done[u], s + 1, memory_order_release);
```

Three engineering details make this scheduler effective:

- **Eliminating `v12`'s cross-boundary `pack_a` duplication**: Whenever $I \ge 2 T_g$ (almost all medium and large sizes), the engine sets `jr_chunks = 1`, so each task `u` covers an **entire `ic` row block sweeping across all column panels in its domain**. The claiming thread runs **`pack_a` exactly once**, with zero cross-thread duplication. Only on short matrices ($I < 2 T_g$) does `jr_chunks` subdivide columns to preserve parallelism.
- **Deterministic local slicing from a single startup join**: One OpenMP barrier at parallel-region entry collects `sched_getcpu()` L3 domain IDs, after which every thread computes `slices[g]` locally and enters the barrier-free multi-step pipeline after a column-window ready join (joining again only at window boundaries or call exit).
- **Zero-knob cross-CCD tail work stealing**: Every thread drains its home domain queue `ws->dom[my_dom]` first to maximize hits in the local `32 MiB` L3. Once its own queue for step `s` is empty, it immediately steals remaining row blocks from the partner CCD's `ws->dom[other_dom]` `cursor[s]`, packing on demand or reading `READY` `B_c` panels from the partner domain. Under `8+2` asymmetric pinning, hybrid P/E clock skew, or single-core background preemption, faster cores absorb the tail automatically.

<details>
<summary>Note: Why the synchronization arena uses pthread_key_t anonymous mmap instead of malloc</summary>

In `src/jit_mt_common.h`, even the `~968 KiB` (`988,224 B` struct, `991,232 B` anonymous mapping) atomic synchronization arena `jit_ws_sync_arena` avoids `malloc / calloc`, using `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` registered with a `pthread_key_t` destructor. Two reasons apply: (1) anonymous `mmap` returns a `4096 B` page-aligned base address, guaranteeing all `_Alignas(64)` fields align to physical cache lines; (2) the benchmark harness allocates matrices smaller than `128 KiB` from the glibc heap, so calling `malloc` inside one version while a baseline does not would shift heap virtual addresses and cache-set phases for subsequent small-matrix calls (the Mytkowicz memory-layout confounder noted in Part 1). Isolating runtime metadata on anonymous `mmap` pages avoids perturbing heap layout.
</details>

### 2. Homogeneous Gains, `8+2` Asymmetric Cores, and `CPU 7` Interference Verification

To test `v16` thoroughly against dual-barrier `v15` and `openblas_zen`, `experiments/exp16_worksteal.sh` runs three controlled experiments at `2.401 GHz`:

1. **Homogeneous barrier removal (`8+0 / 4+4 / 16T`)**: Measures net gain on uncontended homogeneous cores at medium sizes (high barrier fraction) and confirms zero regression from atomic cursor overhead at large sizes.
2. **Asymmetric `8+2` cross-CCD pinning (`taskset -c 0-7,8-9`, 10 physical cores)**: `CCD 0` holds all 8 cores while `CCD 1` holds only 2 cores (`4 : 1` compute imbalance), comparing proportional static slicing (`v15`), cross-domain stealing (`v16`), and multithreaded `OpenBLAS`.
3. **Background interference on one of 16 cores (OS Jitter Tail Latency)**: An arithmetic spin process is pinned to `CPU 7` inside the active team (contending for ~50% CPU time on `CPU 7` while the other 15 cores remain dedicated), comparing median paired throughput alongside standalone `K=1` single-call `p95` and **`p99` tail latencies** for `v15`, `openblas_zen`, and `v16`.

![16-core scheduling timeline under continuous single-core spin interference on CPU 7 (N=2560, Suite A per-batch single-call latency sampling, segment durations schematic): top track, v15 stalls all 7 peers on CCD 0 at two intra-domain barriers every step and delays CCD 1 at the call join (p99 = 61.08 ms); bottom track, v16 overlaps steps via even/odd dual slots and absorbs delayed blocks via cross-CCD work stealing, cutting p99 to 33.93 ms (down 44.5%, 1.80x reduction)](res/cpu-gemm-modern/gemm-jitter-timeline-v15-vs-v16-en.svg)

Measured results verify `v16` across all three settings:

- **Homogeneous `16T (8+8)` fixes static tail imbalance and beats `openblas_zen` (Suite B, `KC=512`)**: Across the 8 held-out sizes at `16T`, `v16` beats dual-barrier `v15` significantly on short `N=384` (**`+2.01%`**, `1014.9 GFLOPS`), `N=768` (`+1.55%`), odd-panel `N=1025` (**`+5.17%`**, `1027.3 GFLOPS`), and the full-width half-panel boundary `N=1056` (**`+12.64%`**, jumping from `v15`'s `991.52` to `1116.57 GFLOPS`), while matching within `+0.35%..+0.81%` on `1023, 1536, 2560, 3840` and reaching **`1159.52 GFLOPS` at `N=2048` (`94.3%` of peak)**. Against hand-written `openblas_zen`, `v16` leads significantly on all 7 sizes `N=384..2560` (`+2.67%` to **`+63.87%`**) and is equivalent at `N=3840` (`-0.21%`). Even when restricted via `SGEMM_JIT_ISA=avx2` to 256-bit `VEX` instructions for a strict same-ISA match, `v16(AVX2)` hits **`1130.91 GFLOPS`** at `N=2048`, beats `openblas_zen` significantly across `N=384..1056` (`+1.66%` to `+53.80%`), leans positive at `N=1536` (`+0.89%`, 95% CI `[+0.74%, +1.03%]`, straddling `+1%`), and matches at `N=2560` (`+0.34%`) and `N=3840` (`-0.04%`). (Under `8T 4+4` cross-CCD pinning, `v16` likewise gains `+3.86% / +5.59%` at `N=1025 / 1056`, trailing by `-2.36%` only on the ~`207-212 µs` `N=384` call due to dual-domain atomic initialization.)
- **Asymmetric `8+2` cross-CCD tail stealing (`10T`, Suite A, `KC=256`)**: Under an `8 : 2` core split (`10` cores, theoretical peak `768.32 GFLOPS`), heatmap `HM13` achieves its highest value at the finest row block **`MC = 1*MR = 8`** (`669.22 GFLOPS`), allowing the 8 fast cores on `CCD 0` to steal remaining work from `CCD 1` at minimum granularity. In paired `2.401 GHz` runs, `v16` outperforms proportionally sliced `v15` by **`+4.99%` to `+14.29%`** across `N=384..1536` (`-0.14%` equivalent at `N=2560`), beats `openblas_zen` by **`+13.00%` to `+107.87%` (`2.08x`)** across `N=384..1536` (`+1.00%` at `N=2560`, `[+0.52%, +1.49%]`), and reaches **`717.83 GFLOPS` at `N=1536` (`93.4%` of the 10-core peak)**.
- **Throughput and tail latency under `CPU 7` spin interference (Suite A, `KC=256`)**: With a competing spin loop pinned to `CPU 7`, barrier-coupled `v15` and `openblas_zen` lose throughput rapidly as matrix size grows. Across the 5 tested sizes `{384, 768, 1025, 1536, 2560}`, apart from `N=384` (`-1.04%` vs `v15`, `[-1.47%, -0.60%]` straddling `-1%`, while still `+23.57%` faster than `openblas_zen`), `v16` beats `v15` over `N=768..2560` by **`+6.32% -> +19.72% -> +31.51% -> +89.21%`**, sustaining **`1082.99 GFLOPS`** at `N=2560` (`+90.23%` over `openblas_zen`). Two standalone `K=1` call-stream tests confirm the tail-latency drop at `N=2560`: against `v15` (`120` calls), `p50 / p99` drops from `58.64 / 61.08 ms` to **`30.86 / 33.93 ms` (`1.80x` `p99` reduction, down `44.5%`)**; against `openblas_zen` (`60` calls), `p50 / p99` drops from `57.91 / 61.30 ms` to **`30.45 / 33.02 ms` (`1.86x` `p99` reduction, down `46.1%`)**.

| Controlled Scenario (`2.401 GHz` locked, 12 pairs) | Comparison & Suite | Test Sizes | Measured Paired Gain `[95% CI]` & `K=1` `p50 / p99` Latency |
| --- | --- | --- | --- |
| Homogeneous `16T (8+8)` barrier removal & library match | `v16` vs `v15` / `openblas_zen` (incl. pure AVX2 same-ISA, Suite B `KC=512`) | `{384, 768, 1023, 1025, 1056, 1536, 2560, 3840}` | Beats `v15` at `384/768/1025/1056` (**`+2.01% / +1.55% / +5.17% / +12.64%`**), equiv on other 4; beats `openblas_zen` on **7/7 pts `384..2560` (`+2.67%..+63.87%`)**, equiv at `3840` (`-0.21%`); pure AVX2 wins 5 pts `384..1056`, `+0.89%` straddle at `1536`, equiv `2560/3840` |
| Asymmetric `8+2` cross-CCD cores (`10T`) | `v16` vs `v15` / `openblas_zen` (Suite A `KC=256`) | `{384, 768, 1025, 1536, 2560}` | **`+4.99%..+14.29%`** vs `v15` on `384..1536` (`-0.14%` equiv at `2560`); **`+13.00%..+107.87%`** vs `openblas_zen` on `384..1536`, `+1.00%` straddle at `2560` (`717.8 GF` at `N=1536`, `93.4%` of 10-core peak) |
| `16T` single-core interference (`CPU 7` continuous spin) | `v16` vs `v15` / `openblas_zen` (Suite A `KC=256`) | `{384, 768, 1025, 1536, 2560}` | `-1.04%` straddle vs `v15` at `384`, **`+6.32% -> +19.72% -> +31.51% -> +89.21%`** over `768..2560`; `N=2560` `K=1` latency: `58.64 / 61.08 -> 30.86 / 33.93 ms` vs `v15` (120 calls, **`1.80x` `p99` cut**); `57.91 / 61.30 -> 30.45 / 33.02 ms` vs `Zen` (60 calls, **`1.86x` `p99` cut**) |

## Beyond Square Matrices: Skinny Inference Shapes, Epilogue Fusion, and Above-L3 Streaming Stores (`v17` to `v18`)

With `v16`, the pure C11 adaptive runtime covers square and asymmetric multicore execution. Deep learning inference and scientific workloads also run skinny matrix shapes, fuse elementwise epilogues, reuse static weights across calls, and exceed total L3 capacity. Keeping backward compatibility with `sgemm_fn(N, A, B, C)`, versions `v17` and `v18` expose the general rectangular and fused API `sgemm_ex` plus a persistent weight-prepacking handle:

```c
/* include/sgemm.h: backward-compatible rectangular + register-level epilogue fusion + persistent prepack C11 API */
struct sgemm_epilogue {
    float alpha;
    float beta;
    const float *bias;               /* optional bias vector: per-col [N] or per-row [M] */
    enum sgemm_bias_mode bias_mode;  /* NONE / PER_COL / PER_ROW */
    enum sgemm_act act;              /* NONE / RELU */
};

typedef void (*sgemm_ex_fn)(int M, int N, int K,
                            const float *A, int lda, const float *B, int ldb,
                            float *C, int ldc, const struct sgemm_epilogue *epilogue);

struct sgemm_packed_b *sgemm_prepack_b(int K, int N, const float *B, int ldb, int max_threads);
void sgemm_compute_prepacked(int M, int N, int K, const float *A, int lda,
                             const struct sgemm_packed_b *B_packed,
                             float *C, int ldc, const struct sgemm_epilogue *epilogue);
```

![Modern architecture for non-square and above-L3 workloads (v17 and v18): left, Split-K + BRGEMM local-slice parallel reduction for skinny matrices, single-pass in-register bias+ReLU fusion, and DTLB-bounded barrier-free Column-SUP direct compute for wide-N skinny M; right, sgemm_prepack_b persistent weights, serpentine traversal above 64 MiB Victim L3, and four-gate full-K single-pass vmovntps bypassing DRAM RFO](res/cpu-gemm-modern/gemm-splitk-prepack-nt-en.svg)

Below we break down the physical criteria and implementation of each of these four techniques.

### 1. Two Skinny Extremes: `BRGEMM + Split-K` vs. DTLB-Bounded `Column-SUP` (`v17`)

During LLM autoregressive decoding (batch size `1..32`), the activation matrix $A$ has very few rows ($M \in \{1, 4, 8, 16\}$) while hidden dimension $K$ and projection width $N$ span `256..8192`. Standard 2D `(M, N)` tiling fails in two distinct ways depending on $N$:

#### Case A: Too Few 2D Output Microtiles to Feed All Cores (`Split-K + BRGEMM`)

Consider a narrow projection `M=4, N=512, K=4096` on `16T` with an `8x32` microkernel: output $C$ contains only $\lceil 4 / 8 \rceil = 1$ microtile row and $\lceil 512 / 32 \rceil = 16$ microtile columns, totaling $N_{\text{tiles}, MN} = 1 \times 16 = 16$ output tiles. Even spread across all 16 cores, each core gets at most 1 tile, leaving most cores idle on any imbalance. At `M=4, N=256, K=4096` (only 8 output tiles), **at least 8 physical cores stay idle for the entire call** while each active core walks `K=4096` serially.

The fix parallelizes across the reduction dimension $K$ (**`Split-K` 3D parallel reduction**) paired with a **`BRGEMM` (Batch-Reduce GEMM) microkernel** [7]. In `src/v17_brgemm_splitk.c`'s multithreaded ($T > 1$) auto-router, the runtime first checks the `1T-SUP` guard and the unpacked `Column-SUP` path from Case B (which skips both `pack_b` and partial buffers for wide-$N$ skinny-$M$ calls with `alpha == 1, beta == 0`). **When `Column-SUP` does not match**, it checks the `Split-K` condition, covering both 2D tile starvation and row-starved deep-$K$ medium-skinny shapes (such as `32x1024x4096`, where $\lceil 32 / 8 \rceil = 4 < 16$ would cause conventional row splits to re-pack the same $B$ columns redundantly):

$$
\left(N_{\text{tiles}, MN} = \left\lceil \frac{M}{m_r} \right\rceil \left\lceil \frac{N}{n_r} \right\rceil < 2 T \quad \text{and} \quad \left\lceil \frac{K}{k_c} \right\rceil \ge 2\right) \quad \text{or} \quad \left(\left\lceil \frac{M}{m_r} \right\rceil < T \quad \text{and} \quad \left\lceil \frac{K}{k_c} \right\rceil \ge 4 \quad \text{and} \quad M N \le 65536\right)
$$

When triggered (and at least `2` partial buffers fit inside the `16 MiB` `SPLITK_C` workspace cap), `v17` (`omp_brgemm_splitk`) selects $S_K \in [2, 16]$ and partitions $[0, K)$ into $S_K$ disjoint depth slices:

1. **Per-`(s, tile_n)` column-band grouping for `1.00x` `pack_b` and lock-free `C_part[s]` writes**: `SPLITK_C` provides $S_K$ `64 B`-aligned partial output slices `C_part[0 .. S_K-1]` (each `<= 256 KiB` when $M N \le 65536$, staying in L2/L3). Whenever $\lceil M / m_r \rceil \le 16$ and $S_K \cdot \lceil N / n_r \rceil \ge 2T$, the scheduler bundles all row tiles of a column band into one `(s, tile_n)` task: the claiming thread **packs that `B` column panel once (`1.00x`, zero duplication)**, sweeps all row tiles, and reuses L2-resident `A` across adjacent column tasks in the same slice with zero locks or atomic contention.
2. **Pure C11 JIT `BRGEMM` continuous-accumulation primitive**: `jit_emit_brgemm_kernel` emits a microkernel accepting pointer arrays `(a_batch[], b_batch[], depths[], batch_len)` (capping `A_batch + B_batch <= 512 KiB` per batch to stay inside private L2). The machine code loops across multiple $K$ sub-panels while **keeping all accumulator registers (`zmm0..15` for `8x32`, up to `zmm0..23`) live in registers without intermediate stores**, writing `C_part[s]` once at the end of the batch. On normal medium-to-large square matrices where skinny routing is inactive, pre-patch tests (`exp17/square` in Suite A at `KC=256`) showed that forcing `2*KC` batches with inter-batch barriers regresses `4.46%-9.77%` behind barrier-free `v16`. Therefore `v17` delegates normal 2D shapes directly to `v16`'s dual-slot work-stealing engine, matching `v16` within `±0.04%` across all 4 square sizes in Suite B (`KC=512`), reaching `1161.06 GFLOPS` at `N=2048`.
3. **Single-pass vectorized reduction with fused epilogue**: After one team barrier, the 16 cores split $C$ by rows ($M \ge T$) or columns ($M < T$), run a `target("avx512f")` / `target("avx2,no-avx512f")` vector reducer over `C_part[0 .. S_K-1]`, and apply `alpha / beta / bias / ReLU` right before writing the final $C$.

![Batch-Reduce GEMM (BRGEMM) diagram (source: Georganas et al., High-Performance Deep Learning via a Single Building Block, arXiv:1906.06440, 2019, Fig. 2): (a) accumulates products of non-adjacent sub-block pairs into one set of accumulators for C_j without intermediate memory writes; (b) 32-register outer-product allocation (original figure uses column-major layout loading A vectors and broadcasting 6 B scalars; our row-major JIT microkernel loads 2 B vectors and broadcasts A scalars row by row into zmm0..15/23)](res/cpu-gemm-modern/georganas2019-brgemm-fig2.png)

<details>
<summary>Note: Why Split-K reduces into separate C_part[s] slices instead of atomic floating-point adds directly on C</summary>

Some GPU kernels and simple CPU prototypes write `Split-K` results directly into `&C[i * ldc + j]` with atomic float additions. On x86 CPUs, there is no 512-bit vector atomic float add, forcing a scalar `lock cmpxchg` retry loop with three drawbacks: (1) a 16-wide `ZMM` store degrades into 16 scalar bus-locked CAS loops, with 16 cores fighting across CCDs over the same cache lines in skinny $C$; (2) non-deterministic thread commit order changes IEEE-754 floating-point summation order (`(a + b) + c != a + (b + c)`), introducing bit-level non-determinism across runs; and (3) no thread knows whether it is the last contributor, preventing in-place `bias + ReLU` fusion before writeback. Reducing `64 B`-aligned `C_part[0 .. S_K-1]` buffers in fixed `s = 0 .. S_K - 1` order preserves bit-level determinism and fuses epilogues in one pass.
</details>

#### Case B: Low-Reuse Packing Bandwidth Amplification on Wide-`N` Skinny-`M` (`Column-SUP`)

Now examine another decoding shape: `M=16, N=4096, K=4096` (FFN gate or vocabulary projection, `alpha=1, beta=0`). Along $N$, it already has $4096 / 32 = \mathbf{128 \ge 2T = 32}$ column panels, enough to saturate all 16 cores by splitting columns alone (even though it also triggers the second `Split-K` sub-clause $\lceil M / m_r \rceil = 2 < 16$ and $M N = 65536$, it needs neither `Split-K` packing nor partial reduction). Yet sending it through the standard five-loop packed path yields barely over two hundred GFLOPS, under one-fifth of peak.

Cache traffic explains why. Matrix $B$ (`4096 x 4096`) occupies **`64 MiB`**. In a `4096 x 4096` square call, packing `64 MiB` of $B$ into `B_c` pays off because it is reused across $\lceil 4096 / 8 \rceil = 512$ row microtiles (`0.2%` amortized cost). At $M = 16$, however, the runtime reads `64 MiB` of strided $B$, writes `64 MiB` into `B_c`, and reads it again in the microkernel (**`>= 192 MiB`** of traffic, over `3x` direct un-packed reads) **for only `2` row microtiles of reuse**, while `pack_b` strides down columns separated by `4096 x 4 B = 16 KiB` (`4` pages per row), overflowing the 72-entry L1 DTLB.

`v17` therefore evaluates `jit_mt_can_col_sup` before `Split-K`: when `alpha == 1.0f && beta == 0.0f` (with optional `bias / ReLU`), $M \le 3 \cdot m_{r,\text{sup}} = 18$, and $\lceil N / n_r \rceil \ge 2T$, execution takes the **barrier-free `Column-SUP` direct path** (note that under pure AVX2 where $n_r = 16$, `N = 512` already provides `32 = 2T` panels, so `1x512x4096` and `4x512x8192` use `Split-K(sk=2)` under AVX-512 but hit zero-pack `Column-SUP` automatically under AVX2):

- **Zero `pack_b`, zero barriers inside the compute loop**: All 16 cores split $[0, N)$ evenly by column micropanel and finish their panels independently, incurring **0 `pack_b` writes and 0 intra-loop barriers**. Each core processes sub-bands of up to 8 panels (`256` columns) across the full depth $K$, keeping the active output tile $C_{\text{band}}$ ($16 \times 256 \times 4\text{ B} = \mathbf{16\text{ KiB}}$) inside its private L1d/L2.
- **Two-regime depth step `kc_sup` calibrated by heatmap `HM19`**: Direct strided reads of $B$ trade L1 DTLB page span against $C_{\text{band}}$ accumulation round-trips. Sweep `HM19` (`kc_sup in {16..256}`) identifies a sharp cut at $m_{r,\text{sup}} = 6$: when $M \le 6$ (one row microtile, zero cross-row reuse of $B$, e.g., `4x4096x8192`), **`kc_sup = 32`** wins (touching `32-64` `4 KiB` pages per step, staying inside Zen 4's `72`-entry L1 DTLB). When $6 < M \le 18$ (`2-3` row microtiles sharing $B$, e.g., `16x3072x4096` or `16x4096x8192`), **`kc_sup = 256`** stays inside the `3072`-entry L2 DTLB and `1 MiB` L2 while cutting $C_{\text{band}}$ load/store passes to **`1/8`**, jumping `16x3072x4096` from `584.6` to **`841.2 GFLOPS`** and lifting `16x4096x8192` (`128 MiB` weights) to **`503.2 GFLOPS`** (`2.82x` over `v16`, `3.73x` over `openblas_zen`).

### 2. Three Local Epilogue Fusion Paths vs. Full-Matrix Two-Pass Scans

Linear layers and attention projections typically follow GEMM immediately with bias addition and activation:

$$
C_{i, j} \leftarrow \operatorname{ReLU}\!\left(\alpha \sum_{p=0}^{K-1} A_{i, p} B_{p, j} + \beta C_{i, j} + \text{bias}_j\right)
$$

Using standard `cblas_sgemm` followed by an OpenMP + SIMD post-processing pass (the fair baseline `openblas_sgemm_ex` in `src/ref_openblas.c`, which calls `cblas_sgemm` and then `#pragma omp parallel for schedule(static)` over `AVX-512 / AVX2` row kernels) forces **two full-matrix sweeps over $C$**: `cblas_sgemm` writes all of $C$ (evicting early rows of $C$ from L1d/L2 on large outputs), and the second parallel region re-reads all of $C$, adds `bias`, applies `max(0, x)`, writes $C$ back, and pays a second parallel synchronization.

Our runtime instead fuses the epilogue in place along whichever execution path handles the shape, avoiding a second pass over $C$:

**Path 1 (Standard 2D packed path, in-register fusion inside `jit_emit_brgemm_kernel`)**: For all fused shapes on 1T `v14` and normal square sizes on 16T `v17` (`512, 1024, 2048`), the JIT emitter inserts up to four vector operations directly onto **live accumulator registers `zmm0..15/23` (or `ymm0..11`)** based on `aux->flags` before storing to memory:

1. If `JIT_EPI_ALPHA` (`alpha != 1.0f`) is set on the final pass, broadcast `aux->alpha` and scale all accumulators via `vmulps`.
2. If accumulating into target $C$: when one pass covers full $K$ and `beta != 0.0f`, scale old $C_{\text{old}}$ by `beta` directly in registers. When $K$ spans multiple outer `KC` chunks, scaling early could turn huge finite partial sums (such as `±2^127`) that cancel in later chunks into `Inf / NaN`; therefore, whether `beta == 0.0f` (accumulating unscaled partial sums directly in $C$ while skipping reads of old $C$ on pass 1 to block pre-existing `NaN / Inf`) or `beta != 0.0f` (accumulating pure unscaled products in `SPLITK_C` and combining $\alpha C_{\text{acc}} + \beta C_{\text{old}}$ on the final pass), `alpha` scaling always waits until reduction finishes.
3. On the **final depth batch covering the end of $K$ (`last_p`)** only, if `PER_COL` or `PER_ROW` bias is enabled, load or broadcast `aux->bias_ptr` and execute `vaddps`.
4. Also on `last_p` only, if `SGEMM_ACT_RELU` is set, execute `vmaxps` against a zeroed register (placed as the second source operand so both negative numbers and IEEE-754 `-0.0f` normalize to `+0.0f`), then store once to $C$.

Apart from reading the 1D `bias` vector, register fusion performs zero extra reads or writes on $C$.

**Path 2 (`Split-K`) and Path 3 (`Column-SUP` hot-band fusion)**: Under `Split-K`, the epilogue runs during the final vectorized reduction of `C_part[0 .. S_K-1]` right before writing $C$. Under unpacked `Column-SUP` (such as `16x4096x4096` in `16T` fusion benchmarks, where `alpha=1, beta=0, M=16 <= 18`), each core finishes its full-$K$ `16x256` sub-band (**`16 KiB`**) via `uk->sup` and immediately runs `jit_mt_apply_band_epilogue` while those `16 KiB` sit hot in private L1d/L2 (noting that a `16 KiB` row stride is a multiple of `4 KiB`, so 16 rows map to overlapping sets in 8-way L1d and spill harmlessly into the `1 MiB` private L2). This preserves `Column-SUP`'s elimination of `64 MiB` `pack_b` while avoiding a second cross-core sweep over the `256 KiB` $C$ matrix (`750.7 GFLOPS` cross-process median vs. `146.1 GFLOPS` for two-pass `openblas_zen`, a **`5.09x`** paired speedup).

![Comparison between the unfused two-pass full-matrix baseline and v17's three local epilogue fusion paths: left, two-pass scanning writes out all of C, evicts near caches, and re-reads/re-writes across cores (~3x logical C traffic at beta=0, 146.1 GFLOPS median for two-pass Zen at 16x4096x4096); right, v17 fuses bias + ReLU inside BRGEMM registers on the last pass, during Split-K slice SIMD reduction, or in-place on the 16 KiB L1d/L2 hot band of Column-SUP (reaching 750.7 GFLOPS, a 5.09x paired speedup)](res/cpu-gemm-modern/gemm-epilogue-fusion-paths-en.svg)

### 3. Static Weight Prepacking, Victim L3 Serpentine Order, and Four-Gate Streaming Stores (`v18`)

The final version `v18` (`omp_prepack_nt`) targets two production scenarios: **reusing one static weight matrix $B$ across thousands of inference requests**, and **huge matrices whose combined footprint overflows the dual-CCD `64 MiB` L3** (`N = 4096..6144`, `192-432 MiB` total).

#### One-Time Weight Prepacking via `sgemm_prepack_b`

In online inference, weight matrix $B$ is constant. Re-reading and re-packing tens or hundreds of megabytes of $B$ on every request is pure stateless API overhead. `sgemm_prepack_b(K, N, B, ldb, max_threads)` packs the entire matrix $B$ once in parallel at model load time according to the machine's `(nr, kc, isa)` parameters into a persistent `64 B`-aligned anonymous `mmap` buffer (`struct sgemm_packed_b`). Every subsequent `sgemm_compute_prepacked` call gains two advantages:

- **Zero `pack_b` copies and zero micropanel Epoch synchronization**: All cores read directly from `B_packed->data` at fixed offsets (thread-safe for concurrent shared callers). Measuring the `sgemm_compute_prepacked` compute phase (excluding one-time load-phase `sgemm_prepack_b`), `16T` square `N=2048` rises to **`1178.81 GFLOPS` (`95.89%` of the 16-core peak; `1177.68 GFLOPS` in the `openblas_zen` paired group, `+4.53%` ahead)**.
- **L2-adaptive `kb_step` segmentation for skinny matrices**: Online `Column-SUP` avoids packing, yet still reads raw $B$ across `16 KiB` row strides. Once $B$ is prepacked into contiguous micropanels, whenever the skinny fast-path criteria hold ($M \le 64$, $4 M K \le 512\text{ KiB}$, and $\lceil N / n_r \rceil \ge 2T$), `v18` runs barrier-free column-panel parallelism: if a column fits in 1 row microtile ($M \le m_r$, e.g., `8x4096x4096`) or `beta != 0`, a single full-depth `BRGEMM` pass finishes the reduction (`8x4096x4096` hits **`1070.40 GFLOPS`**, **`8.04x`** over online `openblas_zen`'s `132.97 GFLOPS`). If multiple row microtiles exist ($M > m_r$) with `beta == 0` and `num_pc > 1` (`16x4096x8192` or `32x4096x4096`), `v18` caps per-batch depth `kb_step` by `A_batch + B_batch <= 512 KiB` so the prepacked column panel stays inside the core's `1 MiB` L2 while sweeping all row microtiles, speeding up by **`+29.97%` to `+168.28%`** over online `v18` (**`4.92x` and `3.03x`** over online `openblas_zen`).

#### Serpentine (Zig-Zag) Traversal Above `64 MiB` Victim L3

At `N = 4096..6144`, `|A| + |B| + |C|` exceeds the dual-CCD `64 MiB` L3. Under a standard unidirectional row scan (`ic = 0, MC, ..., M - MC`), by the time cores reach `M - MC` on one outer pass, the `ic = 0` row bands have long been evicted from the `64 MiB` Victim L3. Jumping back to `ic = 0` on the next pass immediately evicts the trailing `M - MC` bands just spilled from private L2 into Victim L3 before they can be reused.

When `v18` detects $|A| + |B| + |C| > S_{L3,\text{total}}$ (`64 MiB` here), it flips outer row traversal to **alternating serpentine (zig-zag) order**: even passes scan `0 -> I - 1`, and odd passes scan `I - 1 -> 0` (on large matrices below the `64 MiB` streaming-store gate such as `N=3840`, the barrier-free dual-slot work-stealing engine enables `use_snake` directly, reaching `1131.92 GFLOPS` at `16T`, `+1.91%` over `openblas`).

#### Four-Gate Full-`K` Single-Pass Non-Temporal Streaming Stores (`vmovntps + sfence`)

Writing large outputs to DRAM introduces **x86 Write-Allocate and Read-For-Ownership (RFO)** traffic. When a cold `64-144 MiB` output matrix $C$ (`N = 4096..6144`) is overwritten from scratch (`beta == 0`), a normal `vmovups` store miss triggers write-allocation: the CPU **reads the old `64 B` cache line from DRAM first** (~$4 M N$ bytes of RFO read traffic under a cold cache model), modifies it, and later writes it back (~$4 M N$ bytes of write traffic). Writing a write-only $C$ thus causes ~**$8 M N$ bytes** of DRAM traffic and evicts hot $A, B$ panels from L2/L3.

x86 provides the **non-temporal store `vmovntps`**, which streams full `64 B` lines through the core's Write-Combining Buffer (WCB) without write-allocation, reducing cold-$C$ DRAM traffic toward **$4 M N$ bytes** and avoiding cache pollution (the experiments below verify gate activation and end-to-end throughput directly; hardware memory-controller RFO byte counters were not sampled).

![Official AMD Zen 4 Load-Store Unit (LSU) and Write Combining Buffer (WCB) block diagram (source: AMD Software Optimization Guide for the AMD Zen4 Microarchitecture, Publication 57647, Fig. 7): regular vector stores write into the 32 KB L1 data cache and trigger write-allocation on misses; non-temporal vmovntps stores route through the Retired Store Buffer on the far right into the Write Combining Buffer and stream downstream without L1d write-allocation](res/cpu-gemm-modern/amd-zen4-sog-fig7-lsu-wcb.png)

Unconditional `vmovntps` often degrades performance by `> 10%` or faults on unaligned addresses because two hardware prerequisites are easily violated:

1. If $|C| < S_{L3}$, ordinary stores keep $C$ in L3 for the next layer, whereas `vmovntps` forces slow main-memory writeback.
2. **Cache-residency hazard across multiple `K` passes**: If `K = 4096` is split into 16 `KC = 256` steps that update $C$ repeatedly, the first 15 steps bring $C$ into cache; issuing `vmovntps` on the 16th pass still pays coherency snoop and dirty-line flush penalties, often running slower than `vmovups`.

To ensure `vmovntps` fires only when $C$ has zero prior cache residency, `v18` enforces **four strict gates** alongside full-depth single-pass `BRGEMM`:

- **Gate 1 (Capacity overflow)**: Output bytes $4 M N \ge S_{L3,\text{total}}$ (default `64 MiB`, i.e., $N \ge 4096$; at `N = 3840`, `56.25 MiB < 64 MiB` is a negative control with NT off; `SGEMM_NT_THRESHOLD_BYTES` allows controlled overrides).
- **Gate 2 (Full-`K` single-pass zero residency)**: `beta == 0.0f`, `k_chunks <= V18_MAX_K_CHUNKS (256)`, and column macroblock width $n_{c,\text{nt}}$ is narrowed against a `6 MiB` per-domain L3 budget (deriving **`NC_nt = 384 / 288 / 256`** for `K = 4096 / 5120 / 6144` under AVX-512) so the entire $K \times n_{c,\text{nt}}$ `B_c` block (`<= 6 MiB`) fits in local L3 and one $m_r \times K$ row strip (`<= 192 KiB`) fits in private L2. `BRGEMM` with `batch_len = total_pc_steps` **reduces all of $[0, K)$ in registers in one pass**, so $C$'s lines are never touched before `vmovntps` writes them.
- **Gate 3 (Full vector width)**: Enabled only on full-width interior tiles (`JIT_COL_FULL`, filling one or two complete `64 B` lines to saturate the WCB); trailing partial columns narrower than `NR` fall back to ordinary masked stores.
- **Gate 4 (Full `64 B` cache-line alignment)**: Under AVX2 (`32 B` vectors), aligning only to `32 B` could mix non-temporal stores and ordinary tail stores inside the same `64 B` cache line. `v18` checks `(c_tile & 63u) == 0` on every tile under both AVX-512 and AVX2, plus `(ldc_bytes & 63u) == 0` when `tile_rows > 1`, before enabling `JIT_EPI_NT_STORE`. Every thread that emitted NT stores runs `v18_sfence()` before leaving the parallel region, followed by a master fence on return so all weakly-ordered WCB writes are globally visible.

To separate the effects of prepacking, serpentine traversal, and `vmovntps`, the same `v18` source registers an identical control entry **`omp_prepack_nt+nont`** with identical `NC_nt`, full-`K` `BRGEMM`, and serpentine order, disabling only `vmovntps` in favor of `vmovups`.

### 4. End-to-End Verification of `v17` and `v18` and Interactive Dashboard

The figure below pairs `v16`'s tail-latency reduction under `8+2` asymmetry and `CPU 7` jitter (left) with `v17` and `v18`'s progression across LLM skinny matrices on 16 cores (right):

![Asymmetric 10T (8+2) and single-core-jittered 16T throughput/tail-latency comparison (left) and 16-core inference skinny-matrix progression from OpenBLAS Zen through v16, v17, and prepacked v18 (right)](res/cpu-gemm-modern/data-modern-skinny-tail-en.svg)

First, `exp17` (Suite B, `KC=512`) evaluates 7 representative LLM decoding and small-batch projection shapes across 12 independent pairs at `16T` and `2.401 GHz` (showing auto-selected routes for both AVX-512 and `SGEMM_JIT_ISA=avx2`):

| Skinny Shape `M x N x K` | `v17(512)` / `v17(AVX2)` Route | `v16` No Split-K (GF) | `v17(512)` Med (GF) | `v17 / v16` `[95% CI]` | `openblas` (512) | `openblas_zen` (AVX2) | `v17(512) / Zen` | `v17(AVX2) / Zen` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1x256x4096` | `Split-K (sk=4 / sk=2)` | 40.06 | **102.30** | **`2.56x`** `[+153.8%, +158.9%]` | 20.51 (`4.98x`) | 14.86 | **`6.90x`** | **`5.36x`** |
| `4x256x4096` | `Split-K (sk=4 / sk=2)` | 173.86 | **363.10** | **`2.11x`** `[+106.8%, +114.8%]` | 69.64 (`5.19x`) | 58.24 | **`6.24x`** | **`5.57x`** |
| `1x512x4096` | `Split-K (sk=2)` / `Col-SUP (kc=32)` | 60.58 | **117.89** | **`1.96x`** `[+92.6%, +99.1%]` | 29.33 (`3.98x`) | 27.18 | **`4.30x`** | **`4.94x`** |
| `4x512x8192` | `Split-K (sk=2)` / `Col-SUP (kc=32)` | 235.90 | **395.07** | **`1.66x`** `[+62.7%, +69.6%]` | 120.08 (`3.27x`) | 97.72 | **`4.06x`** | **`5.69x`** |
| `32x1024x4096` | `Split-K (sk=4, col-band grouped)` | 371.00 | **848.64** | **`2.30x`** `[+126.9%, +132.2%]` | 488.38 (`1.73x`) | 343.11 | **`2.47x`** | **`2.03x`** |
| `4x4096x8192` | `Column-SUP (kc_sup=32)` | 104.85 | **151.10** | **`1.43x`** `[+41.9%, +43.8%]` | 80.97 (`1.81x`) | 82.56 | **`1.80x`** | **`1.68x`** |
| `16x4096x8192` | `Column-SUP (kc_sup=256)` | 176.96 | **503.23** | **`2.82x`** `[+179.8%, +185.0%]` | 191.81 (`2.61x`) | 133.62 | **`3.73x`** | **`2.82x`** |

Paired results for epilogue fusion, weight prepacking, and above-`64 MiB` L3 streaming stores:

| Workload & Dimension (`2.401 GHz` locked) | Versions, Baselines & Suite | Tested Shapes | Measured Median GFLOPS & 12-Pair Gains `[95% CI]` |
| --- | --- | --- | --- |
| `exp14 / exp17` `bias + ReLU` fusion vs two-pass scan | `1T v14` vs `openblas / openblas_avx2` (A+B); `16T v17` vs `openblas / openblas_zen` (B) | `1T`: `{256, 512, 1024, 16x4096x512}`; `16T`: `{512, 1024, 2048, 16x4096x4096}` | `1T` (in-register): **4/4 wins vs `openblas` (`+4.20%..+19.50%`; `+3.40%..+18.92%` with `beta`)**; pure AVX2 3 wins 1 equiv vs `openblas_avx2` (`+0.05%..+11.10%`). `16T`: `v17` hits `1080..1159 GF` on `512/1024/2048` (**`+42.20% / +11.72% / +3.12%`** vs `Zen`), **`750.7 GF`** on `16x4096x4096` (`Col-SUP` hot-band fusion, **`5.09x`** vs `Zen`, `3.18x` vs `openblas`) |
| `exp18` persistent weight prepacking (`16T`, excl. initial `prepack_b`) | `v18_prepack` vs online `omp_prepack_nt` & `openblas_zen` (Suite B) | `{8x4096x4096, 16x4096x8192, 32x4096x4096, 512, 1024, 2048}` | Skinny shapes hit **`1070.4 / 658.9 / 1114.5 GF`**, **`2.14x / 1.30x / 2.68x`** over online, **`8.04x / 4.92x / 3.03x`** over online `openblas_zen`; square `N=1024 / 2048` hit `1167.8 / 1178.5 GF` in online pair and **`1168.0 / 1177.7 GF`** vs `Zen` (**`+13.48% / +4.53%`**; `1178.81 GF` on scaling curve) |
| `exp18` above-`64 MiB` L3 serpentine & 4-gate `vmovntps` ablation (`16T`) | `v18 (omp_prepack_nt)` vs same-schedule `v18+nont` vs `openblas / openblas_zen` (`3840/4096` B, `5120/6144` & `Zen` A) | `N in {3840 (56.25 MiB below), 4096, 5120, 6144}` | Below gate `N=3840` (`0` NT calls, dual-slot serpentine): **`1131.9 GF`** (**`+1.91%`** vs `openblas`); above gate `N=4096..6144` equiv to `openblas` (`+0.06%..+0.65%`), same-schedule `vmovntps` vs regular store **`-0.11%..+0.22%`** (all equiv; `HM20` at fixed `NC_nt=512` gives `+0.47%` 6-size geomean), `beta=1` control `+0.00%` |

Two effects in this table merit separate explanation (the atomic `v18_nt_calls` counter in `bench` and `exp_modern_patch_verify.sh` verified gate triggers directly: `0` NT calls at `N=3840` or `beta=1`, and `24` NT calls at `N=4096, beta=0`; DRAM-controller RFO byte counters were not sampled):

1. **Why same-schedule `omp_prepack_nt` vs. `omp_prepack_nt+nont` differs by only `-0.11%` to `+0.22%` at `N=4096..6144` (all within `±1%` equivalence)**: Look at the arithmetic intensity relative to output matrix $C$: square SGEMM performs $2 N^3$ FLOPs while writing $4 N^2$ bytes once to $C$, giving **write-back arithmetic intensity $\mathrm{AI}_C = \frac{2 N^3}{4 N^2} = \frac{N}{2} = \mathbf{2048..3072\text{ FLOP/B}}$ (`8,192-12,288` FLOPs per stored `float`)**. At `~1100 GFLOPS` on 16 cores, `N=4096` takes `~124 ms`; even eliminating an entire `64 MiB` cold-`C` write-allocate read at `60 GB/s` DRAM bandwidth saves at most $64 \times 2^{20} / (60 \times 10^9) \approx 1.1\text{ ms}$ (under `0.9%` of wall-clock time, further bounded in practice by cache-line residency and WCB occupancy). Non-temporal stores may yield larger end-to-end gains on low-arithmetic-intensity operators such as matrix addition, LayerNorm, or shallow-$K$ projections.
2. **Why online `v18` in Suite A still trails `openblas_zen` by `3.57%-3.91%` at `N=4096..6144`**: This gap does not come from `vmovntps` itself (which matches same-schedule `+nont`). Rather, Gate 2 narrows outer column blocks from the dual-slot path's `NC=1536` down to `NC_nt = 384 / 288 / 256` and adds synchronization between column batches to fit full-$K$ `B_c` inside one CCD's L3. The scheduling overhead of narrower column batches outweighs the sub-millisecond DRAM savings at such high arithmetic intensity. Recording both the gate behavior and its net boundary separates mechanism correctness from end-to-end payoff.

The interactive dashboard below compiles the `16T` and `1T` scaling curves for `v14`-`v18`, 9 modern paired confidence-interval sets, `CPU 7` `p50 / p99` tail-latency distributions, and 8 representative modern search and mechanism heatmaps:

![Interactive dashboard for pure C11 JIT, lock-free work stealing, skinny matrices, and weight prepacking at 2.401 GHz (v14-v18)](res/cpu-gemm-modern/wave4-modern-jit-runtime-en.html)

<details>
<summary>Details: Commands to reproduce the 6-hour modern suite and the patch-verification suite on a locked 2.401 GHz TTY</summary>

Switch to a text-only TTY without desktop load (e.g., `Ctrl+Alt+F3`), verify full battery charge (`BAT1/status = Full`) with AC power connected, and run locked-clock measurements in `cpu-sgemm`. **Suite A** (`modern_suite/20261212-074532`) records the pre-patch baseline (`KC=256`) and 21 heatmaps; after applying the `KC=512`, adaptive `kc_sup`, `M=32 Split-K`, and L2-segmented prepacking patches, the SHA-256 hashes of the current working tree match **Suite B** (`modern_patch_verify/20261212-205304/provenance.txt`) exactly. Script 2 reproduces Suite B directly on the current tree, while Script 1 re-runs the full five-stage suite under the patched parameters:

```bash
cd /home/jianyeshi/Note/Tutorials/cpu-sgemm
sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh

# 1. Full 5-stage modern parameter search, ablations (S1/S2/S3), PMU, and heatmap suite (~5.3 hours)
./scripts/measure.sh ./experiments/run_modern_suite.sh

# 2. Targeted verification suite for KC=512, adaptive Column-SUP, M=32 Split-K, and L2 prepack segmentation (~24 min, matches Suite B)
./scripts/measure.sh ./experiments/exp_modern_patch_verify.sh

sudo ./scripts/restore_env.sh
```

Both formal locked-clock archives and their source hash manifests (`provenance.txt`) reside under `results/<host>/modern_suite/<timestamp>/MODERN_OVERVIEW.md` and `results/<host>/modern_patch_verify/<timestamp>/PATCH_VERIFY_OVERVIEW.md`.
</details>

## Full Progression Summary (`v0` to `v18`) and Extensions to Low-Precision and Matrix-Tile Instructions

Across all nineteen versions (`v0` to `v18`) in Parts 1 and 2, no third-party compute library or external assembler is linked. Starting from a 15-line triple loop (`0.20 GFLOPS` on 1 core), each step isolates one hardware bottleneck exposed by the previous step, building a self-contained pure C11 adaptive GEMM runtime on a single `2.401 GHz` 16-core dual-CCD processor:

| Stage | Versions | Hardware / System Bottleneck Solved | Core Mechanism Introduced | Representative Milestone at `2.401 GHz` |
| --- | --- | --- | --- | --- |
| Single-core memory layout | `v0 -> v4` | Strided `B` set conflicts, serial reduction chains, repeated `C` traffic, TLB thrashing | `ikj` reorder, 3D L2 blocking, `8x8` register outer product, GotoBLAS micropanel packing | `N=2048` rises from `0.2037` to `61.01 GFLOPS` (`299.5x`) |
| Single-core modeling & tuning | `v5 -> v9` | Load-queue saturation, hoisted-broadcast spills, stack edge copies, FP scheduler pressure from double-pumped FMAs | Inside-out candidate modeling, `6x16` with a zero-instruction `SCHEDULE_FENCE`, double-pumped AVX-512 `4x32` + `__mmask16` masked stores | `73.28 GFLOPS` on 1 core (`95.4%` of peak); matches hand-written assembly at equal shapes |
| Static multicore & dual-CCD modeling | `v10 -> v13` | 1D wave starvation, 2D duplicate `pack_a`, cross-CCD shared `B_c`, global barriers | Fine `MC=16` contraction, L3/CCD column partitioning, per-domain `TEAM_B` + intra-CCD spin barriers | `16T` `N=2048` reaches **`1122.47 GFLOPS`** (`15.31x` strong scaling, `91.3%` of peak) |
| Pure C11 probing & runtime JIT | `v14 -> v15` | Non-portable search, `SIGILL` on older ISAs, small-matrix packing regression, odd-panel skew | Zero-VEX `CPUID/XGETBV/sysfs` probe, dual-regime solver (`KC=512` MT) + `ABBA` warmup, `W^X` JIT, `SUP`, boundary row split | 1T `SUP` hits **`64.42-74.98 GFLOPS` (up to `97.6%` of peak)**; `16T` `N=2048` reaches **`1152.98 GFLOPS`**, fixing `N=32/64` and `16:17` skew |
| Barrier-free stealing & workload expansion | `v16 -> v18` | Barrier straggler waits, skinny-matrix idle cores / low-reuse packing, two-pass epilogues, repeated weight packing | Even/odd `B_c[2]` + 3-state Epoch + cross-CCD stealing, `BRGEMM + Split-K` / adaptive `Column-SUP`, local epilogue fusion, L2 prepacking & 4-gate `vmovntps` | Online `16T` hits **`1159.5-1161.1 GFLOPS`**, cuts jittered `p99` by **`44.5%-46.1%` (`1.80x / 1.86x`)**; skinny online beats `Zen` by **`1.80x-6.90x`**, prepacked hits **`8.04x`**, square hits **`1178.81 GFLOPS` (`95.9%` peak)** |

This architecture (analytical modeling + runtime probing with micro-calibration + pure C11 `W^X` JIT + domain-bucketed work stealing) extends naturally to low-precision dot-product units and 2D matrix-tile instructions:

- **Extending to `BF16 / INT8` dot-product instructions (`AVX512-BF16`, `AVX512-VNNI / AVX-VNNI`)**: Both `vdpbf16ps` (dot product of paired `BF16` values into `FP32` accumulators) and `vpdpbusd` (dot product of 4 `u8 x s8` pairs into `i32` accumulators, shared across 512-bit `AVX512-VNNI` and VEX 128/256-bit `AVX-VNNI`) use the same vector outer-product accumulator structure. Outer cache blocking and multicore scheduling carry over directly; porting requires two targeted changes: (1) updating `pack_a / pack_b` from scalar layout to **K-pair (2 `BF16` elements packed per `32-bit` word) or K-quad (4 8-bit elements packed per `32-bit` word in VNNI interleaved order, zero-padding misaligned `K` tails)**; and (2) substituting the dot-product opcodes inside `jit_x86.c` alongside zero-point offsets, dequantization scaling in the epilogue, and updated register ratios.

![x86 VNNI low-precision quad dot-product diagram (source: Intel 64 and IA-32 Architectures Optimization Reference Manual, Vol. 1, Fig. 8-1): 512-bit AVX512-VNNI VPDPBUSD sums 4 adjacent u8 x s8 pairs (K-quad interleaved layout) directly into i32 destination lanes, replacing the legacy multi-instruction VPMADDUBSW (with 16-bit signed saturation) + VPMADDWD + VPADDD sequence](res/cpu-gemm-modern/intel-opt-fig8-1-vpdpbusd.png)

- **Extending to 2D matrix-tile instructions (Intel `AMX` / ARM `SME`)**: On architectures with 2D tile registers (such as Intel `AMX`'s eight `1 KiB` `TMM0-TMM7` tiles, where a single `tdpbf16ps` computes a `16x32 x 32x16` matrix multiply-accumulate), hardware handles the inner 2D outer-product array. While the microkernel must be rewritten around the `8` tile registers, `LDTILECFG` shape configuration, the per-tile limit of `16` rows by `64 B` payload, and row `stride` arguments, the outer **L2/L3 cache-capacity blocking model, VNNI/Tile weight prepacking, CCD/NUMA cache-domain isolation, domain-bucketed dynamic work stealing, `Split-K` depth parallelism, and pre-store epilogue fusion** follow the same analytical framework and runtime design.

![Register organization from 1D SIMD vector outer-product microkernels to 2D matrix-tile (Intel AMX) microkernels (source: Georganas et al., Tensor Processing Primitives, Frontiers in Applied Mathematics and Statistics 2022 / arXiv:2104.05755v4 extended version, Fig. 2): left and center show 1D vector outer-product accumulator arrays with 32 registers (AVX-512) and 16 registers (AVX2); right shows Intel AMX's 8 2D tile registers (Tile 0..3 holding output accumulators, Tile 4..5 and Tile 6..7 loading A and B sub-panels)](res/cpu-gemm-modern/georganas2021-tpp-fig2-simd-vs-amx.png)

## References

1. Tyler M. Smith, Robert A. van de Geijn, Mikhail Smelyanskiy, Jeff R. Hammond, and Field G. Van Zee, *Anatomy of High-Performance Many-Threaded Matrix Multiplication*, IEEE IPDPS, 2014.
2. Kamen Yotov, Xiaoming Li, Gang Ren, Maria Garzaran, David Padua, Keshav Pingali, and Paul Stodghill, *Is Search Really Necessary to Generate High-Performance BLAS?*, Proceedings of the IEEE, 93(2), 2005.
3. Alexander Heinecke, Greg Henry, Maxwell Hutchinson, and Hans Pabst, *LIBXSMM: Accelerating Small Matrix Multiplications by Runtime Code Generation*, ACM/IEEE SC16, 2016.
4. Field G. Van Zee, *The BLIS Approach to Skinny Matrix Multiplication*, UT Austin SHPC Technical Presentation, 2019.
5. Justine Tunney, *LLaMA Now Goes Faster on CPUs (`llamafile` `tinyBLAS`)*, 2024, [justine.lol/matmul](https://justine.lol/matmul/).
6. Sandra Catalán, Francisco D. Igual, Rafael Mayo, Rafael Rodríguez-Sánchez, and Enrique S. Quintana-Ortí, *Architecture-Aware Configuration and Scheduling of Matrix Multiplication on Asymmetric Multicore Processors*, Cluster Computing, 19(3), 2016.
7. Evangelos Georganas et al., *High-Performance Deep Learning via a Single Building Block* (arXiv:1906.06440, 2019) & *Tensor Processing Primitives: A Programming Abstraction for Efficiency and Portability in Deep Learning & HPC Workloads*, ACM/IEEE SC21 (2021) / *Frontiers in Applied Mathematics and Statistics* (2022, arXiv:2104.05755v4).
8. H. T. Kung, Vikas Natesh, and Andrew Sabot, *CAKE: Matrix Multiplication Using Constant-Bandwidth Blocks*, ACM/IEEE SC21, 2021.
9. Adrián Castelló, Julian Bellavita, Grace Dinh, Yuka Ikarashi, and Héctor Martínez, *Tackling the Matrix Multiplication Micro-kernel Generation with Exo*, arXiv:2310.17408, 2023.
10. Marat Dukhan, *Accelerating TensorFlow Lite with XNNPACK Integration*, Google Research / TensorFlow Blog, 2020.
11. Project repository (static baseline `v0`-`v13` on `main`; modern runtime `v14`-`v18` and locked-clock benchmark suite in the local `cpu-sgemm/` working tree pending push): [github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm](https://github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm).
