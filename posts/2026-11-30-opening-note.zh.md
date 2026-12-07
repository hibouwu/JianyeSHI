---
title: CPU上的高性能稠密矩阵乘法 SGEMM
date: 2026-12-02
topic: kernels
summary: 
---

## 导言

矩阵本身是线性代数中最基本的概念之一，而矩阵乘法则是线性代数中最重要的运算之一，从推荐系统降维到大语言模型的 attention、MLP 算子，都要做矩阵运算；谱聚类、成像和反问题也依赖这些运算。流体、结构力学、分子动力学、量子化学、气候和电磁模型都需要离散化或求解矩阵问题。图形学用 Rx+t 变换物体或相机，优化问题常常归结为解线性系统或最小二乘。他的本质是将一个 N 维的向量进行线性变换（线性映射），或者说是将一个向量映射到另一个向量空间中。本文主要针对的是cpu上的高性能稠密矩阵乘法算法的实现和优化，目标是一些cpu的超算和集群上的高性能计算。（比如目前[Top500](https://top500.org/lists/top500)的很多同构超算和集群）

首先定义我们本节的简化后的矩阵乘法运算。先从最简单的情况开始，假设我们有两个矩阵 A 和 B，其中 A 的维度为 N×N，B 的维度为 N×N，那么矩阵乘法 C = A * B 的结果 C 的维度为 N×N。其计算公式如下：

$$
C_{ij} = \sum_{k=1}^{N} A_{ik} * B_{kj}, \quad 1 \leq i,j \leq N
$$

## 矩阵乘法的基线

本文统一使用单精度浮点数（FP32），也就是 SGEMM ([Single percision GEnerale Matrix mutiply](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms))。首先我们定义一个 naive 版的矩阵乘法实现，代码如下：

```c
void naive_sgemm(int N, float *A, float *B, float *C){
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            C[i * N + j] = 0.0f;
            for (int k = 0; k < N; k++){
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
}
```

本文全部代码和实验都在[github.com/hibouwu/TutorialsWeb](https://github.com/hibouwu/TutorialsWeb)这里，欢迎大家 star 和 fork。

![矩阵乘法中 $A$ 的第 $i$ 行与 $B$ 的第 $j$ 列做内积，得到 $C_{ij}$](res/cpu-gemm/gemm-ij.svg)

可以看到图中的矩阵乘法的计算过程是通过三层循环实现的，最外层循环遍历矩阵 C 的行索引 i，中间层循环遍历矩阵 C 的列索引 j，最内层循环遍历矩阵 A 的列索引 k（同时也是矩阵 B 的行索引），计算 A 的第 i 行与 B 的第 j 列的内积，最终得到 C 的第 i 行第 j 列的值。

这个 naive 版本的矩阵乘法实现是最直接的方式，但它在性能上并不理想。但我们现在先定义好性能的衡量指标，通常我们用 GFLOPS（Giga Floating Point Operations Per Second）来衡量矩阵乘法的性能。对于一个 N×N 的矩阵乘法，计算量为 2*N^3 次浮点运算（N^2 个元素，每个元素需要 N 次乘操作和加操作），因此 GFLOPS 的计算公式为：

$$
GFLOPS = \frac{2 * N^3}{T * 10^9}
$$

然后我们需要先排除一些性能测量的干扰因素，主要有两类：一类来自机器本身，比如 CPU 频率的动态变化、线程在不同核心之间迁移；另一类来自测量方式，比如第一次运行时的冷缓存、TLB 未命中和缺页开销。

对于机器本身，我在实验前先把频率调节策略设为 `performance`，把频率锁定在 4 GHz，并关闭 Turbo Boost，避免睿频随温度和负载上下浮动；运行时再用 `taskset` 把进程绑定到固定的核心上，避免线程迁移带来的波动。实验结束后再恢复原来的设置。

```bash
sudo cpupower frequency-set -g performance
sudo cpupower frequency-set -u 4000MHz -d 4000MHz
echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boosthttps://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches   # 清空页缓存，减少内存分配的波动
taskset -c 0 ./build/test_benchmark_large 1024 1024 1024 100   # 单线程绑定到 0 号核心
```

对于测量方式，我们关心的是稳态性能：每个规模先不计时地运行 5 次作为预热(warm-up)，让数据进入缓存、页表建立好；之后固定重复运行若干次，用 `std::chrono` 分别记录每次的耗时，排序后去掉最快和最慢各 10%，对剩下的样本取均值和标准差，再按上面的公式换算成 GFLOPS。

我的测试机器是 AMD Ryzen 9 8940HX（Zen 4，16 核 32 线程），每核 L1d 32 KB、L2 1 MB，L3 共 64 MB（两个 CCD 各 32 MB）。



