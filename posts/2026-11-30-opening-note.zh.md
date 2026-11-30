---
title: 把简历收进 PDF，这里留给每周的实验笔记
date: 2026-11-30
summary: 把履历信息集中到 PDF 简历，个人主页以后用来写 CUDA、Blackwell 微架构和编译前端的周记。
---

之前的个人主页写得太像一份网页版简历。教育经历、实习职责和三个项目介绍堆在首页，和上面挂着的 PDF 简历内容几乎重合，每次改简历还得同步改两遍。

现在把履历信息全部收进顶部的 PDF 简历里，主页就留给每周的实验记录。平时写 CUDA 内核、读 SASS 反汇编，或者调 PTX 到 LLVM IR 前端时遇到的问题，就在这里记下来。

计划每周发一篇，长短不限。内容有数页长的微基准分析，也有几十行能说明白的小问题，比如记录一次 $BM \times BN$ 分块下的 `tcgen05` 指令约束或异步 barrier 同步写法：

```cuda
// 示例：后续笔记会贴出具体的内核片段与汇编对照
__device__ inline void wait_tma_stage(uint64_t* mbar, uint32_t phase) {
  asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], %2;\n"
               : : "r"(0), "r"(static_cast<uint32_t>(__cvta_generic_to_shared(mbar))), "r"(phase));
}
```

写给自己的记录，自己读着顺畅，也方便日后回查。
