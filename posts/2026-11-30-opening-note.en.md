---
title: Moving the resume to PDF, keeping this space for weekly notes
date: 2026-11-30
summary: Keeping CV details in the PDF and using the site for weekly notes on CUDA kernels, Blackwell hardware, and compiler frontends.
---

The previous version of this site read too much like a web resume. Listing education, internship bullets, and project summaries duplicated what is already in the PDF resume, and every update meant editing the same facts twice.

I moved the full background into the PDF linked at the top and turned the site into a place for weekly notes. When I run into something concrete while writing CUDA kernels, reading SASS, or debugging the PTX-to-LLVM IR frontend, I will write it down here.

I plan to publish one note a week, short or long. Some posts will cover multi-day microbenchmarks, while others may examine a single $BM \times BN$ tile layout, a `tcgen05` instruction modifier, or a barrier wait helper:

```cuda
// Future notes will include kernel snippets and disassembly checks.
__device__ inline void wait_tma_stage(uint64_t* mbar, uint32_t phase) {
  asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], %2;\n"
               : : "r"(0), "r"(static_cast<uint32_t>(__cvta_generic_to_shared(mbar))), "r"(phase));
}
```

Keeping these notes close to the experiments makes them easier to verify and revisit later.
