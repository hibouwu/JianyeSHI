---
title: Le CV passe en PDF, ce site accueille désormais des notes hebdomadaires
date: 2026-11-30
summary: Le parcours est regroupé dans le CV en PDF. Le site sert désormais à des notes hebdomadaires sur les noyaux CUDA, la microarchitecture Blackwell et les frontends de compilateur.
---

L’ancienne version de ce site ressemblait trop à un CV en ligne. Formation, missions de stage et présentation de trois projets s’empilaient sur la page d’accueil, avec presque le même contenu que le CV en PDF. Chaque mise à jour du CV demandait de modifier les deux.

Tout le parcours se trouve maintenant dans le CV en PDF, accessible en haut de page. Le site garde la place pour les notes d’expérimentation de la semaine. Quand je bute sur un problème en écrivant des noyaux CUDA, en lisant du SASS désassemblé ou en déboguant le frontend PTX vers LLVM IR, je le note ici.

Je prévois une note par semaine, de longueur variable. Certaines seront des analyses de microbenchmarks sur plusieurs pages, d’autres tiendront en quelques dizaines de lignes, par exemple une contrainte de l’instruction `tcgen05` avec un découpage $BM \times BN$, ou une façon d’écrire l’attente sur une barrière asynchrone :

```cuda
// Exemple : les prochaines notes montreront des extraits de noyaux et leur désassemblage.
__device__ inline void wait_tma_stage(uint64_t* mbar, uint32_t phase) {
  asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], %2;\n"
               : : "r"(0), "r"(static_cast<uint32_t>(__cvta_generic_to_shared(mbar))), "r"(phase));
}
```

Ce sont d’abord des notes pour moi. Elles doivent se lire facilement et rester utiles quand je les relirai plus tard.
