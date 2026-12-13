---
title: SGEMM dense haute performance sur CPU (partie 2) : modélisation multicœur, JIT en C11 pur et moteur d’exécution adaptatif moderne
date: 2026-12-09
topic: kernels
summary: Extension de la modélisation formelle du tuilage aux vagues multicœurs, à l’amplification du réempaquetage et au partitionnement par domaines de cache bi-CCD (v10–v13, 1122.47 GFLOPS sur 16 cœurs verrouillés à 2.401 GHz), puis détection matérielle, micro-étalonnage analytique et JIT VEX/EVEX W^X en C11 pur sans dépendance externe (v14–v15), jusqu’au vol de travail dynamique à double slot sans double barrière par pas (latence de queue p99 réduite de 44.5%–46.1% sous perturbation d’un cœur, soit un facteur 1.80–1.86), aux matrices élancées BRGEMM + Split-K / Column-SUP (1.80–6.90× plus rapide qu’OpenBLAS Zen en ligne), à la fusion d’épilogue et au pré-empaquetage des poids (v16–v18, 1178.81 GFLOPS soit 95.9% du pic sur matrices carrées et 8.04× sur matrices élancées pré-empaquetées).
---

## Introduction

À la fin de la [première partie (évolution de l’accès mémoire monocœur et modélisation microarchitecturale analytique)](cpu-gemm-fr.html), nous avions porté la multiplication de matrices en simple précision (SGEMM) sur un seul cœur physique Zen 4 verrouillé à `2.401 GHz` à `73.28 GFLOPS` (`95.4%` du pic théorique monocœur de `76.83 GFLOPS`), tout en butant sur trois limites de la compilation statique par macros :

1. **Inadéquation des paramètres sous topologie multicœur et bi-pucelet (dual-CCD)** : le bloc de lignes profond `MC=128`, optimal sur un cœur, ne découpe que 2 blocs de lignes pour `N=256` sur 16 cœurs, laissant 14 cœurs inactifs. De plus, les 16 cœurs physiques de la machine se répartissent sur deux pucelets de calcul physiquement distincts (deux CCD, chacun doté de 8 cœurs et d’un cache L3 indépendant de `32 MiB`) : les tampons d’empaquetage partagés entre cœurs et les barrières de synchronisation globales déplacent fortement le tuilage optimal.
2. **Obstacles à la portabilité des binaires statiques** : un exécutable compilé avec `-mavx512f` et `-DMR/-DNR/-DMC` figés provoque immédiatement une exception d’instruction illégale `SIGILL` sur un processeur limité à AVX2. Pour les petites matrices (comme `N=64`), passer systématiquement par l’empaquetage dégrade aussi les performances, car le coût de copie dépasse le temps de calcul.
3. **Angles morts sur matrices non carrées et charges d’inférence réelles** : les matrices élancées du décodage autorégressif de grands modèles de langage (comme `M=4, N=4096, K=4096`), la fusion élément par élément `bias + ReLU` en sortie de couche linéaire, la réutilisation multi-requêtes de poids statiques pré-empaquetés, ainsi que l’écriture en flux à faible trafic pour les très grandes matrices débordant du cache L3 de `64 MiB`, restent hors de portée d’un unique nid de cinq boucles calibré pour les matrices carrées.

Cette seconde partie traite ces trois problèmes en trois étapes. Nous étendons d’abord le modèle formel de tuilage dans le cadre statique aux vagues multicœurs, au réempaquetage redondant sur repliement 2D et à la décomposition par domaines de colonnes bi-CCD (`v10` à `v13`), afin de mesurer quantitativement la dérive des paramètres entre 1 et 16 cœurs à `2.401 GHz`. Nous construisons ensuite en C11 pur, sans aucune dépendance externe, la détection matérielle à l’exécution, le micro-étalonnage du solveur analytique, l’émission JIT à la volée de code machine `VEX/EVEX` (avec scellement des pages mémoire de `RW` en `RX` selon la règle `W^X`) et le chemin rapide sans empaquetage pour petites matrices (`v14` à `v15`). Enfin, nous supprimons la double barrière à chaque pas `pc` au profit d’un vol de travail dynamique cloisonné par domaine (`v16`), puis complétons l’architecture avec `BRGEMM + Split-K / Column-SUP` pour matrices élancées, la fusion d’épilogue, le pré-empaquetage des poids et l’écriture en flux conditionnelle au-delà du L3 (`v17` à `v18`). La base d’évolution statique (`v0`–`v13`) est hébergée sur [github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm](https://github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm) ; l’implémentation du moteur d’exécution moderne ajoutée ici (`v14`–`v18`) et la suite de reproduction à fréquence verrouillée résident dans le répertoire `cpu-sgemm/` de l’arbre de travail local du même dépôt (en attente de synchronisation avec les deux lots d’archives expérimentales).

### Plateforme multicœur, hiérarchie mémoire bi-CCD et références équitables

Les mesures de performance officielles restent réalisées sur la même station `AMD Ryzen 9 8940HX` (Zen 4, 16 cœurs physiques, 32 threads logiques), Turbo désactivé et ensemble des cœurs physiques testés verrouillés à la fréquence de base `2.401 GHz`. À raison de `32 FLOP` par cœur et par cycle, le pic théorique conditionnel selon le nombre de threads s’établit ainsi :

$$
\text{Peak}(T) = 32 \times T \times 2.401 \text{ GFLOPS} = \begin{cases} 76.83 \text{ GFLOPS}, & T = 1 \\ 307.33 \text{ GFLOPS}, & T = 4 \\ 614.66 \text{ GFLOPS}, & T = 8 \\ 1229.31 \text{ GFLOPS}, & T = 16 \end{cases}
$$

Contrairement aux essais monocœur qui ne sollicitaient que les caches privés `32 KiB` L1d et `1 MiB` L2, le paramètre matériel déterminant en multicœur est la **topologie d’encapsulation bi-CCD (Core Complex Die)** :

- **Deux caches L3 victimes non inclusifs distincts de `32 MiB`** : les cœurs physiques `CPU 0–7` résident sur `CCD 0` et partagent la première tranche de `32 MiB` de L3 ; les cœurs `CPU 8–15` résident sur `CCD 1` et partagent la seconde tranche de `32 MiB`. Les `64 MiB` de L3 annoncés pour la puce sont donc physiquement scindés entre deux pucelets.
- **Surcoût de traversée de l’interconnexion inter-CCD (Infinity Fabric)** : lorsqu’un cœur de `CCD 1` lit un tampon partagé logé dans le L3 de `CCD 0`, ou lorsque les 16 cœurs tournent en attente active sur une même variable atomique globale, les messages de cohérence de cache et les lignes de données doivent traverser le maillage via le pucelet d’E/S central (cIOD). La latence est nettement supérieure à celle d’un accès L3 local au pucelet, et la bande passante disponible reste bornée par les liens inter-pucelets.
- **Comportement de cache victime non inclusif (Non-Inclusive Victim L3)** : le L3 de Zen 4 recueille principalement les lignes évincées (evict) des L2 privés des cœurs de son propre CCD. Lorsqu’un micro-panneau partagé est chassé du L2 privé d’un cœur, il demeure dans le L3 local de `32 MiB` pour être réutilisé par les autres cœurs du même domaine, ce qui réduit les retours vers la DRAM.

![Topologie d’interconnexion bi-CCD et pucelet d’E/S central cIOD sur AMD Ryzen série 7000 (Zen 4) : à gauche, deux CCD indépendants regroupant chacun 8 cœurs et 32 MiB de L3 partagé sont reliés via les liens Infinity Fabric Die-to-Die (donnés pour 32 B/cycle en lecture cIOD vers CCD et 16 B/cycle en écriture CCD vers cIOD) au contrôleur mémoire unifié du cIOD donnant accès à la DRAM DDR5 double canal](res/cpu-gemm-modern/amd-zen4-2ccd-ciod-topology.png)

<details>
<summary>Précisions : topologies d’affinité des cœurs, double référence OpenBLAS multithread et validation polymorphe à fréquence fixe</summary>

- **Quatre topologies d’épinglage sur cœurs physiques** : les threads SMT frères sont désactivés tout au long des mesures (liaison exclusive aux cœurs physiques `0–15`), avec `OMP_PLACES=cores` et `OMP_PROC_BIND=close`. Nous évaluons `4T (4+0)` (`CPU 0–3`), un CCD plein `8T (8+0)` (`CPU 0–7`, domaines actifs $G=1$), une répartition symétrique inter-CCD `8T (4+4)` (`CPU 0–3, 8–11`, 8 cœurs également mais répartis sur deux L3 indépendants de `32 MiB`, $G=2$), et la puce complète `16T (8+8)` (`CPU 0–15`, $G=2$). La comparaison directe entre `8+0` et `4+4` isole le coût matériel exact du partage de tampon et de la synchronisation entre CCD.
- **Double ligne de référence multithread `OpenBLAS 0.3.29`** : afin d’éviter toute comparaison biaisée contre une bibliothèque monothread ou un chemin d’instructions défavorable, le banc multicœur intègre deux références OpenBLAS multithread effectives : ① `openblas` (version OpenMP par défaut, aiguillée automatiquement vers le noyau multithread AVX-512 `Cooperlake`) ; ② `openblas_zen` (la même bibliothèque OpenMP forcée par `OPENBLAS_CORETYPE=Zen` sur le chemin assembleur écrit à la main `Zen` AVX2). Mesuré sur Zen 4 à 16 cœurs, `openblas_zen` devance systématiquement `Cooperlake` de `4%–7%` pour `N ≥ 1023` ; il sert donc de référence principale aux grandes dimensions.
- **Validation de l’adaptativité par bascules contrôlées à fréquence fixe** : ne disposant que d’une seule station verrouillée à `2.401 GHz`, nous vérifions la détection matérielle et l’ordonnanceur dynamique par commutations contrôlées sur cette même machine : `SGEMM_JIT_ISA=avx2` désactive AVX-512 pour contrôler le repli automatique du solveur vers `6×16` ; le passage entre `1T / 8+0 / 4+4 / 16T` teste l’adaptation à la topologie des domaines de cache ; enfin `taskset -c 0-7,8-9` crée une topologie asymétrique `8+2` et l’injection de charge sur un cœur teste l’absorption de la latence de queue par le vol de travail sans verrou.

</details>

## Extension formelle du modèle statique au multicœur et à la topologie bi-CCD

Le nid de cinq boucles GotoBLAS monocœur (boucle externe `jc` sur le macro-bloc de colonnes $n_c$, boucle `pc` sur la profondeur $k_c$, boucle `ic` sur le macro-bloc de lignes $m_c$, puis deux boucles internes `jr / ir` appelant le micro-noyau $m_r \times n_r$) comporte deux étapes de mise en forme des données : chaque pas `(jc, pc)` réorganise le sous-bloc droit $k_c \times n_c$ dans `B_c`, et chaque pas `ic` réorganise le sous-bloc gauche $m_c \times k_c$ dans `A_c`.

Pour étendre ce schéma à $T$ cœurs physiques, il faut éviter les conflits d’écriture concurrents sur un même micro-bloc de la matrice de sortie $C$, tout en fixant qui empaquette `B_c` et `A_c`, qui les réutilise et où se placent les barrières de synchronisation. Nous avons conçu quatre paliers de parallélisation statique de `v10` à `v13`, décrits à l’aide de quatre notations multicœurs :

- **Threads de travail et domaines de cache** : nombre total de threads actifs $T$, nombre de domaines de cache L3/CCD actifs $G \in \{1, 2\}$, et nombre de threads dans le domaine $g$ noté $T_g$ (avec $\sum_{g=0}^{G-1} T_g = T$).
- **Décompte des tâches de macro-blocs et micro-panneaux** : nombre total de macro-blocs de lignes $I = \lceil M / m_c \rceil$ ; nombre de micro-panneaux de colonnes dans la largeur utile $c = \min(N - j_c, n_c)$ du macro-bloc courant $J = \lceil c / n_r \rceil$ ; nombre total de micro-panneaux de colonnes sur toute la matrice $P = \lceil N / n_r \rceil$.

![Évolution de la propriété des tampons et de la structure de synchronisation sur quatre générations multicœurs statiques : à gauche v10 avec B_c privé par cœur créant des cœurs oisifs par vagues et 16 pack_b redondants ; au centre v11 et v12 avec un unique TEAM_B partagé sur toute la puce provoquant des lectures inter-CCD sur l’interconnexion et des pack_a répétés aux frontières du repliement 2D ; à droite v13 partitionnant les panneaux de colonnes par CCD et synchronisant localement par barrière à inversion de sens](res/cpu-gemm-modern/gemm-mt-ccd-ownership-fr.svg)

La figure ci-dessus résume la matrice de propriété des tampons et les points de synchronisation des quatre variantes :

| Version | Propriété et empaquetage de `B_c` | Propriété de `A_c` et découpage du calcul | Barrières par pas `(jc, pc)` | Problème résolu et goulot résiduel |
| --- | --- | --- | --- | --- |
| `v10` (`omp_ic`) | `PRIVATE_B` indépendant par thread ; chaque thread recevant au moins 1 `ic` exécute un `pack_b` complet | `PRIVATE_A` par thread ; répartition statique 1D sur `ic` | 1 barrière globale (fin de boucle `ic`) | Implémentation simple ; `pack_b` répété jusqu’à $T$ fois, et cœurs inactifs dès que $I$ n’est pas multiple de $T$ |
| `v11` (`omp_shared_b`) | Un unique `TEAM_B` partagé par toute l’équipe ; empaquetage coopératif en parallèle sur `jr` | `PRIVATE_A` par thread ; répartition statique 1D sur `ic` | 2 barrières globales (après `pack_b` contre RAW + après `ic` contre WAR) | Supprime `pack_b` redondant ; impose des lectures inter-CCD du même `TEAM_B` et une deuxième barrière à 16 cœurs |
| `v12` (`omp_ic_jr`) | Identique à `v11` (`TEAM_B` unique partagé) | `PRIVATE_A` par thread ; repliement `(ic, jr)` en tâches 2D statiques | 2 barrières globales | Élimine les cœurs oisifs par manque ou reste de vagues 1D ; les threads franchissant une frontière `ic` répètent `pack_a` |
| `v13` (`omp_ccd`) | Chaque domaine CCD actif possède son `TEAM_B[g]` local ; seuls les $T_g$ cœurs du domaine empaquettent sa bande de colonnes | `PRIVATE_A` par thread ; répartition 2D `(ic, jr)` statique et indépendante dans la plage de panneaux du domaine | 2 barrières atomiques **intra-CCD** isolées sur `64 B` | Élimine le trafic `B_c` inter-CCD et les barrières chaudes sur toute la puce ; seul un déséquilibre `16:17` subsiste lorsque $P$ est impair |

Trois formules fermées suffisent à dériver quantitativement la dérive des paramètres entre monocœur et multicœur.

### 1. Taux d’utilisation des vagues 1D sur `ic` et contraction du bloc de lignes

Dans `v10` et `v11`, chaque pas `(jc, pc)` distribue statiquement $I = \lceil M / m_c \rceil$ macro-blocs de lignes aux $T$ cœurs. Si chaque bloc de lignes représente une unité de travail de durée comparable, exécuter $I$ unités exige au moins $\lceil I / T \rceil$ vagues, ce qui donne le **taux d’utilisation des vagues 1D** $\eta_{\text{wave}}$ :

$$
\eta_{\text{wave}}(M, m_c, T) = \frac{I}{T \left\lceil I / T \right\rceil}, \qquad I = \left\lceil \frac{M}{m_c} \right\rceil
$$

En injectant la hauteur optimale monocœur $m_c = 128$ (ou la valeur voisine $m_c = 120$ adaptée au micro-noyau `8×32`) pour $T = 16$ cœurs :

- À $M = 256$, $I = \lceil 256 / 120 \rceil = 3$ : seuls 3 cœurs calculent tandis que 13 cœurs attendent devant la barrière, soit $\eta_{\text{wave}} = 3 / 16 = \mathbf{18.75\%}$ ;
- À $M = 2048$, $I = \lceil 2048 / 120 \rceil = 18$ : la première vague occupe les 16 cœurs, puis la seconde n’emploie que 2 cœurs pendant que 14 restent bloqués, soit $\eta_{\text{wave}} = 18 / 32 = \mathbf{56.25\%}$ ; de plus, dans `v10`, chacun des 16 cœurs ayant reçu une tâche réempaquette intégralement `B_c` ;
- À l’inverse, en contractant le bloc de lignes jusqu’à $m_c = 16$ (soit 2 micro-blocs `8×32` de haut) : pour $M = 256$, $I = 16$ occupe exactement 1 vague pleine ($\eta_{\text{wave}} = 100\%$), et pour $M = 2048$, $I = 128$ occupe 8 vagues pleines ($\eta_{\text{wave}} = 100\%$).

C’est le premier moteur qui impose de ramener $m_c$ d’une centaine de lignes en monocœur à quelques dizaines de lignes, voire `16` lignes, en multicœur.

<details>
<summary>Précisions : pourquoi v11, qui ramène jusqu’à 16 empaquetages redondants à 1 empaquetage coopératif, est plus lent que v10 sur petites matrices en bi-CCD</summary>

Faire empaqueter collectivement un unique `TEAM_B` par les 16 cœurs dans `v11` semble purement avantageux, mais ajoute deux coûts fixes cachés :

1. **Doublement des barrières en boucle chaude (RAW + WAR)** : dans `v10`, chaque thread écrit dans son propre `PRIVATE_B` et n’attend une barrière qu’en fin de boucle `ic`. Dans `v11`, il faut placer une première barrière globale aussitôt après `pack_b` (pour empêcher un thread rapide de lire des éléments de `B_c` non encore écrits par ses pairs, aléa lecture-après-écriture RAW), puis une seconde barrière globale après la boucle `ic` (pour empêcher un thread rapide d’écraser `B_c` au pas `pc` suivant pendant qu’un thread lent le lit encore, aléa écriture-après-lecture WAR).
2. **Accès mémoire inter-pucelets sur bi-CCD** : bien que la machine se présente au système d’exploitation comme un unique nœud NUMA, toute ligne de cache de l’unique `TEAM_B` écrite par un CCD puis lue par les cœurs de l’autre CCD traverse l’interconnexion inter-CCD avec son trafic de cohérence. Sur petites matrices (`N=384, 768`), chaque pas `(jc, pc)` dure quelques dizaines de microsecondes seulement : la latence de deux barrières inter-CCD à 16 cœurs ajoutée aux lectures distantes de `TEAM_B` dépasse le temps de `pack_b` économisé. Le gain net ne redevient positif qu’à partir de $N \ge 1023$, lorsque chaque panneau `B_c` est réutilisé par plus d’une centaine de blocs de lignes.

</details>

### 2. Double comptage des appels et octets de `pack_a` redondants sous repliement 2D `(ic, jr)`

Pour supprimer les cœurs oisifs du parallélisme 1D sur `ic`, l’évolution naturelle dans `v12` (`omp_ic_jr`) consiste à aplatir les $I$ macro-blocs de lignes et les $J$ micro-panneaux de colonnes via `#pragma omp for collapse(2) schedule(static)` en $I \cdot J$ sous-tâches 2D, découpées lexicographiquement (`ic` externe, `jr` interne) en plages contiguës $[a_t, b_t)$ par thread. Ainsi, même lorsque $I = 3$, multiplier par $J = 8$ produit 24 tâches et occupe les 16 cœurs.

Mais ce découpage cache un couplage coûteux : comme `PRIVATE_A` reste privé à chaque thread, **dès que la plage $[a_t, b_t)$ d’un thread $t$ touche ne serait-ce qu’un seul micro-panneau `jr` d’un bloc de lignes $i$, ce thread doit réempaqueter tout le bloc de lignes $i$ via `pack_a`**. Pour toute plage non vide $[a_t, b_t)$, le nombre de blocs de lignes distincts $D_t$ couverts par le thread $t$ et le nombre total d’appels à `pack_a` sur le pas `(jc, pc)` valent :

$$
D_t = \left\lfloor \frac{b_t - 1}{J} \right\rfloor - \left\lfloor \frac{a_t}{J} \right\rfloor + 1, \qquad C_{\text{pack\_a}}^{(jc, pc)} = \sum_{t:\, a_t < b_t} D_t = I + B_{\text{split}}
$$

où $B_{\text{split}} \in [0, T - 1]$ désigne le nombre de coupures qui tombent à l’intérieur d’un bloc de lignes ($a_t \bmod J \neq 0$) et le scindent entre plusieurs threads. Comme le dernier bloc résiduel possède une hauteur utile $r_i = \min(M - i m_c, m_c)$ parfois inférieure à $m_c$, l’évaluation exacte de la bande passante perdue s’exprime par le **facteur d’amplification des octets lus dans la matrice source `A`** $\alpha_{\text{bytes}}^{(jc, pc)}$, pondéré par les hauteurs réelles :

$$
\alpha_{\text{bytes}}^{(jc, pc)} = \frac{1}{M} \sum_{t:\, a_t < b_t}\ \sum_{i = \lfloor a_t / J \rfloor}^{\lfloor (b_t - 1) / J \rfloor} r_i
$$

Appliquons ces deux mesures sur `M=N=256, MR=8, NR=32, NC=512, T=16` pour comparer deux hauteurs de blocs de lignes :

- **Grand bloc de lignes monocœur `MC=120`** : $I = 3$ (hauteurs utiles $r_0 = 120, r_1 = 120, r_2 = 16$), $J = 256 / 32 = 8$, soit $3 \times 8 = 24$ tâches. Selon la répartition statique de `libgomp` (GCC), les 8 premiers threads reçoivent 2 tâches et les 8 suivants 1 tâche. Les trois blocs $i = 0, 1, 2$ sont alors touchés respectivement par **4, 4 et 8 threads** (les tâches `0..7` et `8..15` couvrent chacune 4 threads à deux tâches, et `16..23` couvrent 8 threads à une colonne chacun). Les appels à `pack_a` passent de 3 idéalement à $4 + 4 + 8 = 16$ (**amplification d’appels $5.33\times$**), et le nombre de lignes lues dans `A` atteint $4 \times 120 + 4 \times 120 + 8 \times 16 = 1088$ lignes, soit **$4.25\times$** les 256 lignes de la matrice d’origine.
- **Contraction vers un bloc fin `MC=16`** : toujours pour `N=256`, $I = 16, J = 8$ donne 128 tâches ; chaque thread reçoit exactement une bande entière $a_t = 8t$ à $8t + 8$ ($a_t \bmod 8 = 0$). Le nombre de coupures internes tombe à $B_{\text{split}} = 0$, ramenant **à la fois l’amplification d’appels et l’amplification d’octets exactement à $1.00\times$**.

Même lorsque le repliement 2D supprime les cœurs oisifs par vagues, le modèle explique pourquoi l’optimum multicœur reste ancré vers les petits blocs de lignes.

![Comparaison couplée sur 16 cœurs entre cœurs oisifs en vagues 1D et pack_a redondant aux frontières en repliement 2D (exemple M=N=256, NR=32) : à gauche en parallélisme 1D par lignes avec MC=120, seules 3 tranches sont découpées et 13 cœurs attendent à la barrière (utilisation de vague 18.75% à N=256, moyenne géométrique sur 5 tailles à 16T inférieure de 57.69% à MC=16) ; au centre le repliement 2D répartit bien 24 cases sur 16 cœurs, mais les threads partageant un bloc de lignes sur plusieurs colonnes réempaquettent chacun tout leur A_c privé, amplifiant les appels pack_a de 5.33x et les octets lus de 4.25x ; à droite la contraction à MC=16 attribue des bandes de lignes complètes à chaque cœur, avec 100% d’utilisation et une amplification de 1.00x](res/cpu-gemm-modern/gemm-mt-wave-packa-amplification-fr.svg)

### 3. Décomposition par domaines de colonnes bi-CCD et asymétrie des panneaux impairs

Pour supprimer le partage inter-pucelets d’un unique `TEAM_B` et les deux barrières globales à 16 cœurs de `v11 / v12`, `v13` (`omp_ccd`) relève à l’entrée de la région parallèle le numéro de cœur physique de chaque thread et regroupe les $T$ threads en $G$ domaines L3 compacts (effectifs cumulés $C_0 = 0, C_{g+1} = C_g + T_g$). L’ensemble des $P = \lceil N / n_r \rceil$ micro-panneaux de colonnes est alors découpé statiquement en intervalles disjoints $[p_g, p_{g+1})$ proportionnels à la part de cœurs de chaque domaine :

$$
p_g = \left\lfloor \frac{P \cdot C_g}{T} \right\rfloor, \qquad \text{col\_begin}_g = \min(N,\, p_g n_r), \qquad \text{col\_end}_g = \min(N,\, p_{g+1} n_r)
$$

Après ce partitionnement, les deux CCD travaillent de façon découplée sur les colonnes pendant tout le produit matriciel : le thread pilote de `CCD 0` n’alloue `TEAM_B[0]` que pour la largeur de son domaine, ses 8 cœurs empaquettent et lisent localement dans leur propre L3 de `32 MiB` et se synchronisent uniquement via une barrière atomique C11 à inversion de sens (sense-reversing barrier) alignée sur `64 B`. `CCD 1` s’exécute de même dans sa seconde tranche de `32 MiB` L3, sans tampon `B_c` partagé, sans chevauchement d’écriture dans $C$ entre CCD et sans aucune barrière sur toute la puce dans la boucle de calcul.

La partie entière par défaut $\lfloor P \cdot C_g / T \rfloor$ laisse toutefois subsister une asymétrie prévisible à la frontière. Prenons la taille non divisible `N=1025` avec `NR=32` et répartition symétrique sur deux CCD ($G=2, T_0 = T_1 = 8$) :

- La matrice compte $P = \lceil 1025 / 32 \rceil = \mathbf{33}$ micro-panneaux de colonnes (nombre impair), avec une coupure en $p_1 = \lfloor 33 \times 8 / 16 \rfloor = 16$ ;
- `CCD 0` reçoit `16` micro-panneaux (`512` colonnes), tandis que `CCD 1` en reçoit `17` (`513` colonnes, dont le 33e panneau qui ne contient qu’une seule colonne utile complétée par 31 zéros, mais exécute tout de même `pack_b` et le micro-noyau masqué à deux vecteurs).

Le temps mur de l’appel est dicté par le domaine le plus lent (`CCD 1`, 17 panneaux). En supposant un coût identique par micro-panneau, la perte purement arithmétique liée au domaine lent vaut $\frac{33}{2 \times 17} - 1 = -2.94\%$. Les essais ci-dessous capturent directement cet effet de parité à `N=1025`, avant que `v15` ne le supprime en coupant le panneau frontière selon les lignes.

<details>
<summary>Précisions : comment une barrière atomique C11 à inversion de sens évite l’interblocage entre vagues au sein d’un seul CCD</summary>

La directive OpenMP standard `#pragma omp barrier` synchronise obligatoirement l’ensemble des 16 threads de la région parallèle et ne sait pas faire attendre uniquement les 8 threads d’un même CCD. `v13` associe donc à chaque domaine de cache actif une structure `struct ccd_group_state` alignée sur une ligne de cache de `64 B`, contenant l’effectif `size` du domaine et deux entiers atomiques : le compteur décroissant `count` (initialisé à `size`) et le bit de polarité de phase `sense` (initialisé à `0`).

Libérer les threads dès qu’un simple décompteur atteint zéro exposerait à une condition de course de réentrée : si le dernier arrivé remet `count` à `size` et qu’un thread rapide atteint aussitôt la barrière suivante pour décrémenter `count`, un thread lent qui n’a pas encore quitté la boucle d’attente précédente peut manquer le passage à zéro et rester bloqué indéfiniment. Avec une barrière à inversion de sens, chaque thread inverse d’abord sa polarité locale attendue `my_sense = !*local_sense`. Si `atomic_fetch_sub(&g->count, 1) == 1` (dernier thread arrivé dans le domaine), il réinitialise `g->count` à `g->size`, puis bascule `g->sense` vers `my_sense` avec `memory_order_release` pour réveiller simultanément les autres threads du domaine ; les $T_g - 1$ threads arrivés plus tôt exécutent `pause` tant que `atomic_load_explicit(&g->sense, memory_order_acquire) != my_sense`. La polarité cible alterne strictement d’une barrière à la suivante, ce qui supprime toute réentrée inter-tours et confine tout le trafic atomique au L3 local d’un seul CCD (et retourne sans attente lorsque `size <= 1`).

</details>

## Validation expérimentale multicœur statique et dérive des paramètres entre topologies (`v10` → `v13`)

Pour ne pas brider les algorithmes multicœurs avec les anciens paramètres monocœurs, nous avons mené une recherche de paramètres indépendante en plusieurs phases sur `v10` à `v13` sous trois topologies (`8T (8+0)`, `8T (4+4)` et `16T (8+8)`), soit 248 configurations compilées et 2528 exécutions de recherche : la phase M-A explore la forme de micro-noyau et `KC` sur cinq tailles `{256, 512, 1024, 2048, 3072}`, la phase M-B balaie une grille 2D `7×6` de `MC × NC`, la phase M-C règle les distances de préchargement (`prefetch`) du micro-noyau et de l’empaquetage, la phase M-D fige le meilleur candidat sur 8 passes indépendantes en ordre direct et inverse, et la validation finale mesure des intervalles de confiance appariés `ABBA` sur 12 processus pour **7 tailles tenues hors recherche (holdout)** `{384, 768, 1023, 1025, 1536, 2560, 3840}`.

### 1. Contraction du bloc de lignes et croisement topologique mono/bi-CCD : `v10` → `v11`

L’expérience appariée monothread à paramètres identiques `step10_1t` vérifie d’abord le bruit de base du cadre parallèle : en exécutant `v10` à `1T` avec exactement les mêmes paramètres que `v8` monocœur, l’écart sur les 7 tailles hors recherche reste compris entre `-0.20%` et `-0.05%`, tous les intervalles de confiance à 95% tenant dans la bande d’équivalence `±1.0%`. La région parallèle OpenMP persistante et les tampons `mmap` locaux aux threads n’introduisent donc aucun surcoût matériel notable.

Dès le passage à 16 cœurs (`16T, 8+8`), l’optimum bascule nettement du profil monocœur `v8` (`4×32 / MC=128, NC=2048, KC=768`) vers **`8×32 / MC=16, NC=1024..1536, KC=256`** :

![Migration de MC des grands blocs monocœur vers la granularité fine sur 16 cœurs bi-CCD : à gauche, courbes de décroissance de v10, v12 et v13 à NC=1536 fixe lorsque MC augmente ; à droite, surface de réponse MC x NC de v13 à 16T et plateau à >= 99% du pic](res/cpu-gemm-modern/data-mt-mc-drift-fr.svg)

En rapprochant le panneau de gauche ci-dessus et le graphique des tests appariés `ABBA` ci-dessous, les deux premières étapes confirment les deux prédictions théoriques :

- **Effondrement du débit avec un grand `MC` sur 16 cœurs** : dans le lot M-A à `8×32, NC=512, KC=256` fixés, `v10@16T` obtient une moyenne géométrique sur 5 tailles de `933.65 GFLOPS` à `MC=16` ; en remontant `MC` vers la valeur monocœur `120`, cette moyenne chute à `395.06 GFLOPS` (**`-57.69%`**, dont `N=256` passant de `797.0` à `142.7 GFLOPS` avec 13 cœurs oisifs). À `NC=1536` fixé (panneau gauche ci-dessus), la courbe M-B de `v10` (orange) reproduit cette même pente abrupte de `MC=16` (`933.3`) jusqu’à `MC=192` (`325.7`).
- **Croisement topologique mono/bi-CCD pour `TEAM_B` partagé (tirets bruns contre trait plein orange ci-dessous)** : au sein d’un seul CCD `8T (8+0)` (tirets bruns), les 8 cœurs partagent la même tranche de `32 MiB` L3 ; supprimer 7 `pack_b` redondants accélère systématiquement `v11` sur les 7 tailles hors recherche de **`+3.67%` à `+9.69%`**. Mais en passant à `16T (8+8)` sur deux CCD (trait plein orange), les nouvelles barrières globales et les lectures inter-CCD de `TEAM_B` pénalisent `v11` face au tampon privé de `v10` sur `N=384` (**`-13.88%`**) et `N=768` (**`-5.42%`**), le gain net ne redevenant positif (**`+1.27%` à `+11.51%`**) qu’à partir de `N ≥ 1023`, lorsque la réutilisation amortit le coût inter-pucelets.

![Tests appariés ABBA sur 12 processus et jeu hors recherche multicœur : croisement mono/bi-CCD de v10 à v11, correction des tailles à reste de vagues par v12, et progression généralisée de v13 par domaine bi-CCD avec chute impaire à N=1025](res/cpu-gemm-modern/data-mt-paired-abba-fr.svg)

### 2. Repliement 2D contre les creux de vagues et franchissement des `1122 GFLOPS` par domaine bi-CCD : `v12` → `v13`

En suivant les courbes bleue (`v11 → v12`) et verte (`v12 → v13`) sur la figure appariée précédente puis les courbes complètes ci-dessous, on observe l’élimination successive des derniers goulots :

- **`v12` supprime les cœurs oisifs des restes de vagues par repliement 2D (courbe bleue)** : aux tailles dont le nombre de blocs de lignes est multiple de 16 ($I \bmod 16 = 0$, soit `768, 1536, 2560, 3840`), `v12` reste statistiquement équivalent à `v11` dans `±0.4%`. Dès que les vagues laissent un reste, comme à `N=384` ($I=24$ à `MC=16`, soit 1.5 vague sur 16 cœurs) et à la borne impaire `N=1025` ($I=65$, 4 vagues pleines plus 1 bloc laissant 15 cœurs en attente), le découpage 2D `(ic, jr)` produit aussitôt des gains de **`+19.19%`** et **`+19.65%`** sur 16 cœurs (et `+10.46%` sur `N=1025` en mono-CCD `8+0`). Par ailleurs, conformément à la formule d’amplification de `pack_a`, même sans cœurs oisifs, `v12@16T` en M-A avec `MC=16` (`868.50 GFLOPS`) demeure **`+19.54%`** plus rapide qu’avec `MC=120` (`726.55 GFLOPS`).
- **`v13` atteint `1122 GFLOPS` par décomposition de colonnes bi-CCD (courbe verte et trait plein vert ci-dessous)** : sur un seul CCD `8T (8+0)` à paramètres égaux (`stepctrl_v13_8p0_same`, $G=1$), `v13` et `v12` ne diffèrent que de `-0.08%` à `+0.27%` sur `N=768..3840`, confirmant que l’échantillonnage de topologie et la barrière atomique intra-domaine n’ajoutent presque aucun surcoût. En bi-CCD `16T (8+8)` et **à tuilage rigoureusement identique** `8×32 / 16×1536×256`, `v13` confine `TEAM_B` et les barrières de boucle chaude dans chaque CCD : la moyenne géométrique sur 5 tailles bondit de `880.64` (`v12`) à **`1003.14 GFLOPS` (`+13.91%`)**, avec des gains de **`+25.54%`** à `N=384` et **`+14.25%`** à `N=768`, effaçant la perte de `v11` aux petites et moyennes tailles.

![Tendances de passage à l’échelle de v10 à v13 et des deux références OpenBLAS multithread sur 16 cœurs à 2.401 GHz (à gauche), et comparaison des points voisins en inter-domaines et sur panneau terminal impair (à droite)](res/cpu-gemm-modern/trend-mt-v10-v13-fr.svg)

Sur la courbe de mise à l’échelle (ci-dessus à gauche), `v13` culmine à `16T` et `N=2048` à **`1122.47 GFLOPS`** (`15.31 ms` par appel), soit un facteur d’accélération à taille de problème constante de **`15.31×`** face au meilleur monocœur `v8` (`73.29 GFLOPS`, efficacité parallèle de **`95.7%`** et **`91.3%`** du pic théorique à `2.401 GHz` de `1229.31 GFLOPS`). Face aux noyaux assembleur multithread, `v13` devance largement les deux variantes OpenBLAS pour `N=128..1024` (`752.1` contre `328.7 GFLOPS` à `N=256`, soit `2.29×`), reste statistiquement équivalent au meilleur `openblas_zen` à `N=2048` (`1122.47 vs 1122.04`) ainsi qu’aux points hors recherche `N=1536, 2560`, et ne cède que `1.85%–2.95%` aux très grandes tailles `N=3072, 3840, 4096`. Un contrôle interne sur 4 processus (`stepctrl_v13_asm`, forme `12×32 / 12×1536×256`) remplaçant le micro-noyau intrinsics C par un micro-noyau assembleur pur ne montre sur 16 cœurs qu’un écart ponctuel de `+0.12%` à `+0.78%` sur les 7 tailles hors recherche (`1023, 1025` équivalents, les 5 autres chevauchant la borne `+1.0%`), confirmant que le micro-noyau C muni d’une barrière de compilation sans instruction machine supplémentaire reste proche de l’assembleur en multicœur.

Le panneau interactif ci-dessous rassemble les courbes de débit et de fraction du pic de `v10` à `v13` sur les quatre topologies (`16T 8+8`, `8T 8+0`, `8T 4+4`, `4T 4+0`), 9 lots d’intervalles appariés `ABBA`, les 10 cartes de chaleur `MC × NC` et l’efficacité de montée en charge :

![Panneau interactif des performances multicœurs statiques de v10 à v13 à 2.401 GHz : courbes inter-topologies, tests appariés ABBA, cartes de chaleur bi-CCD et efficacité de mise à l’échelle](res/cpu-gemm-modern/wave3-multicore-static-fr.html)

Le tableau suivant récapitule les débits médians mesurés (en GFLOPS) sur 10 tailles standard en `16T (8+8)` bi-CCD et `8T (8+0)` mono-CCD (bas du tableau) :

| Version et configuration verrouillée | N=64 | N=128 | N=256 | N=512 | N=1023 | N=1024 | N=1025 | N=2048 | N=3072 | N=4096 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v8` (`1T` référence monocœur, `4×32 / 128×2048×768`) | 57.15 | 65.00 | 69.25 | 71.94 | 72.67 | 73.05 | 70.44 | 73.29 | 72.87 | 72.82 |
| `v10` (`16T`, `8×32 / 16×1024×256`) | 73.57 | 298.96 | 798.28 | 925.32 | 985.12 | 1005.12 | 763.51 | 978.82 | 986.56 | 1013.55 |
| `v11` (`16T`, `8×32 / 16×1536×256`) | 64.49 | 280.67 | 506.29 | 877.47 | 996.36 | 1013.12 | 788.89 | 1076.43 | 1095.53 | 1098.58 |
| `v12` (`16T`, `8×32 / 16×1536×256`) | 72.77 | 240.97 | 496.87 | 877.42 | 999.08 | 1013.58 | 946.15 | 1077.13 | 1096.37 | 1098.83 |
| `v13` (`16T` bi-CCD, `8×32 / 16×1536×256`) | 51.00 | 279.89 | 752.12 | 1009.97 | 1051.56 | 1071.25 | 921.97 | **1122.47** | 1114.71 | 1102.15 |
| `openblas` (`16T`, `Cooperlake` AVX-512 par défaut) | 73.15 | 85.66 | 328.68 | 773.48 | 910.62 | 976.19 | 940.38 | 1065.47 | 1095.30 | 1064.05 |
| `openblas_zen` (`16T`, assembleur `Zen` AVX2) | 49.55 | 82.74 | 316.53 | 781.04 | 945.76 | 1034.56 | 991.41 | 1122.04 | **1138.13** | **1135.65** |
| `v13` (`8T 8+0` mono-CCD, `8×32 / 16×1536×256`) | 80.83 | 290.70 | 479.13 | 545.73 | 558.53 | 565.17 | 527.20 | 561.54 | 563.99 | 559.47 |
| `v13` (`8T 4+4` bi-CCD, `8×32 / 16×1536×256`) | 70.51 | 261.55 | 468.42 | 531.62 | 535.44 | 548.10 | 475.89 | 566.24 | 563.56 | 557.45 |

### 3. Limites de la grille existante et blocages structurels des macros statiques

Deux limites méthodologiques méritent d’être explicitées à la lecture de ces mesures, car elles exposent directement les faiblesses de la compilation statique par macros :

<details>
<summary>Afficher : bornes pré-contraintes de la grille multicœur M-A/M-B et distinction des deux bases de référence sur la chute à N=1025</summary>

- **Bornes de la grille multicœur existante** : le réservoir M-A ne couvrait que `{8×32, 10×32, 12×32, 16×16} × KC ∈ {128, 160, 256}`, sans inclure la forme monocœur `4×32` ni `KC > 256` (le meilleur point `KC=256` se situait justement à la borne supérieure). L’axe `MC` de la phase M-B démarrait à `2·MR = 16` (`{16, 32, 48, 64, 96, 128, 192}`) sans descendre jusqu’à `MC = 1·MR = 8`. L’énoncé strictement étayé est donc que, sur la grille `[16, 192]`, le bloc de lignes optimal converge vers la borne basse `16–32` (la campagne `exp15` ci-dessous ajoute des sondes sur `4×32`, `MC=8` et `KC=384, 512` pour fermer cette borne).
- **Distinction des métriques sur le `-2.54%` à `N=1025`** : la valeur calculée plus haut $\frac{33}{2 \times 17} - 1 = -2.94\%$ mesure la perte purement arithmétique d’un domaine lent `16:17` par rapport à un partage idéal `16.5:16.5` au sein du même algorithme `v13`. En revanche, le **`-2.54%`** relevé sur la courbe verte du test apparié à `N=1025` (`-5.48%` en `8T 4+4`) compare `v13` à un autre algorithme, `v12` (ce qui mêle l’efficacité particulière du 33e panneau `p=32` à une seule colonne masquée et la référence inter-pucelets `B_c` de `v12`). Dans les deux lectures, l’incapacité du découpage par panneaux entiers à partager un nombre impair de panneaux constitue la cause structurelle du décrochage de `v13` sous `v12` à `N=1025`, ce que confirmera le découpage par lignes du panneau frontière dans `v15`.

</details>

En plaçant `v8` monocœur et `v13` sur 16 cœurs côte à côte, deux verrous rigides des macros de compilation apparaissent nettement :

1. **Contraintes opposées sur une même machine selon les threads et la taille** : un cœur seul demande `4×32 / MC=128, KC=768` pour amortir profondément les accès, les matrices moyennes et grandes sur 16 cœurs demandent `8×32 / MC=16, KC=256` pour équilibrer les vagues sans réempaquetage redondant, et à `N=64` l’éveil des 16 cœurs plus l’empaquetage fait chuter le débit à `51.00 GFLOPS` (en dessous de `v8` monocœur à `57.15 GFLOPS` et d’`openblas` monothread sans empaquetage à `73.24 GFLOPS`). Une macro figée à la compilation ne peut pas couvrir simultanément `N=64` et `N=4096`, ni `1T` et `16T`.
2. **Coût intenable de la recherche exhaustive hors ligne** : calibrer ces quelques versions sur une seule machine a déjà exigé des milliers de compilations et d’exécutions. Déployer le binaire sur un processeur doté d’autres tailles de caches, d’un autre nombre de cœurs ou d’un jeu d’instructions différent ne peut pas imposer sept heures de balayage de grille à l’utilisateur.

La solution s’impose : **traduire directement les équations analytiques précédentes en C, détecter au démarrage le jeu d’instructions, les caches et la topologie CCD du CPU hôte, résoudre le tuilage en quelques microsecondes et générer en mémoire à la volée (JIT) les micro-noyaux en code machine adaptés**.

## De la recherche hors ligne à la détection matérielle, au solveur et au JIT en C11 pur (`v14` → `v15`)

À l’évocation de la génération de code JIT (Just-In-Time), on pense d’abord à des bibliothèques C++ lourdes de dizaines de milliers de lignes comme LLVM, `asmjit` ou `Xbyak`. Pourtant, les instructions requises pour un micro-noyau GEMM sont très régulières : une douzaine de formes au total (quelques opérations de comptage sur registres généraux, mise à zéro vectorielle, chargements/écritures vectoriels, diffusion d’un scalaire et FMA). Dans `src/jit_solver.c` et `src/jit_x86.c`, sans aucune bibliothèque tierce, environ 2200 lignes de C11 standard suffisent pour bâtir un pipeline complet : **détection matérielle → résolution analytique avec micro-étalonnage → émetteur de code machine sécurisé `W^X`**.

![Architecture de détection matérielle, résolution analytique et émission JIT W^X en C11 pur : phase 1 hôte sans VEX détectant CPUID/XGETBV et topologie caches/CCD ; phase 2 solveur analytique et micro-étalonnage ABBA à l’échauffement sur tampon mmap anonyme ; phase 3 génération machine suivie de mprotect en table exécutable seule et aiguillage vers SUP direct ou boucle packée à 5 niveaux](res/cpu-gemm-modern/gemm-jit-runtime-pipeline-fr.svg)

Détaillons les trois étages de la figure ci-dessus pour voir comment concilier portabilité binaire entre générations de CPU et efficacité au niveau du micro-noyau.

### 1. Hôte sans `VEX/EVEX` et détection matérielle / topologique

Compiler un même fichier `.c` avec `-march=native` ou `-mavx512f` expose le compilateur à émettre des instructions `EVEX` ou `BMI2` jusque dans le prologue de `main()`, lors de l’initialisation d’une structure ou de la mise à zéro d’un tampon : le programme plante par `SIGILL` sur une machine AVX2 avant même d’atteindre la fonction de détection CPU.

C’est pourquoi le `CMakeLists.txt` impose strictement `-march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma -mno-avx512f` aux 13 unités de compilation de l’hôte et des modules partagés (`jit_*.c`, `v14`–`v18`, `workspace.c`, `registry.c`, ainsi que les harnais de mesure et de validation). Une inspection octet par octet des 13 fichiers objets par `objdump -dr` vérifie que le nombre d’instructions `VEX / EVEX / BMI2` en dehors des fonctions marquées `target` (appelées uniquement après double contrôle `CPUID + XGETBV`) est exactement égal à **0**. Une fois démarré en x86-64 pur, le programme exécute trois vérifications :

1. **Double contrôle du jeu d’instructions et du contexte OS (`CPUID + XGETBV`)** : la prise en charge matérielle d’AVX-512 ne garantit pas que le noyau du système d’exploitation sauvegarde les registres `ZMM` et les masques lors des changements de contexte. `jit_detect_hw` lit d’abord `CPUID` Leaf `1` pour vérifier les bits `OSXSAVE`, `AVX` et `FMA`, puis exécute l’instruction non privilégiée `xgetbv(0)` sur le registre de contrôle étendu `XCR0` : AVX2 n’est autorisé que si le masque bas `0x6` (`XMM + YMM`) est actif, et AVX-512 n’est autorisé que si le masque `0xE6` (`opmask k0–k7`, `ZMM_Hi256` et `Hi16_ZMM`) est complet avec le bit `AVX512F` de `CPUID` Leaf `7` à `1`.
2. **Détection de la géométrie des caches sans allocation sur le tas** : le moteur interroge en priorité `CPUID` Leaf `0x04` (Intel) et `0x8000001D` (feuille étendue AMD) pour lire directement depuis les registres la capacité, l’associativité et la taille de ligne de L1d, L2 et d’un domaine L3. En environnement virtualisé masquant ces feuilles, il lit `/sys/devices/system/cpu/cpu0/cache/index*` via les appels système bruts `open / read / close` (sans jamais appeler `fopen` ni `malloc`, afin de ne pas perturber l’allocateur glibc ni le contrat d’alignement `+64 B` intra-page appliqué aux matrices de moins de `128 KiB`).
3. **Identification des cœurs physiques et regroupement par CCD actif** : `jit_get_topology` lit `physical_package_id`, `core_id` et `cache/index3/id` dans `sysfs` pour distinguer les cœurs physiques des threads SMT partageant les mêmes unités FMA, et à l’entrée d’une région parallèle associe `sched_getcpu()` pour compacter les threads actifs en un tableau de domaines L3/CCD (`16` cœurs physiques et `2` domaines L3 de `32 MiB` détectés automatiquement sur notre station).

<details>
<summary>Précisions : pourquoi CPUID seul ne suffit pas et pourquoi XGETBV doit lire XCR0</summary>

L’instruction `CPUID` indique uniquement les unités présentes dans le silicium à la sortie d’usine, pas si le noyau du système d’exploitation ou l’hyperviseur a activé la sauvegarde de ces registres étendus lors des commutations de contexte. AVX-512 ajoute par exemple `1.5 KiB` d’état par thread (`k0–k7`, les 256 bits hauts de `zmm0–zmm15` et les nouveaux `zmm16–zmm31`). Si le système désactive les bits correspondants de `XSAVE` au démarrage (noyau de conteneur minimaliste ou ancien hyperviseur), toute instruction `EVEX` exécutée en mode utilisateur déclenche aussitôt une faute `#UD` (`SIGILL`).

La détection x86 fiable procède donc en deux temps : ① contrôler `CPUID.(EAX=1):ECX.OSXSAVE[bit 27]` pour vérifier que le noyau active `XSAVE/XGETBV` ; ② exécuter `xgetbv(0)` pour lire `XCR0` et vérifier les bits 1–2 (`XMM + YMM`, masque `0x6`) pour AVX2 ou l’ensemble avec les bits 5–7 (`opmask + ZMM_Hi256 + Hi16_ZMM`, masque `0xE6`) pour AVX-512 avant d’émettre le code machine correspondant.

</details>

### 2. Solveur analytique codé en C et micro-étalonnage à l’initialisation `pthread_once`

Une fois obtenu le tuple matériel `(has_avx512f, L1d, L2, L3, physical_cores, num_domains)`, `jit_solver.c` traduit en C les équations établies dans la première partie et au chapitre précédent :

- **Génération analytique à deux régimes (monocœur et multicœur)** : lorsque le L2 privé satisfait $S_{L2} \ge 512\text{ KiB}$ ($S_{L2}$ et $S_{L3}$ désignant les capacités du L2 privé par cœur et d’un domaine L3 partagé) et qu’AVX-512 est actif, le solveur monocœur génère les candidats profonds à exécution en deux temps (`4/6/8/12×32`, avec $m_c \approx 128$ fixé, puis $4(m_c + n_r)k_c \approx 0.43 S_{L2}$ et $4 k_c n_c \approx 0.20 S_{L3}$ borné à `2048`, menant à `126×2048×768` ou `128×2048×768` ; si $S_{L2} < 512\text{ KiB}$, il revient à la formule classique ancrée sur L1d). En AVX2 pur, il bascule sur `6×16` sans débordement de registres et produit `126×2048×768`. En régime multicœur (`make_mt_candidate`), la contraction du bloc de lignes à $m_c \le 4 m_r \le 32$ maintient l’empreinte privée $|A_c| + |B_r| = 4(32 + 32) \times 512 = 128\text{ KiB}$ à seulement `12.5%` d’un L2 de `1 MiB`, même en doublant la profondeur à $k_c = 512$. Sur une machine à grand L3, la règle simplifiée $k_c \approx \min(S_{L2}/2048,\ 0.10 S_{L3}/2048)$ (arrondie à `64`, bornée à `[96, 512]` avec repli si L3 est petit) et $|B_c| = 4 k_c n_c \le 0.10 S_{L3}$ (alignée sur $8 n_r$ et plafonnée à `1536`) conduit automatiquement à **`8×32 / NC=1536, KC=512`** en AVX-512 (et **`6×16 / NC=1536, KC=512`** en AVX2 pur), divisant par deux les passes d’accumulation sur $C$ et les changements de file face à l’ancienne borne statique `KC=256`.
- **Micro-étalonnage `AB..BA` en quelques millisecondes et garde-fou contre le bridage de fréquence** : lors de l’initialisation unique protégée par `pthread_once`, le solveur teste les 3 à 5 candidats analytiques retenus (dont un micro-noyau AVX2 `6×16` servant de référence) sur des tampons chauds alloués par `mmap` anonyme isolé, à raison de 3 paires `AB..BA` de taille `120×192×256` (multiple commun des `MR/NR` candidats pour éviter tout biais de bordure), le tout en quelques millisecondes. Sur un processeur Intel plus ancien subissant une forte chute de fréquence en AVX-512, le garde-fou retient automatiquement le code machine AVX2 s’il s’avère plus rapide ; sur notre Zen 4, il verrouille l’optimum AVX-512 puis libère les tampons temporaires. Une fois l’échauffement passé, tant que l’espace de travail par thread suffit aux dimensions demandées, les appels suivants réutilisent directement la table de code machine scellée et les tampons `mmap` anonymes existants sans recompilation JIT ni verrouillage.
- **Choix dynamique du bloc de lignes par appel `jit_choose_mt_blocking(M, N, K, T, G)`** : selon la hauteur $M$ et le nombre de threads, l’entrée estime les threads moyens par domaine $t_g = \lceil T / G \rceil$ (`8` en bi-CCD `16T`, `5` en `10T 8+2`) et choisit $m_c \in \{1, 2, 4\} \cdot m_r$ (`8–32` lignes) pour concilier remplissage des vagues et granularité de tâche, tout en conservant $(n_c, k_c)$ issus du budget L3/L2 du domaine.

### 3. Table de code en lecture seule `W^X`, désassemblage vérifié et chemin direct `SUP` pour petites matrices : `v14_jit_1t`

Par rapport aux intrinsics C avec barrières d’ordonnancement, les bibliothèques industrielles (`oneDNN`, `XNNPACK`, `BLIS`, `LIBXSMM`) génèrent leurs micro-noyaux en code machine à l’exécution. L’examen du générateur `src/jit_x86.c` et de son désassemblage montre trois avantages structurels :

1. **Sécurité mémoire stricte `W^X` (Write XOR Execute)** : `jit_arena_init` réserve d’abord une page mémoire par `mmap` anonyme en droits lecture/écriture seuls (`PROT_READ | PROT_WRITE`), y écrit séquentiellement tous les micro-noyaux, puis `jit_arena_seal` appelle `mprotect(base, cap, PROT_READ | PROT_EXEC)` pour retirer définitivement l’écriture et activer l’exécution. À aucun instant du processus il n’existe de page `RWX` simultanément modifiable et exécutable.
2. **Allocation déterministe des registres sans `SCHEDULE_FENCE`** : l’émetteur adresse directement les registres architecturaux : en AVX-512, `zmm0..zmm(2*mr-1)` (`zmm0..15` en `8×32`, jusqu’à `zmm0..23` en `12×32`) portent les accumulateurs, `zmm28, zmm29` préchargent les deux moitiés d’un vecteur $B$, et `zmm30, zmm31` alternent la diffusion des scalaires de $A$ entre lignes voisines (en AVX2 : `ymm0..11` pour les accumulateurs, `ymm12..13` pour $B$ et `ymm14` pour la diffusion de $A$). Le compilateur ne peut plus remonter les diffusions entre lignes ni provoquer de débordement de registres.
3. **Un micro-noyau sans branchement pour chaque hauteur exacte de `1` à `MR`** : dans `v8` statique, un résidu de `rows = 3` lignes oblige l’empaqueteur à compléter une 4e ligne à zéro pour `MR=4` et le micro-noyau à exécuter 4 lignes de FMA avant de filtrer par `if (r < rows)` à l’écriture. Ici, `jit_compile_ukernel_set` remplit d’un seul tenant dans `256 KiB` la table `uk.packed[rows][col_mode]` pour chaque `rows = 1..mr` et chacun des trois modes de queue de colonnes (pleine largeur `FULL`, queue $\le 16$ à un masque `TAIL_LO`, queue `17..31` gauche pleine et droite masquée `TAIL_HI`).

Voici le désassemblage brut par `objdump -D -b binary -m i386:x86-64` du micro-noyau `rows = 3, nr = 32` avec masque à droite produit en direct par `jit_x86.c` ; chaque instruction suit exactement la carte de registres ci-dessus :

```text
# Desassemblage reel du micro-noyau masque bord droit 3x32 genere a la volee par jit_x86.c (boucle principale 4x omise ; boucle de queue 1x a partir de 0x1c5 et ecriture masquee)
# zmm0..5 : exactement 3 lignes x 2 groupes d'accumulateurs | zmm28..29 : vecteurs B | zmm30..31 : diffusion alternee de A | k1 : masque colonne droite
 1c5: 62 61 7c 48 28 22       vmovaps (%rdx),%zmm28               # Lecture alignee B[p, 0..15]
 1cb: 62 61 7c 48 28 6a 01    vmovaps 0x40(%rdx),%zmm29           # Lecture alignee B[p, 16..31]
 1d2: 62 62 7d 48 18 36       vbroadcastss (%rsi),%zmm30          # Diffusion A[0, p] -> zmm30
 1d8: 62 92 0d 40 b8 c4       vfmadd231ps %zmm28,%zmm30,%zmm0     # Ligne 0, 16 colonnes gauche
 1de: 62 92 0d 40 b8 cd       vfmadd231ps %zmm29,%zmm30,%zmm1     # Ligne 0, 16 colonnes droite
 1e4: 62 62 7d 48 18 7e 01    vbroadcastss 0x4(%rsi),%zmm31       # Diffusion A[1, p] -> zmm31
 1eb: 62 92 05 40 b8 d4       vfmadd231ps %zmm28,%zmm31,%zmm2     # Ligne 1, 16 colonnes gauche
 1f1: 62 92 05 40 b8 dd       vfmadd231ps %zmm29,%zmm31,%zmm3     # Ligne 1, 16 colonnes droite
 1f7: 62 62 7d 48 18 76 02    vbroadcastss 0x8(%rsi),%zmm30       # Reutilisation de zmm30 pour diffuser A[2, p]
 1fe: 62 92 0d 40 b8 e4       vfmadd231ps %zmm28,%zmm30,%zmm4     # Ligne 2, 16 colonnes gauche
 204: 62 92 0d 40 b8 ed       vfmadd231ps %zmm29,%zmm30,%zmm5     # Ligne 2, 16 colonnes droite (sans ligne factice a zero)
 20a: 48 83 c6 0c             add    $0xc,%rsi                    # Avance compacte de A : 3x4 = 12 octets
 20e: 48 81 c2 80 00 00 00    add    $0x80,%rdx                   # Avance de B : 32x4 = 128 octets
 215: ff cf                   dec    %edi
 217: 0f 85 a8 ff ff ff       jne    0x1c5
 21d: 62 f1 7c 48 11 01       vmovups %zmm0,(%rcx)                # Ecriture directe dans C des 16 colonnes pleines de gauche
 223: 62 f1 7c 49 11 49 01    vmovups %zmm1,0x40(%rcx){%k1}       # Ecriture directe dans C des colonnes restantes de droite via le masque k1
 ...
 24a: c5 f8 77                vzeroupper
 24d: c3                      ret
```

Sur cette base, `v14` (`jit_1t`) élimine également l’inversion de performance sur petites matrices héritée de la première partie. À `N=64`, le chemin empaqueté à 5 boucles plafonnait à `57.48 GFLOPS` contre `73.33 GFLOPS` pour OpenBLAS par déséquilibre d’amortissement :

- L’empaquetage écrit $2 N^2$ flottants dans les tampons de `A` et `B` pour seulement $2 N^3$ opérations flottantes au total. À $N = 64$, les trois matrices réunies ne pèsent que `48 KiB` et tiennent entièrement dans le L2 privé de `1 MiB` (avec un pas entre lignes de `256 B`, soit 12 pages de `4 KiB`, très en deçà des 72 entrées du L1 DTLB) : la mise en contiguïté n’apporte donc **aucun** gain, mais ajoute $2 N^2$ lectures-écritures et le surcoût des boucles externes.
- `src/v14_jit_1t.c` applique donc dans l’ordre trois stratégies dédiées aux petites tailles et aux matrices élancées : ① **chemin rapide sans empaquetage `SUP` (Small/Skinny Unpacked)** : `jit_x86.c` génère aussi `uk.sup[1..6][col_mode]` (parcourant par pas fixe `sup_mr = 6`), qui prend les enjambées génériques `lda_bytes` et `ldb_bytes` pour exécuter directement le produit extérieur déroulé 4 fois sur les matrices $A$ et $B$ d’origine. Dès que l’épilogue est standard (`alpha=1, beta ∈ {0, 1}` sans `bias/ReLU`), que `sup_max_n > 0`, que `lda` n’a pas de conflit d’ensembles à `4 KiB` et qu’une des trois conditions est remplie (« les trois dimensions ne dépassent pas $N_{\text{sup}} = 128$ », « hauteur très mince $M \le 6$ » ou « largeur étroite $N \le n_r$ »), `v14` exécute `SUP` sur place et retourne immédiatement ; ② **micro-blocs équilibrés pour `M ∈ {7, 8}` sur chemin empaqueté AVX2** : hors `SUP` et sous AVX2 (`mr = 6` par défaut), si `MC` n’est pas verrouillé de force et que $M \in \{7, 8\}$, `v14` bascule le micro-bloc à `mr = 4` (découpant `M=7` en `4+3` et `M=8` en `4+4` au lieu de gaspiller les accumulateurs sur une queue `6+1` ou `6+2`) ; ③ **sous-tuilage L2 secondaire pour $N$ très large sur chemin empaqueté** : hors verrouillage manuel de `MC`, face à une matrice élancée tenant en un seul macro-bloc de lignes mais très large en colonnes ($M \le m_c$ et $N > 8 n_r$, par ex. `8×2048×256` ou `16×4096×512`), `v14` inverse les boucles en **`pc` externe ($k_{c,\text{eff}} \le 256$) et sous-bande de colonnes `jc = 8 \cdot n_r` interne**, afin que chaque tranche de $A_c$ ne soit empaquetée qu’une fois tout en balayant la bande de $B$ en L1d/L2.

<details>
<summary>Précisions : cycle de vie mémoire W^X et aiguillage sans branchement via la table de fonctions JIT</summary>

- **Pourquoi appliquer strictement `W^X` (Write XOR Execute)** : d’anciens exemples de JIT allouent directement une plage `PROT_READ | PROT_WRITE | PROT_EXEC` (`RWX`) ; tout débordement de tampon ailleurs dans le processus permet alors d’injecter et d’exécuter du code arbitraire, et les politiques Linux récentes (comme SELinux `execmem`) bloquent ces mappings. `jit_x86.c` écrit donc tout le code machine dans une zone `PROT_READ | PROT_WRITE` lors du `pthread_once`, aligne chaque point d’entrée sur `64 B` en comblant les intervalles par `0xCC` (`int3`), puis gèle la zone en `PROT_READ | PROT_EXEC` par un unique `mprotect` ; toute écriture ultérieure y déclenche immédiatement une faute de segmentation.
- **Élimination des branchements internes par table 2D de pointeurs de fonctions** : `jit_compile_ukernel_set` compile en un seul bloc contigu de `256 KiB` les tableaux `packed[1..mr][0..2]`, `sup[1..6][0..2]` et `brgemm[1..mr][0..2]`. La boucle externe `ir` calcule la hauteur utile `tile_rows = min(mr, rows - ir)` (`1..mr`) et le mode de queue `col_mode` (`0/1/2`), puis appelle directement `uk->packed[tile_rows][col_mode](...)` par simple indexation, sans aucun saut conditionnel sur le nombre de lignes à l’intérieur du micro-noyau.

</details>

### 4. Adaptation à la topologie multicœur et découpage par lignes du panneau frontière inter-CCD : `v15_jit_ccd`

`v15` (`omp_jit_ccd`) combine le moteur JIT C11 de `v14` avec le partitionnement bi-CCD de `v13` et corrige deux défauts du cadre statique :

1. **Garde-fou d’exécution monothread directe pour très petites matrices** : à `16T` sur `N=64` (`262 144` multiplications-accumulations, soit `524 288` FLOP, exécutées en environ `7 µs` par `SUP` monocœur), réveiller 16 cœurs et synchroniser entre CCD coûte à lui seul plus de `10 µs` de barrières et de migration de lignes de cache (faisant tomber `v13@16T` à `51.00 GFLOPS`). `v15` vérifie donc à l’entrée si les trois dimensions restent sous `sup_max_n` (`128` en monothread, avec la contrainte supplémentaire $M N K \le 64^3$ en multithread pour garder `N=128` en parallèle sur 16 cœurs) et sans conflit de jeu à `4 KiB`. Le cas échéant, le thread appelant exécute directement le chemin `SUP` monocœur pour éviter toute mise à l’échelle négative.
2. **Découpage exact par lignes du micro-panneau frontière (correction de `N=1025`)** : à `N=1025` ($P = 33$ micro-panneaux, `8+8` threads), le découpage par panneaux entiers de `v13` créait un déséquilibre `16 : 17`. En scindant verticalement le panneau central `16` (colonnes `512..543`) en deux moitiés de lignes, `CCD 0` traite la moitié haute et `CCD 1` la moitié basse, rétablissant l’équilibre.

Dans `jit_partition_ccd_panels` (`src/jit_mt_common.h`), cette découpe fractionnaire découle d’une **intersection d’intervalles 1D continus** : chaque micro-panneau global $p$ correspond à l’intervalle $[p T, (p+1) T)$ de longueur $T$, et chaque domaine CCD $g$ à l’intervalle $[P \cdot C_g, P \cdot C_{g+1})$. Tout panneau entièrement inclus dans un domaine est calculé sur toutes ses lignes $[0, M)$ ; tout panneau chevauchant la frontière projette la fraction d’intersection du domaine sur un indice de ligne `r_cut` aligné sur `MR` :

```c
/* src/jit_mt_common.h : decoupage exact du nombre total de panneaux P selon [P*C_g, P*C_{g+1}) aligne sur des bornes de lignes multiples de MR */
static inline int jit_row_cut(size_t u, size_t total_t, int M, int align_r) {
    if (u == 0u) return 0;
    if (u >= total_t) return M;
    int raw = (int)(((size_t)M * u) / total_t);
    int q = ((raw + align_r / 2) / align_r) * align_r;
    return q < 0 ? 0 : (q > M ? M : q);
}

/* Pour le micro-panneau frontiere p (avec g0 = P * C_g, g1 = P * C_{g+1}, align_r = MR) : projection vers l'intervalle de lignes [r_lo, r_hi) */
size_t p0 = (size_t)p * (size_t)nthreads, p1 = p0 + (size_t)nthreads;
size_t lo = (g0 > p0) ? (g0 - p0) : 0u;
size_t hi = (g1 < p1) ? (g1 - p0) : (size_t)nthreads;
int r_lo = jit_row_cut(lo, (size_t)nthreads, M, align_r);
int r_hi = jit_row_cut(hi, (size_t)nthreads, M, align_r);
```

Pour `M=N=1025, MR=8, NR=32` ($P=33, T=16, C_1=8$), la frontière tombe à $33 \times 8 = 264 = 16 \times 16 + 8$, exactement au milieu du panneau `16` ($hi/T = 8/16 = 0.5$ pour `CCD 0`, $lo/T = 8/16 = 0.5$ pour `CCD 1`), ce qui donne `r_cut = 512` après alignement sur `MR=8`. `CCD 0` traite ainsi les panneaux `0..15` complets plus les lignes `[0, 512)` du panneau `16` (soit $16 + 512/1025 \approx \mathbf{16.50}$ équivalents-panneaux), et `CCD 1` les lignes `[512, 1025)` du panneau `16` plus les panneaux `17..32` complets ($16 + 513/1025 \approx \mathbf{16.50}$ équivalents-panneaux ; en pratique le coût du panneau terminal `p=32` à une seule colonne masquée reste légèrement inférieur, mais les charges en équivalents-panneaux sont équilibrées). Chaque CCD empaquette séparément le panneau `16` dans son propre `TEAM_B` (`1/33 ≈ 3%` de volume `pack_b` en plus seulement), sans partager de tampon ni synchroniser entre CCD pendant le calcul, et leurs écritures dans $C$ portent sur des plages de lignes disjointes (zéro conflit d’écriture).

![Comparaison du découpage de frontière sur panneaux impairs bi-CCD (P=33) et du déséquilibre résiduel sous barrières dures statiques : à gauche, v13 par panneaux entiers produit une asymétrie `16:17` à N=1025 ; au centre, v15 coupe le panneau frontière 16 à r_cut=512 entre les deux CCD pour rétablir un équilibre d’environ 16.50 contre 16.50 (+6.29% face à v13 sur la courbe de suite B) ; à droite, le témoin plein N=1056 (I=66 blocs de lignes) sur CCD 0 montre la perte sous doubles barrières statiques 1D par pas (-6.34% de v15 face à v13 en suite A, puis +12.64% de v16 face à v15 en suite B après suppression des doubles barrières)](res/cpu-gemm-modern/gemm-ccd-panel16-row-split-fr.svg)

### 5. Validation expérimentale : JIT monocœur, ablations `S2 / S3` et adaptation topologique multicœur

À fréquence verrouillée `2.401 GHz`, deux ablations à variable unique (`S2`, `S3`) fixent d’abord la configuration mémoire et d’empaquetage du moteur moderne, suivies de 12 lots de tests appariés indépendants et de grilles de vérification sur `v14` et `v15` :

<details>
<summary>Précisions : provenance des deux archives officielles verrouillées (Jeu A et Jeu B), protocoles d’appariement et diagnostic de fréquence effective</summary>

Les mesures formelles de `v14` à `v18` proviennent de deux campagnes archivées à `2.401 GHz` sur la même machine : le **Jeu A** (suite complète de six heures `modern_suite/20261212-074532`, durée `5h 20m`, `64` fichiers `ci.csv` et `21` cartes de chaleur, réalisée avant les correctifs multicœurs avec `KC=256` par défaut) et le **Jeu B** (suite de vérification ciblée `modern_patch_verify/20261212-205304`, durée `24m 21s`, `22` fichiers `ci.csv`, mesurée après les 4 correctifs issus des cartes de chaleur : `KC=512` multicœur, `kc_sup=32/256` adaptatif, `Split-K` pour `M=32` et découpage L2 du pré-empaquetage). Afin d’éviter toute confusion entre campagnes :

- **Archives du Jeu A** : ablations `S1 / S2 / S3`, 21 cartes de chaleur de recherche et de mécanismes, courbes monocœur `v14` / `SUP` direct / PMU `perf` / 7 points hors recherche AVX-512, appariement `v15` vs `v13` à `N=1056` avant correctif (`KC=256`), appariements `v16` en `10T (8+2)` asymétrique et sous perturbation de `CPU 7` à `16T` avec tout l’échantillonnage de latence `K=1`, ainsi que `v18` à `N=5120 / 6144` et comparaisons en ligne face à `openblas_zen` sur `4096..6144` ;
- **Archives du Jeu B** : tests complémentaires `v14` matrices élancées larges en $N$ / fusion AVX2 / 5 points hors recherche AVX2 pur `{511, 513, 1023, 1025, 1536}`, courbes principales `16T` `v15`–`v18` (`KC=512`), appariements `v16` homogènes `16T` et `8T (4+4)`, tous les essais matrices élancées / non-régression carrée / fusion `16T` de `v17`, tous les essais de pré-empaquetage de `v18`, et comparaisons à variable unique à `N=3840 / 4096` contre `openblas` par défaut et `vmovntps`.
- **Protocoles d’appariement** : les comparaisons entre variantes internes, contre `openblas` multithread par défaut (`Cooperlake` AVX-512) et contre `openblas_avx2` monothread (chargé en espace de noms isolé via `dlmopen` avec `Zen` AVX2) emploient une **alternance intra-processus `ABBA/BAAB` sur 12 processus indépendants**. Les comparaisons contre `openblas_zen` multithread (`OPENBLAS_CORETYPE=Zen` OpenMP) emploient **12 paires de processus indépendants alternés en ordre direct et inverse** en raison des contraintes d’isolation de symboles et de variables d’environnement (l’unité d’inférence statistique reste `12` blocs appariés indépendants). Les latences d’appel isolé `K=1` proviennent de flux dédiés (`120` appels contre `v15`, `60` contre `openblas_zen`).
- **Limite diagnostique du ratio de fréquence effective** : les deux jeux sont verrouillés au palier matériel `2.401 GHz` (`0` bloc rejeté). Sur les tâches très brèves de l’ordre de quelques centaines de microsecondes à la milliseconde (matrices élancées ou appels courts pré-empaquetés), certains blocs appariés dépassent le seuil d’alerte `0.25%` du ratio `perf task-clock` (écart médian maximal d’environ `1.7%`). Les débits en temps mur sont conservés tels quels, ce diagnostic bornant l’interprétation des écarts fins de l’ordre du pour cent sur tâches courtes.

</details>

- **Espace de travail en Transparent Huge Pages (`S2`) et ablations d’empaquetage vectorisé / décalage de panneaux (`S3`)** : ① L’activation de `MADV_HUGEPAGE` sur l’espace de travail (vérifiée à `2 MiB` dans `/proc/self/smaps`) réduit les défauts L1 DTLB de `v8` sur `N=1024..2048` de `35%–47%` (`35.04%–46.54%`, tombant de `3.219` à `1.743 /1k cycles` à `2048`) et les parcours de tables de pages L2 DTLB de `10%–70%`, mais ne déplace le débit apparié que de `+0.10%` à `+0.12%` (`73.33 → 73.41 GFLOPS`). Même si un `A_c` complet (`MC=128, KC=768`, soit `384 KiB`) équivaut à `96` pages de `4 KiB` (au-delà des 72 entrées du L1 DTLB), `S2` montre qu’en balayage séquentiel à pas unitaire, le préchargement matériel et l’exécution dans le désordre masquent la latence TLB ; le moteur n’exige donc pas de pages géantes sur l’hôte. ② Le remplacement du `pack_a` scalaire par une transposition `4×4` pure en registres `128-bit SSE` (avec `pack_b` en flux synchrone sur 4 panneaux) place les intervalles de confiance à 95% entièrement au-dessus de zéro sur les 7 tailles testées, avec un gain de **`+0.58%` à `+1.99%`** en AVX-512 (selon la bande d’équivalence `±1.0%` du projet : supérieur de façon significative à `511/512/513`, positif chevauchant la borne à `1023/1024`, équivalent à `1025/2048`) et de **`+0.49%` à `+1.69%`** en AVX2. En revanche, insérer un décalage `+64 B` entre panneaux (`pad64/simd`) reste neutre en AVX-512 (`-0.09%` à `+0.03%`, tous équivalents) et provoque une régression de **`-1.49%` à `-2.03%`** en AVX2 `8×8, KC=1024` sur 6 tailles sur 7 (seul `N=513` reste équivalent à `-0.02%`) en brisant l’alignement des panneaux de `32 KiB` sur les frontières de pages de `4 KiB`. `v14` à `v18` activent donc par défaut l’empaquetage vectorisé `SSE` sans rembourrage inter-panneaux.
- **Preuves par compteurs matériels (PMU) du chemin direct `SUP` et contrôle multi-ISA de `v14`** : sur notre machine, le solveur automatique verrouille `6×32 / 126×2048×768` en AVX-512 (moyenne géométrique `71.88 GFLOPS` sur `J1` `{256, 512, 1024, 2048}`, à `-0.49%` du meilleur point de grille `72.24`) et `6×16 / 126×2048×768` en AVX2 pur (`SGEMM_JIT_ISA=avx2`, `70.99 vs 71.55 GFLOPS`, `-0.78%`). Sur les 5 petites tailles `{32, 48, 64, 96, 128}`, le chemin rapide `SUP` de `v14` (AVX-512) atteint `64.42..74.98 GFLOPS`, devançant `v8` statique sur 5 tailles sur 5 (**`+15.29%` à `+59.48%`**), et devançant `openblas` monothread sur 4 tailles sur 5 (`+1.34%..+16.13%` sur `32/64/96/128`, contre `-9.99%` à `N=48` soit `64.42 vs 71.57 GFLOPS`). En AVX2 pur, il atteint `68.35..74.73 GFLOPS`, devant `openblas_avx2` sur 5 tailles sur 5 (**`+23.29%` à `+86.39%`**). Ramené aux cycles à `2.401 GHz`, le débit utile à `N=64 / 128` passe de `23.56 / 27.22` (`v8`) à **`30.91 / 31.30 FLOP/cycle` (`96.6% / 97.8%` du pic théorique)**, tandis que les **blocages pour file d’écriture pleine (`sq_full`) relevés au PMU `perf` chutent de `7.86% / 5.34%` à `0.09% / 0.01%`**. Sur le jeu hors recherche moyen-grand et les matrices élancées larges en $N$, `v14` égale `v8 / v7` (tout en les dépassant à la frontière impaire `N=513` de `+2.76%` et `+1.84%` grâce aux micro-noyaux de hauteur exacte) et devance systématiquement `openblas` et `openblas_avx2` monothread sous les deux ISA.
- **Franchissement de `KC=512` sur grilles multicœurs, correction de `N=1025` et résidu statique à `N=1056`** : les trois premières grilles `Shape × KC` (`{4, 6, 8, 10, 12}×32` en AVX-512 et `{4×8..8×8}` en AVX2) atteignent toutes leur maximum sur la borne haute testée **`KC=512`** (`KC ∈ [128, 512]`). En fixant `KC=512`, les sept grilles `MC × NC` (`8+0 / 4+4 / 8+2 / 16T`, deux ISA) culminent toutes sur **`NC=1536`**. Après alignement du solveur `jit_solver` sur cet optimum (Jeu B), la sélection automatique `v15@16T` obtient une moyenne géométrique de **`1048.96 GFLOPS`** (rapport médian par passe de `-0.15%` face au meilleur point de grille fixe `1051.07`) et pousse `N=2048` à **`1152.98 GFLOPS` (`93.8%` du pic)**. Le garde-fou `1T-SUP` (seuil `mt_sup_max_n=64` relevé sur la carte croisée `HM17`) fait remonter `N=32 / 64` à `16T` de `7.65 / 50.83` (`v13`) à **`71.86 / 74.24 GFLOPS` (`9.39× / 1.46×`)**, et le partage par lignes du panneau frontière relève `N=1025` de `919.61` à **`977.45 GFLOPS` (`+6.29%`)**. En revanche, le point plein voisin **`N=1056`** ($33 \times 32 = 1056$) révèle la perte résiduelle du découpage statique sous barrières dures : en Jeu A (`KC=256`), à `N=1056, MC=16`, les `66` blocs de lignes vérifient `num_ic >= 2 * 8` et déclenchent l’ordonnancement 1D par lignes (`row_only_sched`). Comme `66` ne se divise pas par `8` threads dans le domaine et que les blocs de lignes situés au-dessus et au-dessous de `r_cut=528` couvrent des nombres différents de panneaux (`16` contre `17`), les threads ayant fini tôt attendent devant les deux barrières intra-CCD par pas, faisant chuter `v15` face à `v13` de `1055.44` à **`988.11 GFLOPS` (`-6.34%`, IC à 95% `[-6.48%, -6.21%]`)**. En Jeu B (`KC=512`), `v15` vaut `991.52 GFLOPS` à `N=1056`, préparant directement le saut de `v16` à `1116.57 GFLOPS` (`+12.64%`) par suppression des doubles barrières.

| Campagne et hypothèse testée | Implémentations et conditions contrôlées (`2.401 GHz`, 12 paires indépendantes) | Tailles évaluées | GFLOPS médians et gains appariés `[IC 95%]` |
| --- | --- | --- | --- |
| `exp14` chemin rapide `SUP` monocœur sans empaquetage (Jeu A) | `v14 (jit_1t)` vs `v8` / `openblas` ; AVX2 pur `v14` vs `openblas_avx2` (`1T`) | `N ∈ {32, 48, 64, 96, 128}` | `v14(512)` atteint **`64.42..74.98 GF`**, soit **`+15.29%..+59.48%`** vs `v8` (5/5), et 4 gains / 1 recul vs `openblas` (`N=48` `-9.99%`, autres `+1.34%..+16.13%`) ; AVX2 pur **`68.35..74.73 GF`**, soit **`+23.29%..+86.39%`** vs `openblas_avx2` (5/5) |
| `exp14` jeu hors recherche monocœur et repli AVX2 à fréquence fixe (Jeu A + B) | `v14(512)` vs `v8` / `openblas` (A) ; AVX2 pur `v14` vs `v7` / `openblas_avx2` (B 5 points + A `384/768`) | `{384, 511, 513, 768, 1023, 1025, 1536}` | `v14(512)` vs `v8` : 5 équivalents et 2 gains à `513/1025` (`+2.76%/+1.10%`), et **7/7 vs `openblas` (`+3.14%..+9.11%`)** ; AVX2 pur sur 5 points B vs `v7` : 4 équivalents et 1 gain à `513` (`+1.84%`), **5/5 vs `openblas_avx2` (`+1.38%..+6.45%`, plus `+7.87%/+2.91%` sur `384/768` en A)** |
| `exp14` sous-tuilage L2 secondaire sur $N$ large monocœur (Jeu B) | `v14(512)` vs `openblas` ; AVX2 pur `v14` vs `openblas_avx2` (`1T`) | `{4×2048×256, 6×4096×512, 8×2048×256, 16×4096×512}` | `v14(512)` atteint `39.01..62.99 GF`, soit **`+33.51%..+163.68%` (`1.34×–2.64×`)** vs `openblas` ; AVX2 pur devance `openblas_avx2` **4/4 (`+11.14%..+99.26%`)** |
| `exp15` étalonnage multicœur `KC=512` et panneaux impairs (Jeu B + A) | `v15 (omp_jit_ccd)` vs `v13`, `openblas_zen` (`16T 8+8`) | Courbe `N=32..4096` et `N=1025 / 1056` | Jeu B `J3_lock_mt` `1048.96 GF` (écart médian par passe `-0.15%`) ; courbe `16T` `N=32/64` en hausse de **`9.39×/1.46×`**, `N=1025` à `977.45 GF` (`+6.29%`), `N=2048` à **`1152.98 GF`** ; Jeu A (`KC=256`) `N=1056` à `988.11 vs 1055.44 GF (-6.34%)` |

![Courbes modernes de passage à l’échelle de v13 à v18 sur 16 cœurs à 2.401 GHz (à gauche, v18 pré-empaqueté atteignant 1178.81 GFLOPS soit 95.9% du pic théorique) et transitions aux bornes critiques sur garde-fou 1T-SUP, panneau impair N=1025 et frontière de vagues N=1056 (à droite)](res/cpu-gemm-modern/trend-modern-v14-v18-fr.svg)

## Concurrence asynchrone sans barrière globale et adaptation aux cœurs hétérogènes (`v16_worksteal`)

Bien que `v15` ait déjà ramené les barrières à l’intérieur de chaque CCD (par groupes de 8 cœurs), les 8 cœurs d’un domaine restent bloqués deux fois à chaque pas de profondeur `(jc, pc)` : une première fois en attendant le cœur le plus lent sur `pack_b` (protection RAW), puis une seconde fois en attendant le cœur le plus lent en fin de calcul (protection WAR).

Dans un banc dédié à fréquence verrouillée, les 8 cœurs homogènes avancent au même rythme et les attentes restent courtes. En production, deux situations fréquentes pénalisent aussitôt toute architecture à découpage statique et barrières dures :

1. **Cœurs hétérogènes ou affinité asymétrique entre CCD** : architectures hybrides P-core + E-core, cgroups ou ordonnanceurs attribuant une topologie asymétrique **`8+2` entre CCD** (`8` cœurs sur `CCD 0`, `2` sur `CCD 1`), ou simple ralentissement thermique de `15%` sur un cœur isolé ;
2. **Bruit système d’arrière-plan (OS Jitter)** : même sur un serveur homogène à 16 cœurs, il suffit qu’un thread de journalisation, une interruption logicielle réseau ou un conteneur voisin préempte `1 ms` sur un seul des 16 cœurs pour que la barrière interne immobilise les 7 autres cœurs du même CCD en attente active (et oblige l’autre CCD à attendre au point de rendez-vous final) : la latence globale devient celle du cœur le plus lent.

Supprimer naïvement les barrières pour passer à `#pragma omp for nowait` produit immédiatement des résultats corrompus (`NaN` ou erreurs aléatoires), car trois courses aux données distinctes apparaissent aussitôt dans le nid à cinq boucles. Dans `src/v16_worksteal.c`, nous ne conservons de synchronisation collective qu’à l’entrée de la région parallèle pour stabiliser la topologie et les tranches (ainsi qu’entre fenêtres de colonnes lorsque le problème en comporte plusieurs), et remplaçons les deux barrières de chaque pas `pc` par **trois invariants atomiques à grain fin** :

![Moteur asynchrone par domaines à vol de travail v16 sans double barrière par pas pc : en haut à gauche, tampon circulaire à double slot pair/impair par CCD supprimant la barrière WAR entre pas successifs ; en haut à droite, automate atomique à trois états par époque isolé sur lignes de cache de 64 B supprimant la barrière RAW ; en bas, file dynamique de blocs complets ic, séquencement inter-pas par task_done et vol inter-CCD en fin de pas](res/cpu-gemm-modern/gemm-lockfree-worksteal-fr.svg)

### 1. Trois invariants de concurrence pour éliminer les barrières dures RAW et WAR par pas

#### Invariant 1 : tampon circulaire à double slot pair/impair `B_c[2]` par CCD (suppression de la barrière WAR)

Avec un seul bloc `TEAM_B`, impossible de retirer la barrière de fin de calcul : si le thread rapide `T0` termine le pas `s = 0` (`pc = 0`) et commence aussitôt le pas `s = 1` (`pc = KC`) en réécrivant `TEAM_B` alors que le thread lent `T7` y lit encore le pas `s = 0`, `T7` consomme un mélange de données anciennes et nouvelles (aléa WAR).

Chaque CCD reçoit donc **deux slots en alternance paire/impaire**, `b_buf[0]` (`TEAM_B`) et `b_buf[1]` (`TEAM_B_ALT`), indexés par `slot = s & 1`. Au pas `s = 0`, tout le domaine lit exclusivement `Slot 0` ; un thread rapide qui achève sa part peut aussitôt passer au pas `s = 1` et empaqueter/calculer sur `Slot 1` libre sans jamais toucher `Slot 0`. Ce n’est qu’au moment d’entrer au pas `s = 2` (réutilisation de `Slot 0`) qu’un thread vérifie que le compteur atomique des tâches restantes `step_remaining[0]` du pas `s = 0` est tombé à zéro. Avec la configuration par défaut `NC=1536, KC=512`, un slot `B_c` pèse au plus `3 MiB` : l’ajout du second slot coûte donc au maximum **`3 MiB`** par CCD (`6 MiB` au total pour les deux slots, soit `18.75%` du L3 local de `32 MiB`, contre `1.5 MiB` par slot sous l’ancien `KC=256`), en échange d’un recouvrement asynchrone entre pas `pc` adjacents.

#### Invariant 2 : automate à trois états par époque isolé sur `64 B` (suppression de la barrière RAW)

La barrière suivant `pack_b` ne peut pas davantage disparaître sans mécanisme de rendez-vous : un thread consommateur doit savoir de manière autonome si le micro-panneau `jp` de `B` est entièrement écrit. Poser un mutex par panneau coûterait plus cher en appels système que la barrière, et remettre à zéro un tableau d’états par `memset` avant chaque pas `pc` réintroduirait lui-même une barrière.

`v16` utilise un **automate atomique monotone à trois états par époque (Tri-state Epoch)**, sans jamais réinitialiser le tableau entre deux pas. Pour le pas `s` ($s = 0, 1, 2, \dots$) utilisant `slot = s & 1`, l’état entier de chaque micro-panneau `jp` progresse par paliers de `2s` :

- **`st <= 2s` (`UNPACKED`, pas encore empaqueté pour le pas `s`)** : toute valeur résiduelle ancienne (telle que `2(s-2) + 2 = 2s - 2` issue de l’avant-dernier usage du slot) reste naturellement $\le 2s$. Le premier thread à rencontrer ce panneau tente de le réserver en passant son état à `2s + 1` par `atomic_compare_exchange_strong` (CAS) ;
- **`st == 2s + 1` (`PACKING`, empaquetage en cours par un cœur)** : l’unique thread vainqueur du CAS exécute aussitôt `jit_ws_pack_one_b_panel`, puis publie `2s + 2` avec sémantique `memory_order_release`. **Les autres threads observant `PACKING` n’attendent pas sur place** : lors d’une première passe non bloquante (anticipation en deux passes), ils sautent ce panneau pour traiter les panneaux suivants déjà `READY` ou encore `UNPACKED`, convertissant l’attente en calcul utile ;
- **`st == 2s + 2` (`READY`, panneau prêt)** : tout thread consommateur lisant `2s + 2` en `memory_order_acquire` obtient la garantie matérielle d’ordonnancement mémoire que toutes les écritures du panneau `B` sont visibles, et lance directement le micro-noyau JIT.

Pour éviter que les états atomiques de panneaux voisins partagent une même ligne de cache de `64 B` et déclenchent du faux partage (false sharing) avec invalidations croisées, chaque variable d’état est alignée par `_Alignas(64)` et vérifiée à la compilation par `_Static_assert(sizeof(struct jit_ws_aligned_atomic) == 64)`.

<details>
<summary>Précisions : mécanisme matériel des barrières acquire / release C11 et de l’isolation sur 64 B contre le faux partage</summary>

- **Pourquoi un simple `volatile int` échoue et pourquoi `memory_order_release` / `memory_order_acquire` sont indispensables** : `volatile` empêche seulement le compilateur de garder la variable en registre, sans interdire le réordonnancement des écritures tableau ordinaires (`b_slot` rempli par `jit_ws_pack_one_b_panel`) ni contraindre le vidage du tampon d’écriture matériel (Store Buffer). La paire `atomic_store_explicit(..., ready_val, memory_order_release)` / `atomic_load_explicit(..., memory_order_acquire)` établit un contrat de publication unidirectionnel garantissant que toutes les écritures flottantes antérieures dans `b_slot` sont visibles au consommateur qui observe `ready_val`. Sous le modèle mémoire fort TSO (Total Store Order) de x86-64, cette paire se compile en simples instructions `mov` sans aucune barrière coûteuse `mfence`, assurant à la fois la conformité C11 multi-architecture et un surcoût nul sur x86.
- **Ce qu’est le faux partage (False Sharing)** : un `atomic_int` occupe `4 B`. Ranger 48 états `panel_epoch[0..47]` dans un tableau compact place 16 panneaux différents dans la même ligne de cache de `64 B`. Lorsqu’un cœur exécute un CAS sur un panneau, l’obtention de la propriété exclusive de la ligne invalide les copies détenues par les cœurs travaillant sur les autres panneaux de la même ligne, multipliant le trafic de cohérence. Avec `_Alignas(64)`, chaque état occupe sa propre ligne de `64 B` et supprime ce faux partage.

![Schéma du faux partage multicœur (False Sharing, source : Denis Bakhvalov, Performance Analysis and Tuning on Modern CPUs, 2e éd., 2024, Fig. 13.11) : bien que Core 0 et Core 1 accèdent à des variables distinctes bleue et rouge, leur cohabitation dans une même ligne de cache de 64 B provoque l’invalidation de la copie de l’autre cœur à chaque prise de propriété exclusive en écriture](res/cpu-gemm-modern/bakhvalov-fig13-11-false-sharing.png)

</details>

#### Invariant 3 : files par domaine priorisant des blocs `ic` complets + ordonnancement inter-pas `task_done[u]` + vol inter-CCD

Une dernière course subtile demeure : **les conflits d’écriture sur la matrice de sortie $C$ entre pas `pc` consécutifs**. Aux pas `s = 0` et `s = 1`, le même numéro de tâche `u` (correspondant à un sous-bloc de sortie $C_{ic, jc\_sub}$) est réclamé dynamiquement via le curseur atomique `atomic_fetch_add(&dr->cursor[s].val, 1)`. Si le thread `T2` réclame `u = 5` au pas `s = 0` et n’a pas encore écrit ses résultats dans $C$ alors que `T0`, plus rapide, réclame déjà `u = 5` au pas `s = 1` et lit $C$ pour accumuler, il perd ou écrase la contribution de `T2`.

Nous associons donc à chaque tâche `u` un jalon léger `task_done[u]`, tout en réglant le grain de la file dynamique sur **des blocs de lignes `ic` entiers** :

```c
/* src/jit_mt_common.h (moteur de vol de travail dynamique partage par v16/v17/v18) : verification de l'ordre inter-pas avant d'acceder a C apres un seul pack_a */
int raw_u = atomic_fetch_add_explicit(&dr->cursor[s].val, 1, memory_order_relaxed);
if (raw_u >= ntasks) break;
int u = reverse_tasks ? (ntasks - 1 - raw_u) : raw_u; /* Identifiant de tache normalise dans l'espace, aligne entre passes serpentines paires et impaires */

/* 1. Empaquetage de ce bloc de lignes ic dans PRIVATE_A (quand I >= 2*T_g, jr_chunks=1 : 1 seul pack_a pour tout le bloc) */
jit_pack_a_exact(lda, rows, depth, mr, A + (size_t)ic * (size_t)lda + pc, a_buf);
bool c_gate_passed = (s == 0); /* Pas de predecesseur au pas initial s=0 ; aux pas suivants, verification une seule fois avant la premiere ecriture dans C */

/* 2. Premiere passe non bloquante : CAS sur UNPACKED pour pack_b, saut sur PACKING, controle du verrou sur C puis calcul sur READY */
if (st == ready_val) {
    if (!c_gate_passed) {
        while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
            jit_cpu_pause(); /* Interdiction stricte d'acceder au meme bloc C avant l'ecriture du pas s-1 */
        }
        c_gate_passed = true;
    }
    jit_mt_compute_panel(uk, ldc, ir_lo, ir_hi, tile_cols, ...);
}
...
/* 3. Une fois tous les panneaux de la tache ecrits dans C, mise a jour release de task_done[u] a s + 1 pour debloquer le pas suivant */
atomic_store_explicit(&dr->task_done[u], s + 1, memory_order_release);
```

Trois choix d’ingénierie structurent cet ordonnanceur :

- **Suppression du `pack_a` redondant de `v12`** : dès que le nombre de blocs de lignes vérifie $I \ge 2 T_g$ (la quasi-totalité des tailles moyennes et grandes), le moteur fixe `jr_chunks = 1` : chaque tâche `u` correspond à **une bande `ic` complète traversant tous les panneaux de colonnes du domaine**. Le thread qui la prend n’appelle `pack_a` **qu’une unique fois**, sans aucune duplication inter-threads ; ce n’est que pour les matrices très basses ($I < 2 T_g$) que `jr_chunks` est subdivisé pour maintenir le parallélisme.
- **Démarrage à tranches déterministes et convergence locale** : une barrière OpenMP unique à l’entrée relève le domaine L3 (`sched_getcpu()`) de chaque thread, puis chacun calcule localement de façon déterministe le tableau de tranches `slices[g]` avant une barrière de disponibilité de fenêtre ; passé ce point, le pipeline asynchrone enchaîne les pas sans aucune double barrière par pas `pc` (ne resynchronisant qu’entre fenêtres de colonnes ou en fin d’appel), évitant toute pénalité sur les appels courts ou moyens.
- **Vol de travail inter-CCD en queue de pas sans pondération manuelle** : chaque thread vide d’abord la file de son propre CCD `ws->dom[my_dom]` (maximisant la localité sur son L3 de `32 MiB`) ; dès qu’elle est vide pour le pas courant, au lieu d’attendre, il bascule immédiatement sur `cursor[s]` du CCD partenaire `ws->dom[other_dom]` pour voler les blocs restants, en aidant au besoin à empaqueter `B_c` ou en consommant directement les panneaux déjà `READY`. Qu’il s’agisse d’une affinité `8+2`, d’un écart de fréquence entre cœurs ou d’une préemption ponctuelle, les cœurs rapides absorbent automatiquement le reliquat des cœurs lents.

<details>
<summary>Précisions : pourquoi la zone de synchronisation utilise un mmap anonyme lié à pthread_key_t plutôt que malloc</summary>

Dans `src/jit_mt_common.h`, même la zone d’états atomiques `jit_ws_sync_arena` (environ `968 KiB` arrondis à la page, soit `988,224 B` pour la structure et `991,232 B` mappés) contourne `malloc / calloc` pour utiliser `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` avec destructeur enregistré via `pthread_key_t`. Deux raisons motivent ce choix : ① l’adresse renvoyée par `mmap` est alignée sur une page de `4096 B`, garantissant que chaque champ `_Alignas(64)` respecte exactement son alignement en ligne de cache ; ② le harnais de mesure alloue les matrices de moins de `128 KiB` sur le tas glibc : appeler `malloc` dans une variante et pas dans sa référence modifierait les adresses virtuelles et la phase d’ensembles de cache des petites matrices suivantes (biais d’alignement mémoire de Mytkowicz évoqué en première partie). Isoler les métadonnées dans des pages `mmap` anonymes séparées préserve la neutralité de la disposition mémoire du banc.

</details>

### 2. Gains sans barrière en topologie homogène et protocole de validation en `8+2` asymétrique / sous perturbation

Pour évaluer `v16` face à `v15` à double barrière statique, `experiments/exp16_worksteal.sh` déploie trois campagnes à `2.401 GHz` :

1. **Suppression des barrières en topologie homogène (`8+0 / 4+4 / 16T`)** : quantifier sur cœurs homogènes sans bruit le gain net aux tailles moyennes (où la part des barrières est élevée) et vérifier l’absence de régression liée aux curseurs atomiques aux grandes tailles.
2. **Cœurs asymétriques bi-CCD `8+2` à fréquence identique (`taskset -c 0-7,8-9`, 10 cœurs physiques)** : `CCD 0` dispose de 8 cœurs et `CCD 1` de 2 cœurs (rapport de puissance `4 : 1`), afin de comparer `v15` (partitionné au prorata des cœurs), `v16` (vol inter-files) et OpenBLAS multithread.
3. **Injection de bruit d’arrière-plan sur un cœur à `16T` (OS Jitter Tail Latency)** : un processus perturbateur effectuant une boucle arithmétique continue est épinglé sur `CPU 7` (partageant environ la moitié du temps CPU du thread de travail sur `CPU 7`, les 15 autres cœurs restant libres), avec mesure à la fois des débits appariés et de flux d’appels isolés (`K=1`) pour comparer médiane, `p95` et **`p99` de latence de queue** entre `v15`, `openblas_zen` et `v16`.

![Chronogramme comparatif sur 16 cœurs avec boucle perturbatrice continue sur CPU 7 (N=2560, échantillonnage par appel isolé du Jeu A, les durées sont données à titre illustratif) : en haut v15 bloqué par deux barrières intra-domaine par pas immobilise CPU 0..6 devant chaque barrière et fait attendre CCD 1 au rendez-vous final (p99 = 61.08 ms) ; en bas v16 grâce au double slot pair/impair et au vol inter-CCD absorbe les blocs du cœur ralenti et abaisse p99 à 33.93 ms (-44.5%, facteur 1.80)](res/cpu-gemm-modern/gemm-jitter-timeline-v15-vs-v16-fr.svg)

Les mesures confirment l’efficacité du vol de travail sans double barrière par pas sur les trois axes :

- **Suppression des queues statiques en `16T (8+8)` homogène et duel contre `openblas_zen` (Jeu B, `KC=512`)** : sur les 8 tailles hors recherche à `16T`, `v16` devance significativement `v15` sur les tâches courtes `N=384` (**`+2.01%`**, `1014.9 GFLOPS`), `N=768` (`+1.55%`), le panneau impair `N=1025` (**`+5.17%`**, `1027.3 GFLOPS`) et la frontière pleine à demi-panneau `N=1056` (**`+12.64%`**, passant de `991.52` à `1116.57 GFLOPS`), tandis que les grandes tailles (`1023, 1536, 2560, 3840`) restent équivalentes dans `+0.35%..+0.81%`, la courbe complète atteignant **`1159.52 GFLOPS` à `N=2048` (`94.3%` du pic théorique)**. Face à l’assembleur `openblas_zen`, `v16` est significativement devant sur les 7 points `N=384..2560` (`+2.67%` à **`+63.87%`**) et équivalent à `N=3840` (`-0.21%`). Même bridé à des instructions `VEX` 256 bits pures par `SGEMM_JIT_ISA=avx2` à jeu d’instructions égal, `v16(AVX2)` atteint **`1130.91 GFLOPS`** à `N=2048`, devance `openblas_zen` de `+1.66%` à `+53.80%` sur les 5 points `N=384..1056`, affiche `+0.89%` à `N=1536` (IC à 95 % `[+0.74%, +1.03%]`, chevauchant `+1%`, résultat non concluant) et se maintient à l’équivalence à `N=2560` (`+0.34%`) et `N=3840` (`-0.04%`). En topologie `8T 4+4` inter-CCD, `v16` gagne également `+3.86% / +5.59%` à `N=1025 / 1056`, ne cédant `-2.36%` qu’à l’appel ultra-court `N=384` (`207–212 µs` au total) du fait de l’initialisation de synchronisation sur deux domaines.
- **Vol en queue de pas sur topologie asymétrique bi-CCD `8+2` (Jeu A, `KC=256`)** : lorsque le ratio de cœurs entre CCD atteint `8 : 2` (10 cœurs, pic théorique `768.32 GFLOPS`), la carte de chaleur `HM13` place le meilleur point sur la granularité minimale **`MC = 1·MR = 8`** (`669.22 GFLOPS`), ce qui permet aux 8 cœurs rapides de `CCD 0` de voler au plus juste les blocs résiduels de `CCD 1`. Dans les tests appariés à `2.401 GHz`, `v16` devance `v15` (découpé statiquement au prorata des cœurs) de **`+4.99%` à `+14.29%`** sur `N=384..1536` (`-0.14%` équivalent à `N=2560`), devance `openblas_zen` de **`+13.00%` à `+107.87%` (jusqu’à `2.08×`)** sur `N=384..1536` (`+1.00%`, `[+0.52%, +1.49%]` à `N=2560`) et atteint **`717.83 GFLOPS` à `N=1536` (`93.4%` du pic à 10 cœurs)**.
- **Débit et latence de queue sous perturbation continue sur `CPU 7` (Jeu A, `KC=256`)** : avec un processus perturbateur épinglé sur `CPU 7`, `v15` et `openblas_zen`, entravés par leurs barrières intra-domaine ou globales, voient leur débit chuter fortement aux moyennes et grandes tailles. Sur les 5 tailles `{384, 768, 1025, 1536, 2560}`, hormis le très court `N=384` à `-1.04%` face à `v15` (`[-1.47%, -0.60%]`, chevauchant `-1%`, résultat non concluant, tout en devançant `openblas_zen` de `+23.57%`), `v16` accélère face à `v15` de **`+6.32% → +19.72% → +31.51% → +89.21%`** sur `N=768..2560` (atteignant **`1082.99 GFLOPS`** médians à `N=2560`, soit **`+90.23%`** face à `openblas_zen`). Deux séries indépendantes d’appels isolés `K=1` confirment la réduction de la latence de queue à `N=2560` : face à `v15` (`120` appels), `p50 / p99` baisse de `58.64 / 61.08 ms` à **`30.86 / 33.93 ms` (`p99` réduit d’un facteur `1.80×`, soit `-44.5%`)** ; face à `openblas_zen` en comparaison inter-processus (`60` appels), `p50 / p99` baisse de `57.91 / 61.30 ms` à **`30.45 / 33.02 ms` (`p99` réduit d’un facteur `1.86×`, soit `-46.1%`)**.

| Scénario contrôlé (`2.401 GHz`, 12 paires) | Comparaison et lot d’archives | Tailles testées | Gains appariés `[IC 95%]` et latence `p50 / p99` en appel isolé `K=1` |
| --- | --- | --- | --- |
| `16T (8+8)` homogène sans doubles barrières par pas | `v16` vs `v15` / `openblas_zen` (dont AVX2 pur à ISA égal, Jeu B `KC=512`) | `{384, 768, 1023, 1025, 1056, 1536, 2560, 3840}` | Devant `v15` sur `384/768/1025/1056` (**`+2.01% / +1.55% / +5.17% / +12.64%`**), 4 autres équivalents ; devant `openblas_zen` sur **7/7 de `384..2560` (`+2.67%..+63.87%`)**, équivalent à `3840` (`-0.21%`) ; en AVX2 pur devant sur `384..1056`, `+0.89%` chevauchant `+1%` (non concluant) sur `1536`, équivalent à `2560/3840` |
| Cœurs asymétriques bi-CCD `8+2` (`10T`) | `v16` vs `v15` / `openblas_zen` (Jeu A `KC=256`) | `{384, 768, 1025, 1536, 2560}` | `+4.99%..+14.29%` vs `v15` sur `384..1536` (`-0.14%` à `2560`) ; **`+13.00%..+107.87%`** vs `openblas_zen` sur `384..1536`, `+1.00%` à `2560` (`N=1536` à `717.8 GF`, soit `93.4%` du pic à 10 cœurs) |
| Bruit d’arrière-plan sur 1 cœur à `16T` (`CPU 7` saturé) | `v16` vs `v15` / `openblas_zen` (Jeu A `KC=256`) | `{384, 768, 1025, 1536, 2560}` | `-1.04%` (chevauchant `-1%`, non concluant) à `384`, puis **`+6.32% → +19.72% → +31.51% → +89.21%`** vs `v15` sur `768..2560` ; appel isolé `N=2560` : `58.64 / 61.08 → 30.86 / 33.93 ms` vs `v15` (`120` appels, **`p99` `/1.80`**), `57.91 / 61.30 → 30.45 / 33.02 ms` vs `Zen` (`60` appels, **`p99` `/1.86`**) |

## Au-delà des matrices carrées : matrices élancées d’inférence, fusion d’opérateurs et écriture en flux hors L3 (`v17` → `v18`)

Avec `v16`, le moteur d’exécution adaptatif en C11 pur est validé sur les matrices carrées et les topologies asymétriques. Mais en apprentissage profond et en calcul scientifique, les formes s’écartent souvent du carré et le produit matriciel s’insère dans un graphe d’opérateurs. Les deux dernières étapes (`v17` et `v18`) conservent la compatibilité ascendante avec l’interface carrée `sgemm_fn(N, A, B, C)` tout en introduisant l’interface étendue rectangulaire et fusionnée `sgemm_ex` ainsi que le descripteur de poids pré-empaquetés pour résoudre quatre classes de charges réelles :

```c
/* include/sgemm.h : interface C11 retrocompatible pour matrices rectangulaires + fusion d'epilogue en registres + pre-empaquetage persistant des poids */
struct sgemm_epilogue {
    float alpha;
    float beta;
    const float *bias;               /* Vecteur de biais optionnel : par colonne [N] ou par ligne [M] */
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

![Architecture v17 et v18 pour matrices non carrées et hors L3 : à gauche, réduction parallèle par tranches locales Split-K + BRGEMM sur matrices élancées, fusion bias+ReLU en une passe dans les registres, et calcul direct par colonnes sans empaquetage ni barrière contraint par le DTLB (Column-SUP) ; à droite, persistance des poids sgemm_prepack_b, parcours serpentin pair/impair au-delà des 64 MiB de L3 victime, et écriture en flux vmovntps en une passe sur tout K sous quatre portes de garde contournant les lectures RFO DRAM](res/cpu-gemm-modern/gemm-splitk-prepack-nt-fr.svg)

Examinons les critères physiques et le fonctionnement de chacune de ces quatre techniques.

### 1. Deux régimes de matrices élancées : `BRGEMM + Split-K` et calcul direct par colonnes sous contrainte DTLB (`v17`)

Lors du décodage autorégressif d’un LLM (taille de lot `1..32`), la hauteur d’activations $M$ est minuscule ($M \in \{1, 4, 8, 16\}$) alors que la dimension cachée $K$ et la projection de sortie $N$ atteignent `256..8192`. Un découpage 2D classique sur `(M, N)` se heurte alors à deux goulots opposés selon la largeur $N$ :

#### Cas A : trop peu de micro-blocs de sortie pour occuper tous les cœurs (`Split-K + BRGEMM`)

Prenons une projection étroite `M=4, N=512, K=4096` sur `16T` (micro-noyau `8×32`) : la matrice de sortie $C$ ne compte que $\lceil 4 / 8 \rceil = 1$ micro-bloc en hauteur et $\lceil 512 / 32 \rceil = 16$ en largeur, soit $N_{\text{tiles}, MN} = 1 \times 16 = 16$ micro-blocs au total. Même répartis parfaitement, chaque cœur n’en reçoit qu’un et la moindre irrégularité laisse la moitié des cœurs oisifs ; à `M=4, N=256, K=4096` (8 micro-blocs seulement), **au moins 8 cœurs physiques restent inactifs** pendant que la somme sur $K = 4096$ s’exécute séquentiellement sur un seul cœur.

Il faut donc ouvrir le parallélisme sur la troisième dimension (la profondeur $K$) par **réduction parallèle 3D `Split-K`** associée au **micro-noyau de réduction par lots `BRGEMM` (Batch-Reduce GEMM) [7]**. Dans l’ordre d’aiguillage multithread ($T > 1$) de `src/v17_brgemm_splitk.c`, le moteur vérifie d’abord le garde-fou `1T-SUP`, puis la voie directe par colonnes `Column-SUP` décrite à la section suivante (lorsque $M$ est petit, $N$ large et `alpha == 1, beta == 0`, évitant ainsi tout `pack_b` et tampon de réduction). **Lorsqu’il ne passe pas par `Column-SUP`**, le routeur déclenche `Split-K` dès que l’un des deux critères ci-dessous est satisfait (couvrant à la fois la pénurie totale de micro-blocs 2D et les matrices moyennement élancées à $K$ profond en manque de blocs de lignes, telles que `32×1024×4096` qui n’a que $\lceil 32 / 8 \rceil = 4 < 16$ blocs de lignes où un découpage classique dupliquerait `pack_b` entre cœurs) :

$$
\left(N_{\text{tiles}, MN} = \left\lceil \frac{M}{m_r} \right\rceil \left\lceil \frac{N}{n_r} \right\rceil < 2 T \quad \text{et} \quad \left\lceil \frac{K}{k_c} \right\rceil \ge 2\right) \quad \text{ou} \quad \left(\left\lceil \frac{M}{m_r} \right\rceil < T \quad \text{et} \quad \left\lceil \frac{K}{k_c} \right\rceil \ge 4 \quad \text{et} \quad M N \le 65536\right)
$$

Si le critère est vérifié (et qu’au moins `2` tranches partielles tiennent dans le plafond de `16 MiB` de `SPLITK_C`), `v17` (`omp_brgemm_splitk`) choisit un facteur $S_K \in [2, 16]$ et découpe $[0, K)$ en $S_K$ segments indépendants :

1. **Regroupement en bandes `(s, tile_n)` sans `pack_b` redondant ni verrou sur `C_part[s]`** : `SPLITK_C` fournit $S_K$ tampons de sortie partiels alignés sur `64 B`, `C_part[0 .. S_K-1]` (pour $M N \le 65536$, chaque tranche pèse au plus `256 KiB` et reste en L2/L3). Dès que $\lceil M / m_r \rceil \le 16$ et $S_K \cdot \lceil N / n_r \rceil \ge 2T$, l’ordonnanceur regroupe tous les micro-blocs de lignes d’une colonne dans une même tâche `(s, tile_n)` : le thread qui la prend **n’empaquette qu’une seule fois le panneau de colonnes `B` (`1.00×` sans redondance)** pour balayer toutes les lignes et réutilise `A` en L2 entre tâches de colonnes voisines de la même tranche, sans aucun verrou ni addition atomique.
2. **Accumulation continue multi-blocs en registres via `BRGEMM` émis en C11 pur** : `jit_emit_brgemm_kernel` génère un micro-noyau JIT prenant les listes de pointeurs `(a_batch[], b_batch[], depths[], batch_len)` (avec lots bornés par `A_batch + B_batch ≤ 512 KiB` pour résider en L2 privé). Le code machine consomme plusieurs sous-panneaux de profondeur à la suite **en conservant les accumulateurs (`zmm0..15` en `8×32`, jusqu’à `zmm0..23`) uniquement dans les registres** avant une seule écriture dans `C_part[s]`. En revanche, sur les matrices carrées ou rectangulaires classiques, l’expérience témoin pré-correctif du Jeu A (`exp17/square`, à l’époque `KC=256`) a montré que fusionner de force des lots `2·KC` avec une barrière entre lots faisait perdre `4.46%–9.77%` face à `v16` sans barrière par pas ; `v17` conserve donc directement le moteur à vol de travail et double slot de `v16` sur le chemin 2D normal, obtenant en Jeu B (`KC=512`) une équivalence à `±0.04%` sur les 4 matrices carrées testées (`1161.06 GFLOPS` à `N=2048`).
3. **Réduction vectorisée en une passe avec fusion d’épilogue** : après une unique barrière parallèle, les 16 cœurs se répartissent $C$ par lignes ($M \ge T$) ou par colonnes ($M < T$), appellent une fonction vectorisée `target("avx512f")` / `target("avx2,no-avx512f")` qui additionne séquentiellement `C_part[0 .. S_K-1]` et applique en une seule opération `alpha / beta / bias / ReLU` juste avant d’écrire le résultat final dans $C$.

![Principe du produit matriciel à réduction par lots BRGEMM (source : Georganas et al., High-Performance Deep Learning via a Single Building Block, arXiv:1906.06440, 2019, Fig. 2) : à gauche (a), plusieurs paires de sous-blocs sont accumulées dans les mêmes registres vers C_j sans écriture mémoire intermédiaire ; à droite (b), affectation des registres du micro-noyau à 32 registres vectoriels (note : le schéma original en ordre colonne charge un sous-vecteur de A et diffuse 6 scalaires de B, alors que notre micro-noyau JIT en ordre ligne charge en dual 2 vecteurs B et diffuse ligne par ligne les scalaires de A dans zmm0..15/23)](res/cpu-gemm-modern/georganas2019-brgemm-fig2.png)

<details>
<summary>Précisions : pourquoi Split-K réduit via des tranches dédiées C_part[s] plutôt que par addition atomique flottante sur C</summary>

Sur GPU ou dans certains codes multithread simples, la réduction sur 16 cœurs d’un `Split-K` additionne directement sur `&C[i * ldc + j]` par addition atomique flottante. Sur CPU x86, il n’existe aucune instruction atomique vectorielle 512 bits sur flottants : chaque écriture doit retomber sur une boucle scalaire `lock cmpxchg` (CAS). Trois pénalités majeures s’ensuivent : ① chaque stockage vectoriel `ZMM` se décompose en 16 opérations de verrouillage de bus scalaires CAS avec contention inter-CCD sur les lignes de cache de la petite matrice $C$ ; ② l’ordre aléatoire des succès CAS d’une exécution à l’autre, combiné à la non-associativité de l’addition IEEE-754 ($(a + b) + c \neq a + (b + c)$), fait dériver les bits faibles du résultat et détruit la reproductibilité ; ③ aucune tâche ne sait qu’elle est la dernière à ajouter sa contribution, empêchant la fusion sur place de `bias + ReLU`. Réduire des tranches `C_part[0 .. S_K-1]` alignées sur `64 B` dans l’ordre déterministe `s = 0 .. S_K - 1` par vecteurs pleins garantit une reproductibilité bit à bit tout en fusionnant l’épilogue en une passe.

</details>

#### Cas B : amplification de bande passante par empaquetage peu réutilisé sur matrices larges en $N$ et minces en $M$ (`Column-SUP`)

Considérons un autre profil courant de décodage : `M=16, N=4096, K=4096` (porte FFN ou projection de vocabulaire d’un LLM, `alpha=1, beta=0`). En colonnes, cette forme offre $4096 / 32 = \mathbf{128 \ge 2T = 32}$ micro-panneaux, largement de quoi occuper les 16 cœurs physiques par simple découpage horizontal (bien qu’elle satisfasse aussi la seconde condition `Split-K` $\lceil M / m_r \rceil = 2 < 16$ et $M N = 65536$, évitant ainsi les coûts d’empaquetage et de réduction de `Split-K`). Pourtant, passer par le chemin empaqueté à 5 boucles plafonne un peu plus de 200 GFLOPS, soit moins d’un cinquième du pic.

Le bilan du trafic cache explique cette chute : les poids $B$ (`4096 × 4096`) occupent **`64 MiB`**. Sur une grande matrice carrée ($M = 4096$), lire `64 MiB` de $B$ puis les réécrire dans `B_c` s’amortit sur $\lceil 4096 / 8 \rceil = 512$ micro-blocs de lignes (`0.2%` de surcoût). À $M = 16$, relire `64 MiB` à grand pas de lignes, les écrire dans `B_c` (`64 MiB`), puis les relire dans le micro-noyau génère au moins `192 MiB` de trafic cache (plus de 3 fois la lecture directe sur place de `64 MiB`) **pour seulement `2` micro-blocs de lignes avant rejet définitif** ; de plus, `pack_b` parcourt verticalement des centaines de lignes espacées de `4096 × 4 B = 16 KiB` (4 pages mémoire par ligne), dépassant aussitôt les 72 entrées du L1 DTLB.

D’après ce bilan, `v17` évalue `jit_mt_can_col_sup` avant `Split-K` : dès que `alpha == 1.0f && beta == 0.0f` (avec éventuels `bias / ReLU`), $M \le 3 \cdot m_{r,\text{sup}} = 18$ et $\lceil N / n_r \rceil \ge 2T$, le moteur bascule vers **`Column-SUP`, calcul direct par colonnes sans aucune barrière dans la boucle de calcul** (notons qu’en AVX2 pur avec $n_r = 16$, `N = 512` possède déjà `32 = 2T` micro-panneaux : les formes `1×512×4096` et `4×512×8192`, qui passent en `Split-K(sk=2)` en AVX-512, sélectionnent automatiquement `Column-SUP` sans empaquetage en AVX2) :

- **Zéro `pack_b`, zéro barrière par pas** : les 16 cœurs se partagent directement les micro-panneaux de colonnes sur $[0, N)$ et terminent chacun leur part en autonomie, avec **0 écriture `pack_b` et 0 barrière de pas dans la boucle chaude**. Chaque cœur traite des sous-bandes d’au plus 8 micro-panneaux (`256` colonnes) sur tout $K$, gardant le bloc de sortie courant $C_{\text{band}}$ ($16 \times 256 \times 4\text{ B} = \mathbf{16\text{ KiB}}$) dans ses caches locaux L1d/L2 ;
- **Pas de profondeur adaptatif `kc_sup` calibré par la carte `HM19`** : lors de la lecture directe de $B$, le choix de `kc_sup` arbitre entre la portée en pages du L1 DTLB et le nombre de lectures-écritures intermédiaires de $C_{\text{band}}$. Le balayage `HM19` (`kc_sup ∈ {16..256}`) fait apparaître une loi à deux régimes coupée à $m_{r,\text{sup}} = 6$ : pour $M \le 6$ (un seul micro-bloc de lignes, sans réutilisation verticale de $B$, par ex. `4×4096×8192`), **`kc_sup = 32`** est optimal (touchant `32–64` pages de `4 KiB` par pas, sous la limite des `72` entrées du L1 DTLB de Zen 4) ; pour $6 < M \le 18$ (`2–3` micro-blocs de lignes partageant chaque colonne de $B$, par ex. `16×3072×4096` ou `16×4096×8192`), monter à **`kc_sup = 256`** tient encore largement dans les `3072` entrées du L2 DTLB et le L2 privé tout en divisant par **`8`** les allers-retours sur $C_{\text{band}}$, ce qui fait passer `16×3072×4096` de `584.6` à **`841.2 GFLOPS`** et porte `16×4096×8192` (`128 MiB` de poids) à **`503.2 GFLOPS`** (`2.82×` face à `v16` et `3.73×` face à `openblas_zen`).

### 2. Trois chemins de fusion d’épilogue contre double balayage complet de la matrice

Dans les couches denses ou projections d’attention des réseaux de neurones, le produit matriciel est immédiatement suivi d’un ajout de biais et d’une fonction d’activation :

$$
C_{i, j} \leftarrow \operatorname{ReLU}\!\left(\alpha \sum_{p=0}^{K-1} A_{i, p} B_{p, j} + \beta C_{i, j} + \text{bias}_j\right)
$$

Avec un `cblas_sgemm` standard, même complété par une passe OpenMP + SIMD optimisée à la main (ce que réalise exactement notre référence équitable `openblas_sgemm_ex` dans `src/ref_openblas.c` : appel à `cblas_sgemm` suivi d’un `#pragma omp parallel for schedule(static)` vectorisé en `AVX-512 / AVX2`), le processeur doit parcourir **deux fois toute la matrice de sortie $C$** : la première passe écrit toute la matrice $C$ (expulsant les premières lignes du L1d/L2 lorsque la matrice grandit), et la seconde région parallèle doit tout relire en registres, ajouter `bias`, appliquer `max(0, x)` et tout réécrire, avec une barrière globale supplémentaire entre les deux.

Notre moteur fusionne cet épilogue localement dans chaque branche d’exécution, en évitant le second passage sur toute la matrice :

**Voie 1 (chemin 2D empaqueté standard, fusion directe en registres dans `jit_emit_brgemm_kernel`)** : pour toutes les formes fusionnées de `v14` monocœur et les matrices carrées de `v17` multicœur (`512, 1024, 2048`), l’émetteur JIT insère juste avant l’écriture finale, selon le masque de bits `aux->flags`, jusqu’à quatre opérations vectorielles **directement sur les registres accumulateurs `zmm0..15/23` (ou `ymm0..11`) avant qu’ils ne quittent le cœur** :

1. Si `JIT_EPI_ALPHA` est actif sur cette passe (`alpha != 1.0f`), diffusion de `aux->alpha` et multiplication `vmulps` sur tous les accumulateurs ;
2. Si la passe doit accumuler l’ancien $C$ : lorsqu’une seule passe couvre tout $K$ et que `beta != 0.0f`, la mise à l’échelle par `beta` sur $C_{\text{old}}$ s’effectue directement en registres. Lorsque la profondeur traverse plusieurs tranches `KC`, pour éviter que des sommes partielles finies très grandes mais appelées à s’annuler (de l’ordre de `±2^127`) ne débordent en `Inf / NaN` si `alpha` était appliqué trop tôt, le calcul diffère systématiquement la multiplication par `alpha` jusqu’à la dernière passe de réduction : si `beta == 0.0f`, les sommes partielles non mises à l’échelle séjournent directement dans $C$ (sans jamais lire l’ancien $C$ à la première passe pour bloquer toute contamination par d’éventuels `NaN / Inf` préexistants) ; si `beta != 0.0f`, l’accumulation brute s’effectue dans le tampon isolé `SPLITK_C` avant de former $\alpha C_{\text{acc}} + \beta C_{\text{old}}$ à la dernière passe ;
3. Sur la **dernière passe de profondeur** (`last_p`) uniquement, chargement ou diffusion de `aux->bias_ptr` et `vaddps` si `PER_COL` ou `PER_ROW` est activé ;
4. Sur cette même dernière passe (`last_p`), si `SGEMM_ACT_RELU` est actif, comparaison `vmaxps` contre un registre mis à zéro (en plaçant le registre nul en deuxième opérande source pour rabattre les négatifs à `+0.0f` tout en normalisant `-0.0f` IEEE-754 en `+0.0f`), avant l’écriture finale unique dans $C$.

Sur ce chemin, hormis la lecture éventuelle du vecteur 1D `bias`, aucune passe supplémentaire n’est effectuée sur $C$.

**Voie 2 (`Split-K`) et Voie 3 (`Column-SUP` sur sous-bande chaude en cache)** : sous `Split-K`, la fusion s’effectue une seule fois lors de la réduction vectorisée finale de `C_part[0 .. S_K-1]` vers $C$. Sous `Column-SUP` (par ex. `16×4096×4096` avec `alpha=1, beta=0, M=16≤18`), chaque cœur exécute d’abord `uk->sup` sur tout $K$ pour sa sous-bande courante (`16×256`, soit seulement **`16 KiB`**), puis appelle aussitôt `jit_mt_apply_band_epilogue` sur ces `16 KiB` encore chauds en L1d/L2 privé (le pas de ligne de `16 KiB`, multiple de `4 KiB`, crée un repliement de jeux dans le L1d à 8 voies dont l’excédent est absorbé par le L2 privé de `1 MiB`). On cumule ainsi la suppression du `pack_b` de `64 MiB` et l’élimination du rebalayage inter-cœurs sur les `256 KiB` de $C$ ainsi que de la seconde barrière (`750.7 GFLOPS` médians en inter-processus contre `146.1 GFLOPS` pour `openblas_zen` en deux passes, soit une accélération appariée de `5.09×`).

![Comparaison entre la référence non fusionnée à deux passes sur toute la matrice et les trois chemins de fusion locale d’épilogue de v17 : à gauche le schéma en deux passes écrit tout C en évinçant les caches locaux puis le relit et le réécrit (environ 3x de trafic logique sur C pour beta=0, médiane 146.1 GFLOPS pour Zen sur 16x4096x4096) ; à droite la fusion s’exécute directement dans les registres de la dernière passe BRGEMM, avant écriture lors de la réduction SIMD de Split-K, ou sur place dans les 16 KiB chauds en L1d/L2 de chaque sous-bande Column-SUP (750.7 GFLOPS, facteur 5.09x)](res/cpu-gemm-modern/gemm-epilogue-fusion-paths-fr.svg)

### 3. Pré-empaquetage de poids statiques, parcours serpentin sur L3 victime et écriture en flux sous quatre portes de garde (`v18`)

La dernière version, `v18` (`omp_prepack_nt`), vise deux scénarios de production : d’une part **réutiliser une même matrice de poids $B$ sur des milliers de requêtes d’inférence**, d’autre part **traiter de très grandes matrices dont le volume total dépasse largement les `64 MiB` de L3 bi-CCD** (`N = 4096..6144`, soit `192–432 MiB` pour les trois matrices).

#### Pré-empaquetage unique de poids statiques `sgemm_prepack_b`

En inférence en ligne, la matrice de poids $B$ reste constante. Réordonner des dizaines ou centaines de mégaoctets de $B$ à chaque requête tient uniquement au contrat sans état de l’interface en ligne. `sgemm_prepack_b(K, N, B, ldb, max_threads)` empaquette en parallèle l’intégralité de $B$ une seule fois au chargement du modèle, selon les paramètres `(nr, kc, isa)` résolus pour la machine, dans un tampon `mmap` anonyme persistant aligné sur `64 B` et encapsulé dans le descripteur en lecture seule `struct sgemm_packed_b`. Lors des appels suivants à `sgemm_compute_prepacked` :

- **Zéro copie `pack_b`, zéro synchronisation d’époque sur les panneaux** : tous les cœurs lisent directement par décalage dans `B_packed->data` (partage concurrent sûr entre plusieurs appelants). Une fois le pré-empaquetage effectué (tous les débits et accélérations ci-dessous portent sur la phase de calcul `sgemm_compute_prepacked`, hors chargement initial `sgemm_prepack_b`), la courbe indépendante à `16T` sur `N=2048` atteint **`1178.81 GFLOPS` (`95.89%` du pic théorique à 16 cœurs ; `1177.68 GFLOPS` médians en appariement inter-processus, soit `+4.53%` devant `openblas_zen` en ligne)** ;
- **Découpage adaptatif `kb_step` calibré sur le L2 pour libérer la bande passante sur matrices élancées** : même sans empaquetage, `Column-SUP` en ligne lisait la matrice $B$ d’origine avec des sauts de `16 KiB` entre lignes. Une fois $B$ pré-empaqueté en micro-panneaux contigus, dès que les conditions du chemin rapide multicœur sont réunies ($M \le 64$, $4 M K \le 512\text{ KiB}$ et $\lceil N / n_r \rceil \ge 2T$), `v18` parallélise par panneaux de colonnes sans aucune barrière : si la colonne ne compte qu’un micro-bloc de lignes ($M \le m_r$, comme `8×4096×4096`) ou si `beta != 0`, un unique `BRGEMM` sur tout $K$ effectue la réduction en flux (`8×4096×4096` atteint **`1070.40 GFLOPS`**, soit **`8.04×`** les `132.97 GFLOPS` d’`openblas_zen` en ligne) ; si plusieurs micro-blocs de lignes sont présents ($M > m_r$) avec `beta == 0, num_pc > 1` (`16×4096×8192` ou `32×4096×4096`), le moteur borne le lot de profondeur `kb_step` par `A_batch + B_batch ≤ 512 KiB` afin que le panneau pré-empaqueté de $B$ reste résident dans le L2 privé de `1 MiB` pendant le balayage de toutes les lignes, offrant **`+29.97%` à `+168.28%`** sur l’inférence en ligne de même configuration (respectivement **`4.92×` et `3.03×`** face à `openblas_zen` en ligne).

#### Parcours serpentin (Zig-Zag) au-delà des `64 MiB` de L3 victime

À `N = 4096..6144`, la somme des trois matrices dépasse les `64 MiB` du L3 bi-CCD. Un balayage unidirectionnel classique des blocs de lignes parcourt `ic = 0, MC, 2·MC, ..., M - MC` à la première itération de colonne ; arrivé au bas `M - MC`, le début `ic = 0` a déjà été évincé du L3 victime de `64 MiB`. Si la passe suivante repart aussitôt de `ic = 0`, la fin `M - MC` fraîchement descendue des L2 privés vers le L3 victime en est expulsée avant même d’être réutilisée, provoquant une perte totale de réutilisation entre passes.

Dès que $|A| + |B| + |C| > S_{L3,\text{total}}$ (`64 MiB` ici), `v18` bascule le parcours des blocs de lignes en **ordre serpentin (Serpentine / Zig-Zag) alternant sens direct et inverse** : `0 → I - 1` aux passes paires, `I - 1 → 0` aux passes impaires (sur les grandes tailles situées juste sous le seuil de `64 MiB` du chemin en flux ci-dessous, comme `N=3840`, le moteur sans barrière à double slot active directement `use_snake` pour inverser son curseur et atteint `1131.92 GFLOPS` sur 16 cœurs, soit `+1.91%` devant `openblas`).

#### Écriture en flux non temporaire en une passe sur tout $K$ sous quatre portes de garde (`vmovntps + sfence`)

Enfin, l’écriture des très grandes matrices en DRAM subit un surcoût de trafic bien connu sur x86 : **l’allocation en écriture (Write-Allocate) et les lectures d’appropriation exclusive (Read-For-Ownership, RFO)**.

Lorsque la matrice de sortie $C$ pèse `64–144 MiB` (`N = 4096..6144`, au-delà du L3), qu’elle est absente des caches à froid et que l’appel écrase intégralement son contenu (`beta == 0`), une écriture vectorielle ordinaire `vmovups` manquant une ligne de cache de `64 B` applique la politique Write-Allocate : le processeur **lit d’abord l’ancienne ligne depuis le niveau inférieur ou la DRAM (trafic de lecture RFO d’environ $4 M N$ octets dans un modèle idéal entièrement froid)**, la modifie en cache en la marquant sale, puis la réécrit en DRAM lors de son éviction (environ $4 M N$ octets en écriture). Dans l’hypothèse idéale d’un cache froid, écrire une matrice $C$ en écriture pure génère près de **$8 M N$ octets** sur le bus DRAM tout en polluant L2 et L3 au détriment de $A$ et $B$.

L’architecture x86 propose **l’instruction d’écriture non temporaire `vmovntps`** (Non-Temporal Store) qui regroupe les écritures dans le tampon de combinaison d’écriture interne (Write-Combining Buffer, WCB) et contourne les caches. Lorsque la ligne cible ne réside pas en cache et qu’une ligne entière de `64 B` est écrite de façon contiguë, cette voie évite l’allocation en lecture, ramène le trafic DRAM lié à $C$ froid d’environ $8 M N$ à **$4 M N$ octets** et épargne les caches de données (les mesures ci-après vérifient le déclenchement exact des portes de garde et l’impact de bout en bout, sans toutefois mesurer directement les octets RFO physiques sur les compteurs du contrôleur mémoire).

![Schéma matériel officiel de l’unité chargement/écriture LSU et du tampon de combinaison d’écriture WCB d’un cœur AMD Zen 4 (source : AMD Software Optimization Guide for the AMD Zen4 Microarchitecture, Publication 57647, Fig. 7) : les écritures vectorielles ordinaires passent par le cache L1 données de 32 KB avec allocation en écriture lors des défauts ; les écritures en flux vmovntps peuvent passer par le Retired Store Buffer à droite vers le Write Combining Buffer et rejoindre directement les niveaux inférieurs sans polluer L1d](res/cpu-gemm-modern/amd-zen4-sog-fig7-lsu-wcb.png)

Remplacer aveuglément `vmovups` par `vmovntps` dégrade toutefois souvent le débit de plus de `10%` ou déclenche des fautes d’alignement, car deux prérequis matériels stricts doivent être réunis :

1. Si la matrice tient en cache ($|C| < S_{L3}$), une écriture ordinaire conserve $C$ dans L3 pour l’opérateur suivant ; forcer `vmovntps` jusqu’à la DRAM pénalise la suite du calcul ;
2. **Conflit de résidence sur accumulations multiples** : si $K = 4096$ est découpé en 16 tranches de `KC = 256` qui lisent et écrivent $C$ successivement, les 15 premières passes ont déjà chargé et sali $C$ dans les caches. Émettre `vmovntps` uniquement sur la 16e passe oblige le matériel à maintenir la cohérence et à purger/évincer ces lignes déjà présentes, ce qui coûte souvent plus cher qu’un `vmovups` normal.

Pour garantir que `vmovntps` ne s’active qu’en flux pur sans résidence préalable en cache, `v18` impose **quatre portes de garde strictes** combinées à une réduction `BRGEMM` sur tout $K$ en une seule passe :

- **Porte 1 (débordement de capacité)** : la taille de $C$ vérifie $4 M N \ge S_{L3,\text{total}}$ (`64 MiB` par défaut ici, soit $N \ge 4096$ en carré ; `N = 3840`, soit `56.25 MiB < 64 MiB`, sert automatiquement de témoin négatif hors flux ; surchargeable par `SGEMM_NT_THRESHOLD_BYTES` pour les contrôles) ;
- **Porte 2 (passe unique sur tout $K$ sans résidence)** : `beta == 0.0f`, nombre de tranches de profondeur `k_chunks <= V18_MAX_K_CHUNKS (256)`, et rétrécissement dynamique de la largeur de macro-bloc $n_{c,\text{nt}}$ sous un budget de `6 MiB` par L3 de domaine (donnant ici par défaut en AVX-512 **`NC_nt = 384 / 288 / 256`** pour $K = 4096 / 5120 / 6144$). Ainsi, `B_c` complet sur tout $K \times n_{c,\text{nt}}$ ($\le 6\text{ MiB}$) tient dans le L3 du domaine et une bande de micro-bloc $m_r \times K$ ($\le 192\text{ KiB}$) tient dans le L2 privé ; `BRGEMM` exécute alors `batch_len = total_pc_steps` **en réduisant tout $[0, K)$ dans les registres en une seule passe**, si bien qu’aucune ligne de $C$ n’entre en cache avant l’écriture finale `vmovntps` ;
- **Porte 3 (pleine largeur de ligne)** : activée uniquement sur les blocs de colonnes complets internes (`JIT_COL_FULL`, écrivant d’un coup une ou deux lignes entières de `64 B` pour saturer le WCB) ; les colonnes résiduelles plus étroites que `NR` à droite retombent sur les écritures masquées normales ;
- **Porte 4 (alignement complet sur ligne de cache de `64 B`)** : `vmovntps` exige l’alignement vectoriel, et même en AVX2 (`32 B`), un bloc aligné seulement sur `32 B` pourrait partager sa ligne de `64 B` avec une écriture ordinaire de queue de droite. `v18` vérifie donc bloc par bloc en AVX-512 comme en AVX2 que l’adresse de départ respecte `(c_tile & 63u) == 0` et, dès que le micro-bloc compte plus d’une ligne (`tile_rows > 1`), que le pas de ligne en octets vérifie `(ldc_bytes & 63u) == 0`, avant d’activer `JIT_EPI_NT_STORE`. Enfin, chaque thread ayant émis au moins une écriture non temporaire exécute `v18_sfence()` (`sfence` en ligne) avant de quitter la région parallèle, suivi d’une barrière mémoire globale sur le thread principal pour garantir la visibilité complète des écritures faiblement ordonnées du WCB avant le retour de fonction.

Pour ne jamais confondre les effets du pré-empaquetage, du parcours serpentin et de `vmovntps`, la même source `v18` expose aussi le point d’entrée témoin **`omp_prepack_nt+nont`**, strictement identique ligne pour ligne (`NC_nt` réduit, `BRGEMM` sur tout $K$ et parcours serpentin) à la seule exception de la désactivation de `vmovntps` au profit de `vmovups`, isolant ainsi à ordonnancement constant le gain net des écritures non temporaires.

### 4. Bilan expérimental complet à fréquence verrouillée et panneau interactif (`v17` et `v18`)

La figure suivante met en regard l’écrêtage de queue de `v16` en topologie asymétrique `8+2` et sous perturbation de `CPU 7` (à gauche), et la progression par paliers sur matrices élancées d’inférence sur 16 cœurs entre `OpenBLAS Zen`, `v16`, `v17` et le pré-empaquetage `v18` (à droite) :

![Comparaison débit et latence de queue en topologie hétérogène 10T (8+2) et sous perturbation monocœur à 16T (à gauche) et progression du débit sur matrices élancées d’inférence sur 16 cœurs d’OpenBLAS Zen à v16, v17 et v18 pré-empaqueté (à droite)](res/cpu-gemm-modern/data-modern-skinny-tail-fr.svg)

Voyons d’abord les résultats de `exp17` (Jeu B, `KC=512`) sur 12 paires indépendantes à `16T`, `2.401 GHz` pour 7 formes représentatives de décodage et de petits lots LLM (avec les branches routées automatiquement en AVX-512 par défaut et en AVX2 pur via `SGEMM_JIT_ISA=avx2`) :

| Forme élancée `M×N×K` | Routage auto `v17(512)` / `v17(AVX2)` | `v16` sans Split-K (GF) | Médiane `v17(512)` (GF) | `v17 / v16` `[IC 95%]` | `openblas` (512) | `openblas_zen` (AVX2) | `v17(512) / Zen` | `v17(AVX2) / Zen` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1×256×4096` | `Split-K (sk=4 / sk=2)` | 40.06 | **102.30** | **`2.56×`** `[+153.8%, +158.9%]` | 20.51 (`4.98×`) | 14.86 | **`6.90×`** | **`5.36×`** |
| `4×256×4096` | `Split-K (sk=4 / sk=2)` | 173.86 | **363.10** | **`2.11×`** `[+106.8%, +114.8%]` | 69.64 (`5.19×`) | 58.24 | **`6.24×`** | **`5.57×`** |
| `1×512×4096` | `Split-K (sk=2)` / `Col-SUP (kc=32)` | 60.58 | **117.89** | **`1.96×`** `[+92.6%, +99.1%]` | 29.33 (`3.98×`) | 27.18 | **`4.30×`** | **`4.94×`** |
| `4×512×8192` | `Split-K (sk=2)` / `Col-SUP (kc=32)` | 235.90 | **395.07** | **`1.66×`** `[+62.7%, +69.6%]` | 120.08 (`3.27×`) | 97.72 | **`4.06×`** | **`5.69×`** |
| `32×1024×4096` | `Split-K (sk=4, bandes col.)` | 371.00 | **848.64** | **`2.30×`** `[+126.9%, +132.2%]` | 488.38 (`1.73×`) | 343.11 | **`2.47×`** | **`2.03×`** |
| `4×4096×8192` | `Column-SUP (kc_sup=32)` | 104.85 | **151.10** | **`1.43×`** `[+41.9%, +43.8%]` | 80.97 (`1.81×`) | 82.56 | **`1.80×`** | **`1.68×`** |
| `16×4096×8192` | `Column-SUP (kc_sup=256)` | 176.96 | **503.23** | **`2.82×`** `[+179.8%, +185.0%]` | 191.81 (`2.61×`) | 133.62 | **`3.73×`** | **`2.82×`** |

Les trois campagnes portant sur la fusion d’épilogue, le pré-empaquetage des poids et l’écriture en flux au-delà de `64 MiB` de L3 donnent les résultats suivants :

| Dimension et famille de charge (`2.401 GHz`) | Implémentations, références et lot d’archives | Formes évaluées | Débits médians et gains appariés sur 12 paires `[IC 95%]` |
| --- | --- | --- | --- |
| `exp14 / exp17` fusion `bias + ReLU` vs deux passes sur matrice | `1T v14` vs `openblas / openblas_avx2` (A+B) ; `16T v17` vs `openblas / openblas_zen` (B) | `1T` : `{256, 512, 1024, 16×4096×512}` ; `16T` : `{512, 1024, 2048, 16×4096×4096}` | `1T` (fusion registres) : devant `openblas` sur **4/4 (`+4.20%..+19.50%`, et `+3.40%..+18.92%` avec `beta`)**, AVX2 pur devant sur 3 points et équivalent sur 1 (`+0.05%..+11.10%`) ; `16T` : `v17` sur `512/1024/2048` à `1080..1159 GF` (**`+42.20% / +11.72% / +3.12%`** vs `Zen`), et **`750.7 GF`** sur `16×4096×4096` (fusion sous-bande `Col-SUP`, **`5.09×` vs `Zen`, `3.18×` vs `openblas`**) |
| `exp18` accélération par pré-empaquetage persistant (`16T`, hors `prepack_b` initial) | `v18_prepack` vs `omp_prepack_nt` en ligne et `openblas_zen` (Jeu B) | `{8×4096×4096, 16×4096×8192, 32×4096×4096, 512, 1024, 2048}` | Matrices élancées à **`1070.4 / 658.9 / 1114.5 GF`**, soit **`2.14× / 1.30× / 2.68×`** vs en ligne et **`8.04× / 4.92× / 3.03×`** vs `openblas_zen` en ligne ; carrées `N=1024 / 2048` à `1167.8 / 1178.5 GF` vs en ligne et **`1168.0 / 1177.7 GF`** vs `Zen` (`+13.48% / +4.53%`, courbe indépendante **`1178.81 GF`**) |
| `exp18` parcours serpentin > `64 MiB` L3 et ablation `vmovntps` à 4 portes (`16T`) | `v18 (omp_prepack_nt)` vs témoin `v18+nont` vs `openblas / openblas_zen` (`3840/4096` B, `5120/6144` et `Zen` A) | `N ∈ {3840 (sous seuil 56.25 MiB), 4096, 5120, 6144}` | Sous seuil `N=3840` (`0` appel NT, double slot serpentin) à **`1131.9 GF`** (**`+1.91%`** vs `openblas`) ; au-dessus du seuil `N=4096..6144` équivalent à `openblas` (`+0.06%..+0.65%`), gain propre de `vmovntps` face au même ordonnancement en écriture normale de **`-0.11%..+0.22%`** (tous équivalents ; moyenne géométrique sur 6 tailles de `HM20` à `NC_nt=512` fixé de `+0.47%`), témoin bloqué `beta=1` à `+0.00%` |

Deux phénomènes distincts méritent d’être séparés dans cette dernière ligne (le compteur atomique `v18_nt_calls` de `bench` et `exp_modern_patch_verify.sh` confirme bien l’activation des portes de garde : `0` appel en flux pour `N=3840` et pour `beta=1`, contre `24` appels réguliers pour `N=4096, beta=0`, sans mesure matérielle directe des octets RFO au contrôleur DRAM) :

1. **Pourquoi l’ablation à variable unique (`omp_prepack_nt` vs `omp_prepack_nt+nont`) à ordonnancement constant ne montre-t-elle qu’un écart de `-0.11%` à `+0.22%` sur `N=4096..6144` (totalement dans la bande d’équivalence `±1%`) ?** Calculer l’intensité arithmétique rapportée à l’écriture de $C$ explique aussitôt l’ordre de grandeur : une multiplication carrée effectue $2 N^3$ FLOP pour une écriture unidirectionnelle de $C$ en FP32 de $4 N^2$ octets, soit une **intensité arithmétique par octet écrit dans $C$ de $\mathrm{AI}_C = \frac{2 N^3}{4 N^2} = \frac{N}{2} = \mathbf{2048..3072\text{ FLOP/B}}$ (`8192–12288` opérations flottantes par `float` écrit)**. À `~1100 GFLOPS` sur 16 cœurs, `N=4096` dure environ `124 ms` ; même en économisant théoriquement une lecture Write-Allocate de toute une matrice froide $C$ de `64 MiB` (soit environ $64 \times 2^{20} / (60 \times 10^9) \approx 1.1\text{ ms}$ à `60 GB/s` de bande passante DRAM, le gain effectif dépendant en outre de la résidence réelle des lignes et de l’occupation du WCB), le gain théorique maximal bout-en-bout est d’environ `0.9%` (moins de `1%`). C’est sur les opérateurs à faible intensité arithmétique (addition de matrices, LayerNorm ou projections à $K$ très court) que la suppression du trafic RFO par écriture non temporaire peut apporter un gain plus important.
2. **Pourquoi `v18` en ligne dans le Jeu A reste-t-il `3.57%–3.91%` derrière `openblas_zen` sur `N=4096..6144` ?** Cet écart ne vient pas de `vmovntps` (équivalent à `+nont`), mais de la Porte 2 qui, pour garantir une réduction complète de $K$ en une passe sans résidence de $C$ en cache, resserre le macro-bloc de colonnes de `NC=1536` (chemin normal à double slot) vers `NC_nt = 384 / 288 / 256` et ajoute une synchronisation entre lots de colonnes : le surcoût de découpage des bandes étroites dépasse la milliseconde théoriquement récupérable en bande passante à si haute intensité arithmétique. Documenter cette limite permet de distinguer la validité d’un mécanisme matériel de l’ampleur de son impact bout-en-bout.

Le panneau interactif ci-dessous regroupe les courbes de débit de `v14` à `v18` à `16T` et `1T`, 9 séries d’intervalles appariés modernes, les quantiles de queue `p50 / p99` sous perturbation de `CPU 7` et 8 cartes de chaleur représentatives :

![Panneau interactif des mesures à 2.401 GHz du moteur moderne C11 JIT, vol de travail sans verrou, matrices élancées et pré-empaquetage des poids (v14–v18)](res/cpu-gemm-modern/wave4-modern-jit-runtime-fr.html)

<details>
<summary>Afficher : commandes sur console texte dédiée à 2.401 GHz pour reproduire la suite moderne de six heures et la suite de vérification ciblée</summary>

Après passage en console texte sans bureau graphique (par ex. `Ctrl+Alt+F3`), avec batterie pleine (`BAT1/status = Full`) et alimentation secteur branchée, les campagnes à fréquence fixe s’exécutent dans le répertoire local `cpu-sgemm`. Le **Jeu A** (`modern_suite/20261212-074532`) archive la base en cinq phases et les 21 cartes de chaleur avant correctifs (`KC=256` par défaut en multicœur) ; après intégration des correctifs `KC=512`, `kc_sup` adaptatif, `Split-K` pour `M=32` et découpage L2 du pré-empaquetage, les empreintes SHA-256 des sources de l’arbre courant correspondent exactement au **Jeu B** (`modern_patch_verify/20261212-205304/provenance.txt`). Le script 2 reproduit directement tous les résultats du Jeu B sur l’arbre actuel, tandis que le script 1 relance la suite complète en cinq phases avec les paramètres optimisés :

```bash
cd /home/jianyeshi/Note/Tutorials/cpu-sgemm
sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh

# 1. Suite moderne complete en cinq phases : recherche de parametres, ablations (S1/S2/S3), PMU et cartes de chaleur (~5.3 heures)
./scripts/measure.sh ./experiments/run_modern_suite.sh

# 2. Suite de verification ciblee KC=512 / Column-SUP adaptatif / Split-K M=32 / decoupage L2 pre-empaquete (~24 minutes, correspond a l'arbre courant et au jeu B)
./scripts/measure.sh ./experiments/exp_modern_patch_verify.sh

sudo ./scripts/restore_env.sh
```

Les deux archives verrouillées et leurs manifestes complets d’empreintes (`provenance.txt`) sont stockés sous `results/<host>/modern_suite/<timestamp>/MODERN_OVERVIEW.md` et `results/<host>/modern_patch_verify/<timestamp>/PATCH_VERIFY_OVERVIEW.md`.

</details>

## Synthèse de la lignée `v0` → `v18` et extension aux instructions basse précision et matricielles

Sur l’ensemble des dix-neuf versions progressives des deux parties (`v0` à `v18`), sans appeler aucune bibliothèque de calcul externe ni aucun assembleur tiers, nous sommes partis de trois boucles imbriquées en 15 lignes (`0.20 GFLOPS` sur un cœur) et n’avons introduit à chaque palier qu’une modification minimale ciblant le goulot physique mis en évidence au palier précédent, pour aboutir sur ce processeur bi-CCD à 16 cœurs verrouillé à `2.401 GHz` à un moteur adaptatif complet en C11 pur :

| Phase d’évolution | Versions | Goulot matériel / système ciblé | Mécanisme technique introduit | Jalon représentatif à `2.401 GHz` |
| --- | --- | --- | --- | --- |
| Déblocage mémoire monocœur | `v0 → v4` | Conflits d’ensembles sur colonnes de `B`, chaîne de réduction sérielle, relectures de `C` et défauts TLB | Permutation `ikj`, tuilage 3D L2, accumulation `8×8` en registres, empaquetage contigu GotoBLAS | `N=2048` porté de `0.2037` à `61.01 GFLOPS` (**`299.5×`**) |
| Modélisation microarchitecturale monocœur | `v5 → v9` | Saturation de la file de chargement, débordement par diffusion anticipée, copies de bordure sur pile et saturation de l’ordonnanceur flottant par les FMA en deux temps | Modèle analytique de l’intérieur vers l’extérieur, `6×16` avec barrière de compilation sans instruction machine supplémentaire, `4×32` AVX-512 en deux temps + masques `__mmask16` | `73.28 GFLOPS` en monocœur (`95.4%` du pic), sans écart net face à l’assembleur à paramètres égaux |
| Modélisation statique multicœur et bi-CCD | `v10 → v13` | Cœurs oisifs par vagues 1D, `pack_a` redondants aux frontières 2D, `B_c` et barrières partagés entre CCD | Contraction de `MC` (`MC=16`), partitionnement par colonnes selon les domaines L3/CCD, `TEAM_B` local et barrière atomique intra-domaine | **`1122.47 GFLOPS`** à `N=2048` sur 16 cœurs (montée `15.31×`, `91.3%` du pic) |
| Détection C11 pur et JIT à l’exécution | `v14 → v15` | Non-portabilité des paramètres hors ligne, `SIGILL` inter-ISA, surcoût d’empaquetage des petites tailles et asymétrie impaire | Hôte sans VEX (`CPUID/XGETBV/sysfs`), solveur bi-régime (`KC=512` multicœur) + micro-étalonnage `ABBA`, JIT `W^X`, chemin direct `SUP` et coupe par lignes du panneau frontière | `SUP` monocœur à **`64.42–74.98 GFLOPS`** (jusqu’à `97.6%` du pic) ; `N=2048` 16 cœurs à **`1152.98 GFLOPS`**, correction de `N=32/64` et du `16:17` |
| Suppression des doubles barrières et charges modernes | `v16 → v18` | Attente aux barrières sur cœurs ralentis, cœurs oisifs et empaquetage peu réutilisé sur matrices élancées, deux passes d’épilogue et réempaquetage répété des poids | Double slot `B_c[2]` + automate Epoch 3 états + vol inter-CCD, `BRGEMM + Split-K` / `Column-SUP` adaptatif, fusion multi-chemins, pré-empaquetage découpé L2 et `vmovntps` à 4 portes | **`1159.5–1161.1 GFLOPS`** en ligne sur 16 cœurs, **`p99` réduit de `44.5%–46.1%` (facteur `1.80× / 1.86×`)** ; **`1.80×–6.90×` vs `Zen`** sur matrices élancées en ligne, **`8.04×`** pré-empaqueté et **`1178.81 GFLOPS` (`95.9%` du pic)** sur matrice carrée |

Cette architecture associant **modélisation analytique à trois niveaux, détection matérielle avec micro-étalonnage, JIT `W^X` en C11 pur et vol de travail cloisonné par domaine** s’étend naturellement au-delà de FP32 vers les instructions de produit scalaire basse précision et les unités matricielles 2D :

- **Extension aux produits scalaires `BF16 / INT8` (`AVX512-BF16`, `AVX512-VNNI / AVX-VNNI`)** : les instructions `vdpbf16ps` (produit scalaire de paires `BF16` accumulé en `FP32`) et `vpdpbusd` (produit scalaire de 4 paires `u8 × s8` accumulé en `i32`, sémantique partagée entre `AVX512-VNNI` 512 bits et `AVX-VNNI` codé en `VEX` 128/256 bits) reposent elles aussi sur l’accumulation de produits extérieurs en registres vectoriels. La structure externe de tuilage en caches et d’ordonnancement multicœur reste inchangée, l’adaptation se concentrant sur deux points : réorganiser `pack_a / pack_b` en **K-pair (2 `BF16` regroupés en `32 bits`) ou K-quad (4 éléments 8 bits entrelacés en `32 bits` selon la disposition VNNI, avec remplissage à zéro en fin de $K$)**, et substituer l’instruction de produit scalaire dans `jit_x86.c` avec prise en charge des décalages de point zéro, de la déquantification en épilogue et du ratio de registres.

![Schéma de l’instruction x86 VNNI de produit scalaire sur quadruplets basse précision (source : Intel 64 and IA-32 Architectures Optimization Reference Manual, Vol. 1, Fig. 8-1) : VPDPBUSD d’AVX512-VNNI 512 bits multiplie et somme par paquets de 4 paires adjacentes u8 x s8 (entrelacement K-quad) directement vers l’accumulateur i32 cible, en évitant la séquence classique VPMADDUBSW (avec saturation signée sur 16 bits) + VPMADDWD + VPADDD](res/cpu-gemm-modern/intel-opt-fig8-1-vpdpbusd.png)

- **Extension aux instructions matricielles 2D (Intel `AMX` / ARM `SME`)** : sur des architectures dotées de registres de tuiles 2D (tels les 8 registres `TMM0–TMM7` de `1 KiB` d’Intel `AMX`, où `tdpbf16ps` multiplie-accumule `16×32 × 32×16`), le matériel prend en charge le réseau de produits extérieurs le plus interne (ce qui impose de reconcevoir le micro-noyau autour des `8` registres Tile, du bloc de configuration `LDTILECFG`, de la limite de `16` lignes × `64 B` utiles par tuile et de l’enjambée mémoire `stride`). Tout l’étage supérieur (**modélisation de capacité L2/L3, pré-empaquetage de poids au format VNNI/Tile, isolement par domaines de cache CCD/NUMA, vol de travail cloisonné, parallélisme `Split-K` et fusion d’épilogue avant écriture**) se transpose directement sur les principes et la structure d’exécution établis ici.

![Évolution de l’organisation des registres entre micro-noyau à produits extérieurs vectoriels SIMD 1D et micro-noyau à tuiles matricielles 2D Intel AMX (source : Georganas et al., Tensor Processing Primitives, Frontiers in Applied Mathematics and Statistics 2022 / version étendue arXiv:2104.05755v4, Fig. 2) : à gauche et au centre, réseaux d’accumulateurs vectoriels 1D à 32 registres (AVX-512) et 16 registres (AVX2) ; à droite, exemple à 8 registres Tile 2D sur Intel AMX (Tile 0..3 portant les accumulateurs de sortie, Tile 4..5 et Tile 6..7 chargeant les sous-panneaux 2D de A et B)](res/cpu-gemm-modern/georganas2021-tpp-fig2-simd-vs-amx.png)

## Références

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
11. Dépôt du projet (base statique `v0`–`v13` sur la branche `main`, moteur moderne `v14`–`v18` et suite expérimentale à fréquence verrouillée dans l’arbre local `cpu-sgemm/` en attente de synchronisation) : [github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm](https://github.com/hibouwu/TutorialsWeb/tree/main/cpu-sgemm).
