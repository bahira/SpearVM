# 🏆 SPEAR — Championnes accuracy & speed

Répertoire des meilleures formes fermées (100 % ALU, aucune transcendance)
découvertes dans l'écosystème SPEAR (SpearVM + spear-fable + superspear),
avec leurs métriques mesurées et les lieux d'intégration.

**Convention** : `L-inf` = erreur maximale absolue vs référence IEEE, mesurée
sur grille dense indépendante ; `MSE` = erreur quadratique moyenne.

---

## GELU — 3 variantes (SpearVM)

`GELU(x) = 0.5·x·(1+erf(x/√2))`, référence exacte.

| Variante | Forme | L-inf | MSE | Ops | Utiliser pour |
|---|---|---|---|---|---|
| `gelu` v1 | `0.997729·(x·clip(0.306923x+0.501,0,1.002)) − 0.004004` | 7.97e-2 | 5.3e-4 | 3 mul + clamp | héritage (paper 1) |
| **`gelu_quintic`** v2 | `t=clip(0.200055340257x+0.5,0,1)` ; `x·t³(6t²−15t+10) − 0.01104961` | 1.74e-2 | 1.3e-4 | 5 mul, **0 div** | **le + rapide**, kernel fuse |
| **`gelu_erf`** | `0.5·x·(1+erf_v2(x/√2))`, erf_v2 = rationnel `x·P(y)/D(y)` | **2.05e-5** | **8.3e-11** | Horner 5/6 + 1 div | **le + précis** (training, backprop) |

- `gelu_quintic` : forme smoothstep quintique certifiée — L-inf bornée sur R
  (queue gauche sature à `−0.01104961`, droite suit `x`).
- `gelu_erf` : réutilise l'`erf_v2` de SpearVM (max_err 2.3e-5) — **850× plus
  précis que le quintique** pour un coût arithmétique marginal (division +
  Horner, masqué à l'échelle batch par la bande passante mémoire).

**Bindings Python** : `spur_math.gelu(x)` / `spur_math.gelu_quintic(x)` /
`spur_math.gelu_erf(x)`.
**C** : `spur_batch_gelu[_quintic|_erf]`, `spur_k_gelu[_quintic|_erf]`.

---

## TANH — champion Pade [3/4] (spear-fable)

`tanh(x)` référence exacte. Forme : `(a·y + b·y³)/(1 + c·y² + d·y⁴)`,
`y = clamp(x, −4, 4)`.

| Coefficients | Valeur |
|---|---|
| `a` | 0.994894946 |
| `b` | 0.076611228 |
| `c` | 0.402171314 |
| `d` | 0.005670342 |

| Variante | Forme | L-inf (sur [-5,5]) | Gain |
|---|---|---|---|
| polynôme historique | `x/(1+0.856x²+0.037x⁴)` | 8.9e-1 | — |
| SpearVM [3/2] | `cn·(y+c3y³)/(b0+b2y²)`, clamp ±3 | 8.5e-3 | ×105 vs OLD |
| **`Pade[3/4]`** | ci-dessus, clamp ±4 | **1.56e-3** | **×5.4 vs SpearVM, ×571 vs OLD** |

Le Pade[3/4] est le champion **sur les deux critères** : il n'a qu'**une
division**, et son fit minimax direct sur les erreurs gauss/lorentz composées
le rend plus précis que la forme SpearVM [3/2] sans sacrifier la vitesse.

**C** : `fast_tanh_avx` / `fast_tanh_scalar` dans `kernels/spear_avx_emb.c`.
**GPU** : `TanhALU` dans `examples/train_gpu_pipeline.py`.

---

## Fonctions dérivées (du Pade[3/4], testées)

| Fonction | Construction | L-inf | Gain vs avant |
|---|---|---|---|
| **SigmoidALU** | `0.5 + 0.5·tanh(x/2)` | 7.8e-4 | ×5.4 |
| **SiLUALU** (Swish) | `x·sigmoid(x)` | 9.3e-4 | ×27 |
| **gauss** (kernel AVX) | `tanh(0.6x)` | 1.56e-3 | ×571 |
| **lorentz** (kernel AVX) | `1/√(1−0.8·tanh(0.5x)²)` | 3.6e-3 | ×347 |

---

## Compromis speed vs accuracy (règle pratique)

| Activation | **Meilleur accuracy** | **Meilleur speed** | Choix |
|---|---|---|---|
| **GELU** | `gelu_erf` (2.05e-5) | `gelu_quintic` (0 div, 5 mul) | training/backprop → erf ; kernel fuse → quintic |
| **Tanh / Sigmoid / SiLU** | **Pade[3/4]** (1.56e-3) | **Pade[3/4]** (1 div) | Pade[3/4] domine les deux |

> Mesure throughput (batch AVX2, min-of-N, VM 2 cœurs partagés) : le surcoût
> de `gelu_erf` vs `gelu_quintic` est dans le bruit (−17 % à +21 % selon le
> run, moyenne ≈ 0) à l'échelle batch ; à taille cache, surcoût médian ~20 %.
> Le gain de précision ×850 est donc quasi-gratuit en débit best-case.

---

## CHAMPIONS v3 (2026-12-23) — défauts asymptotiques corrigés

Audit indépendant float64/float32 (grilles ±1000, re-vérifié localement avant
intégration) : les champions v2 ont **3 invariants cassés non documentés**.

| Défaut v2 | Manifestation | Preuve mesurée |
|---|---|---|
| `SiLUALU` = `x·sigmoid(x)` avec Pade[3/4] clamp ±4 | diverge **O(|x|)** hors ±5 car `1−f(4)=4.1e-4 ≠ 0` | L∞ = 2.05e-2 à ±100, **2.05e-1 à ±1000** |
| `gelu` v1 | dérive linéairement x>0 (`0.997729×1.002 = 0.99972 ≠ 1`) | L∞ = 7.97e-2 dès ±50, croît |
| `gelu_quintic` v2 | biais queue gauche `−0.01104961` ⇒ GELU(−∞) ≠ 0 | vérifié : `g(−50)−GELU(−50) = −0.01104961` |

### Nouveaux champions (même coût ALU, drop-in)

| Champion | Coût | f32 L∞ tanh(ℝ) | f32 SiLU L∞[-1e3,1e3] | f64 min-diff |
|---|---|---|---|---|
| `fast_tanh_free_c4` (FREE) | 1 div, clamp ±4 | **4.195e-4** (×3.72 vs 1.562e-3) | 2.10e-1 diverge | +5.0e-9 |
| **`fast_tanh_lock_c4` (LOCK)** | identique | **6.708e-4** (×2.33) | **2.683e-3 borné ℝ (×76.6)** | +5.4e-8 |

LOCK = endpoint locked `f(±4)=±1` exact (plancher minimax théorique
`1−tanh(4)=6.707e-4` atteint) ⇒ SiLU/Sigmoid/gauss **bornés sur ℝ**.
Trade-off : `lorentz` 3.0e-3 → 5.97e-3 (erreur à x=8 amplifiée par 1/√(1−0.8t²)) ;
garder v2 uniquement si lorentz prime. FREE garde gauss 4.195e-4 (×3.72).

Coefficients LOCK : a=0.997785089857 b=0.077401669379 c=0.405481709821 d=0.005691952510
Coefficients FREE : a=0.998287988724 b=0.079415299605 c=0.408552951967 d=0.006026139658

### GELU deg-5 exact-tail (bias=0, 0 div, +1 FMA vs quintic v2)

`t=clip(0.1809423727x+0.5000047449,0,1)` ;
`x·t·(c1+t·(c2+t·(c3+t·(c4+c5·t))))`, c1..c4 = 0.3209690769, −3.8141810896,
22.0466862069, −29.2556374973 et **c5 = 1−(c1+c2+c3+c4) = 11.7021633031
(somme exacte 1 ⇒ queues exactes)**.
**f32 L∞(ℝ) = 7.90e-3 (×2.21 vs 1.742e-2), MSE[-10,10] = 8.22e-6 (×15.5),
f32(−100)=−0.0 exact, f32(+100)−100 = −2.3e-5** — queues exactes GELU(±∞).
Contrôle négatif f32 : gigue division 2 ULP près de y≈3.8 sur les 3 formes ;