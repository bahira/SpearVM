# Audit f32 du training : fuite f64, backward scalaire, seuil OpenMP

Date : 2026-12-16. Branche : `audit/f32-training`. Auteur : audit automatise
(agent) sur une station Windows x86-64 (i7-7660U, AVX2 sans AVX-512).

## Méthode

1. Lecture des noyaux (`src/spur_kernels.c`, `spur_math/`), des tests et de la CI.
2. Fuzz des noyaux contre numpy sur des tailles arbitraires (queues SIMD) :
   `tests/test_fuzz_shapes.py` (matmul f32/f64, GEMM+GELU fusionnée, poids
   pré-packés, `gelu_backward` contre différences finies).
3. Mesures A/B avant/après sur la même machine, plus un bench reproductible
   (`examples/bench_audit.py`) exécuté par la CI sur `master` et sur la branche,
   même runner, même job (`bench-ab` dans `.github/workflows/audit.yml`).

## Constat 1 : le MLP « f32 » calculait en f64

`SpearMLP(dtype=float32)` documente « tout en float32 », mais `gelu_erf` est un
noyau f64 : après la première couche cachée toutes les activations et
pré-activations passaient en float64, doublant la mémoire et divisant la largeur
SIMD par deux pour toutes les GEMM suivantes.

Preuve (avant) : `dtype activations = [float32, float64]`, logits float64.
Correctif : une ligne dans `spur_math/nn.py` (`gelu_erf(T).astype(self.dtype)`).
Preuve (après) : `dtype activations = [float32, float32]`, couvert par la ligne
`dtype` du bench et par les tests existants (`test_nn_mlp.py`, gradcheck f64
inchangé car le cast y est un no-op).

## Constat 2 : `gelu_backward` était scalaire

Les deux variantes appelaient `gelu_erf_grad_d` élément par élément (branches +
division scalaires), et la variante f32 convertissait chaque élément en double.
C'est le noyau chaud du backward d'entraînement.

Correctif : boucles AVX2 vectorisées (Horner et dérivée de Horner vectoriels,
clamp |u|<=3.5, saturation identique au scalaire), queue scalaire conservée.
La variante f32 calcule désormais en float natif.

Vérification : erreur relative contre différences finies de `gelu_erf`
= 4.4e-10 (f64) et 1.7e-7 (f32) ; test permanent
`test_gelu_backward_matches_finite_differences` dans le fuzz.

## Constat 3 : fork/join OpenMP sur des tableaux trop petits

Mesuré sur `gelu_backward` f32 (bench local, machine chargée) : ~176 us à n=256
et ~230 us à n=1024, alors que le régime stable est 4.75 ns/elt à n=65536.
Le coût fixe de la région parallèle domine jusque vers n~16k.

Correctif : clause `if(n>SPUR_OMP_MIN)` (`SPUR_OMP_MIN = 16384`) sur les trois
noyaux chauds mesurés (`spur_batch_gelu_backward`, `_f32`, `spur_batch_gelu_erf`).
Sous le seuil : exécution séquentielle du même code.

## Mesures

CI (`bench-ab`, même runner ubuntu partagé, même job, min-of-N) :

| Mesure | master | branche |
|---|---|---|
| dtype activations MLP f32 | [f32, f64] | [f32, f32] |
| `train_step` [64,128,10] b=64 | 0.31 ms | 0.27 ms |
| `train_step` [64,128,10] b=256 | 1.01 ms | 0.99 ms |
| `gelu_backward` f32 n=8192 | 37.2 us | 20.4 us |
| `gelu_backward` f64 n=8192 | 37.0 us | 21.8 us |
| `gelu_backward` f32 n=256 | 12.6 us | 7.8 us |
| `gelu_backward` f32 n=16384 | 61.9 us | 21.4 us |
| `gelu_backward` f32 n=65536 | 210.4 us | 43.7 us |
| `gelu_erf` n=8192 | 21.4 us | 16.0 us |
| `gelu_erf` n=65536 | 102.3 us | 102.4 us |

Lecture honnête : le gain sur `train_step` de ce petit MLP est modeste (13 % à
b=64, 2 % à b=256) car le pas est dominé par les GEMM et l'overhead Python ; le
correctif f32 compte surtout à plus grande largeur/lot (f64 = moitié de la
largeur SIMD et double bande passante). Le backward vectorisé gagne 38-52 % sur
tous les n, et ~79 % à n=65536. À n=65536 `gelu_erf` ne gagne rien (régime
parallèle des deux côtés) : le seuil ne fait que retirer l'overhead sous 16k.

## Constat 4 : les tests AVX-512 tuaient le process au lieu de skipper

`test_matmul_f32_tail.py` force `SPUR_FORCE_AVX512` dans un process enfant sans
vérifier que le CPU supporte AVX-512 : SIGILL sur tout matériel sans AVX-512
(runners GitHub compris - la CI du repo les ignore en ne lançant qu'un
sous-ensemble des tests, mon job `suite` complet les a exposés).

Correctif : export C `spur_cpu_has_avx512()` (capacité matérielle, indépendante
de la variable d'environnement), liaison Python `_cpu_has_avx512`, et
`pytest.mark.skipif` sur les deux tests. Sur matériel AVX-512, ils tournent
toujours ; ailleurs ils sont signalés comme sautés, pas comme crash.

## Risques résiduels

- Les tests AVX-512 sont sautés sur cette machine et sur les runners CI
  actuels (CPU sans AVX-512) ; ils ne tournent que sur matériel compatible.
- La variante f32 du backward diffère de l'ancienne (qui calculait en double)
  de ~2e-7 relatif : négligeable pour l'entraînement, vérifié par les tests.
- Les runners GitHub sont partagés : les chiffres du bench A/B valent en
  comparaison relative master/branche mesurée dans le même job, pas en absolu.
- Seuil `SPUR_OMP_MIN` = constante unique : si un noyau change de coût par
  élément, remesurer avec `examples/bench_audit.py`.
- Défaut connexe observé hors périmètre : `python build_package.py` sur Windows
  ne copie pas les runtimes MinGW (libgomp, libgcc, libwinpthread) à côté du
  DLL alors que la CI le fait à la main ; sur une machine qui n'a pas le bin de
  MinGW dans le cache du loader, l'import échoue. Piste : les copier dans
  `compile_native()`.
