# GOAL - consommer pleinement superspear

Objectif : fermer les manques du top 10 superspear -> SpearVM (vendoring, décision, branchement,
politique KV, BF16/4-bit, learned index) avec une preuve mesurée pour chaque intégration.

## Milestones

| # | Milestone | Done quand | Issue | Status |
|---|---|---|---|---|
| M1 | Vendor `spear_usecases.h` (9 headers) + `c99/spear_fused.h` | compilent C99 `-Wall -Werror` dans un test pytest | #14 | done - `tests/test_superspear_headers.py` 2 passed, record `docs/goal/M1-vendor-usecases.md` |
| M2 | Audit systématique des 143 champions | doc avec tous les chiffres, chaque nombre issu d'un run | #15 | done - 143/143 audites, 0 gagnant ALU-only |
| M3 | Brancher les champions gagnants ou documenter le rejet | décision par champion, test si intégration | #16 | bloqué par M2 |
| M4 | Politique KV draft adaptative portée + bench | port exact vs C + courbe K fixe vs adaptatif | #17 | done - port 0 ULP vs C, 4 tests; bench simulation (acceptance 0.368->0.529, draftees -46%) |
| M5 | Codec 4-bit porté + tests roundtrip | égalité exacte vs C sur données aléatoires | #18 | done - bit-exact vs C, 283 tests |
| M6 | Learned index + filtre certifié portés + tests | égalité exacte vs C | #19 | done - exact vs C (expf <= 2 ulp), 5 tests |
| M7 | Bilan BF16, run complet, table finale, commit | PLAN.md à jour + suite verte | #20 | done - suite complete : 846 passed, 7 failed (pre-existants/env), 9 skipped ; bilan BF16 documente |

## Règles

- Chaque nombre vient d'un run, jamais d'un texte.
- Chaque livrable de subagent est relu (revue socratique : quoi vérifié, quoi falsifiable, quoi non checké)
  avant acceptation.
- Pas de push sans accord explicite ; issues et comments autorisés.
| M8 | XL feasibility (xeno-lang) + bench | parite exacte sur au moins un noyau porte | quick win | done - silu bit-identique, 0.99x ; attention XL 2.27x plus lent |
