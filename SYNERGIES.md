# Ecosystem synergies

Four repositories, one pipeline: **superspear** *discovers* closed-form kernels, **SpearVM** *runs* them
on CPU, **brainlab** *measures* models honestly, **experiments** *publishes* every result.

```
superspear --(spear_champions.h)--> SpearVM --(artifacts)--> brainlab --(export_feed.py)--> experiments
     ^                                                                                          |
     +---------------------------- tools/ecosystem.py (links, claims, gaps, drift) <-----------+
```

## Top 10 must-have synergies (all implemented)

| # | Synergy | Where |
|---|---|---|
| 1 | **Champions as C99**: every single-variable SPEAR champion becomes a valid, gcc-checked `static inline` function | `superspear/scripts/gen-spearvm-header.mjs`, `include/spear_champions.h` (vendored in SpearVM) |
| 2 | **Champions drift guard**: which evolved kernels SpearVM does not document or ship, and is the vendored header stale | `SpearVM/tools/champions_sync.py` |
| 3 | **brainlab -> dashboard bridge**: validated artifacts become feed-shaped entries (merge needs a declared `brainlab` agent in the feed) | `brainlab/export_feed.py` |
| 4 | **Ecosystem manifest**: HEAD, size, languages, tests/CI/license per repo plus cross-mentions | `experiments/tools/ecosystem.py manifest` |
| 5 | **Cross-repo link checker**: broken relative links and inter-repo links | `ecosystem.py links` |
| 6 | **Unified claims index**: every TRUE / FALSE / UNVERIFIABLE / measured claim with file:line | `ecosystem.py claims` -> `docs/ecosystem/CLAIMS.md` |
| 7 | **Gap finder**: repos that never reference each other, missing LICENSE/CHANGELOG/SECURITY/CI, orphan docs | `ecosystem.py gaps` |
| 8 | **Result drift fingerprint**: sha256 of every result artifact (timestamps stripped) diffed against a baseline | `ecosystem.py drift --baseline` |
| 9 | **Weekly ecosystem CI**: checks out all four repos, runs the tools, uploads reports, fails on broken links | `experiments/.github/workflows/ecosystem.yml` |
| 10 | **Shared governance**: LICENSE / CHANGELOG / SECURITY filled in where missing, this map linked from every README | each repo |

## Still open (not done, honest list)

- `spear-kernels` `.c` exports emit CUDA (`__device__`) and invalid literals such as `1f`; the new header is the valid C99 path.
- 76 of 92 champions are multi-variable or use `erf`; they are skipped by the header generator.
- SpearVM's `CHAMPIONS.md` documents only a handful of the 92 hall-of-fame entries.
- brainlab has no model-free test run inside the ecosystem workflow yet.
