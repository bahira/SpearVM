# GOAL: cross-ecosystem technique synthesis

Objective: analyze the techniques used by DeepSeek, MiniMax, Fujitsu (Photon),
superspear, xeno (and neighbours: kernel-forge, speararchitecture, xeno-lang),
map them onto what SpearVM already has, and prototype the most promising
combinations - measured, not asserted.

## Milestones

| # | Milestone | Done criterion | Class |
|---|---|---|---|
| M1 | Survey the sources | `docs/goal/survey.md` lists each technique with its source and a one-line mechanism | quick win |
| M2 | Map onto SpearVM bricks | `docs/goal/mapping.md`: every technique -> existing SpearVM component or "missing" | quick win |
| M3 | Rank combos | `docs/goal/combos.md`: ranked list, each with novelty + feasibility + how to verify | quick win |
| M4 | Prototype the top combos | At least 2 combos implemented in the repo and measured (test + numbers) | main work |
| M5 | Verify and report | Full suite green; `docs/goal/findings.md`; issues updated; no unverified number | close |

## Ledger

- M1 in progress: `survey.md` (DeepSeek/MiniMax/Photon, web-verified) and
  `survey-forge-arch.md` (kernel-forge + speararchitecture, spot-checked: 3
  sampled numbers match their stored files) are done; superspear and xeno
  surveys are running.
- M4 in progress: KV cache in MiniGPT (bit-exact vs recompute, CI speedup
  1.06x/1.24x/1.76x/3.00x at ctx 32/64/128/256), pushed on `audit/kv-cache`
  for the full suite on CI.
