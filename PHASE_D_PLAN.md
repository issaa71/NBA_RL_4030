# Phase D — TS-sim parity re-export: precise plan (investigated 2026-06-27)

Goal: make the web sim (`~/Documents/nba-rl-sim`, branch `rebuild/game-viewer`) reflect the
**repaired data + verified `results_beat2c` agents**, with both parity test suites green. This
turned out **bigger than "one `live.ts` fix"** — there are TWO feature paths with the SAME
left-basket bug, and the raw game data needed for one of them is missing (workaround below).

## The bug (same root cause as the Python repair, in two un-repaired places)

Distance-to-basket is measured to a hardcoded LEFT basket instead of the **direction-free nearer
basket** (`min(dist_to_left_rim, dist_to_right_rim)` on FULL-COURT raw coords). The repaired
Python pipeline uses `dist_to_nearer_basket()` (`02_segment_locate.py:158`,
`02_segment_possessions.py:158`), but two serving paths were never updated:

| path | file:line | current (buggy) | fix |
|---|---|---|---|
| **Python live/serve** | `app.py:429` | `dist_basket = norm(bh_hc - BASKET)` (`BASKET=[5.25,25]`, l.36) | `dist_to_nearer_basket(bh_raw[0], bh_raw[1])` |
| | `app.py:480` | `t_dist = norm(t_hc - BASKET)` | nearer-basket on teammate **raw** coords |
| **TS engine** | `live.ts:231` | `dist(bhHc, HC_BASKET)` (`HC_BASKET=LEFT`, l.29) | `Math.min(dist(bhRaw,LEFT), dist(bhRaw,RIGHT))` |
| | `live.ts:281` | `dist(tmSorted[i].hc, HC_BASKET)` | nearer-basket on `tmSorted[i].raw` |

Derived features that follow automatically (do NOT separately edit): `is_three` (live.ts:232 /
app.py:430), zone-FG lookup (`getFg`/`get_fg`), teammate FG% + teammate distances (raw[15-18],
raw[19-22]). Defender distances, positions, velocities, pass-distance are RELATIVE/fold-invariant
— leave them. So the change is surgical: only the basket-distance lines, in both files.

## Two parity contracts

1. **Golden vectors** (`src/test/parity.test.ts`, gates ≤1e-6 feature / ≤1e-4 Q) compare TS
   feature/Q against `golden_vectors.json`, which `scripts/export_demo_data.py` builds from
   **`environment._build_state`** (reads the pre-computed nearer-basket distance from
   `processed_possessions_v2.pkl`) — already corrected. Fixing `live.ts` + regenerating golden
   vectors closes this. **No `app.py` change needed for this contract.**
2. **Live game parity** (`src/test/live-parity.test.ts`, gates exact bh/argmax, ≤2e-3 Q) compares
   TS `live.ts` against `public/data/games/*.parity.json`, which `scripts/export_full_games.py`
   bakes from **`app.py build_state`** (the buggy path). Needs the `app.py` fix + re-bake.

## Repoint edits (point exports at the verified agents + v2 data)

- `scripts/export_demo_data.py:59-60` → `results_beat2c/dueling_outcome/dueling_dqn_weights.pth`,
  `results_beat2c/dqn_outcome/dqn_weights.pth`. Ensure it loads a config with
  `processed_data_path: processed_possessions_v2.pkl` (it reads `config["environment"]
  ["processed_data_path"]`; confirm which config its `main()` loads — default fallback is the OLD
  `processed_possessions.pkl`).
- `app.py` `load_agent()` candidate lists (~l.200-209) → put `results_beat2c/dueling_outcome` /
  `results_beat2c/dqn_outcome` first.

## Regenerate + copy

- `venv/bin/python scripts/export_demo_data.py` → `export_demo/{model_weights.dueling.json,
  model_weights.dqn.json, golden_vectors.json}`. Copy:
  - `model_weights.*.json` → `nba-rl-sim/public/data/`
  - `golden_vectors.json` → `nba-rl-sim/src/test/fixtures/`
- Re-bake the 6 game parity fixtures (see BLOCKER).
- `cd ~/Documents/nba-rl-sim && npm test` → both suites green.

## BLOCKER + workaround (live game fixtures)

`export_full_games.py` reads raw `.7z` from
`~/Downloads/NBA-Player-Movements/data/2016.NBA.Raw.SportVU.Game.Logs/` — **those `.7z` files are
gone** (only viz scripts remain). BUT the 6 already-extracted full-frame `{id}.json` (27–35MB)
still live in `nba-rl-sim/public/data/games/`. **Workaround:** write a small re-bake script that
reads each existing `{id}.json`, runs the fixed `app.py build_state` + the new
`results_beat2c/dueling_outcome` agent over its frames, and re-emits `{id}.parity.json` — no `.7z`
needed. (Alternatively, locate/restore the raw `.7z` logs and rerun `export_full_games.py`.)

## Order (de-risked)

1. Repoint `export_demo_data.py` + run it → verify golden vectors carry nearer-basket distance.
2. Fix `live.ts` (both lines) → copy weights+golden → `npm test` parity.test.ts green.
3. Fix `app.py` build_state (both lines) → re-bake 6 `*.parity.json` from existing `{id}.json` →
   `npm test` live-parity.test.ts green.
4. Commit in nba-rl-sim (its own repo/branch); review before any deploy.

Risk: medium (cross-repo feature parity; 1e-6 arithmetic must mirror exactly). All edits are
small and test-gated, so a mismatch surfaces immediately in `npm test`.
