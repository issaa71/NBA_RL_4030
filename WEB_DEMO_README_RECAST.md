# Web-demo README recast — FOR HUMAN REVIEW (not applied)

Guardrail 3 of this autonomous session forbids modifying the deployed portfolio repo
(`~/Documents/nba-rl-sim`). This file holds the **proposed** recast of its `README.md` so a human
can apply it after review. It also flags the same claim on the portfolio case-study page.

## Why

The web-demo README (and the portfolio case study it links) leads with:

> **Dueling DQN EPSA +0.273 vs +0.044 for NBA players' actual choices** — … a deterministic greedy
> evaluation over all 127,353 decision points in the held-out test games (shot-quality EPSA: mean
> expected points of chosen shots minus the 0.375 league baseline).

This is the **circular proxy**, re-stated as a real comparison. "EPSA" is the agent's own
PBRS-shaped reward; the "NBA players" number is the logged actions replayed through the *same*
proxy. `shot_made` never enters. When the model is scored honestly on realized outcomes it **ties a
constant predictor** (log-loss 0.6876 vs base-rate 0.6875; AUC 0.502 — paired game-level bootstrap
CI includes 0). So "+0.273 vs +0.044" is not a measurement of better-than-player decisions.

## Proposed replacement for the "Why you can trust the numbers" bullet

Keep the first bullet (the 250-golden-vector ≤1e-6 / ≤1e-4 parity claim — **that is true and
verified**). Replace the EPSA bullet with:

> - **What the demo shows, honestly.** The Q-values and SHOOT/PASS calls are the trained policy's
>   real outputs, reproduced in-browser to parity. They are **not** validated as better-than-player
>   decisions: the original "EPSA +0.273 vs +0.044" headline was a *circular proxy* (the agent's own
>   shaped reward, replayed for both the model and the logged actions — it never grades a real shot
>   outcome). Scored on realized `shot_made` over the held-out games, the model's value head **ties a
>   constant predictor** (AUC ≈0.50). The honest takeaway of this project is a **data-pipeline audit**:
>   ~40% of shots were geometrically reflected to half-court and shot-distance was decorrelated from
>   makes, which the original metric could not detect. See the case study for the full story.

And in the footer, replace "Dueling DQN EPSA +0.273 vs +0.044 for NBA players' actual choices" with
something that does not assert an outcome win, e.g. "Trained Dueling-DQN policy, reproduced in-browser
to ≤1e-4 parity" (no EPSA gap).

## Also flag (out of scope for this session, but same claim)

`~/Documents/portfolio/app/projects/nba-shot-selection/page.tsx` (the portfolio case study, the most
outward-facing artifact) almost certainly carries the same "+0.273 / 6× better than players" framing.
It should get the same honest recast — ideally reframing the project as a *forensic ML audit*
(the differentiated, defensible story per handoff §7) rather than a beat-the-players RL recommender.

## True claims to KEEP everywhere

- Per-entity Deep-Sets architecture (each teammate scored individually) — a genuine contribution.
- PBRS with an EPV potential — sound and policy-invariant (its negative Q is by design).
- TS↔Python parity ≤1e-4 (250 golden vectors) — real and tested.
