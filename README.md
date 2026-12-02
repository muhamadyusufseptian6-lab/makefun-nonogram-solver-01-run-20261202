[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/muhamadyusufseptian6-lab/makefun-nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/muhamadyusufseptian6-lab/makefun-nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram solver in a single `main.ts` (Node 22, stdlib only).

How it works, in three lines: an exact dynamic-programming line solver computes, for every row and column, the cells forced in all consistent placements, and propagates those forced cells to a fixed point through a worklist. When propagation stalls, singleton probing tries each unknown cell of the most constrained line both ways and forces the value whose opposite contradicts. If that still stalls, depth-first search branches on the most balanced cell of the fewest-placement line, guided by the combined row/column placement marginals.

Determinism: fixed iteration order, no clock, no randomness. The search is bounded by fixed node budgets (3,000 per instance, 18,000 for the set), never by wall time, so two runs write byte-identical outputs. An instance the budget cannot finish is answered with a majority-guess grid in the stated format, so every instance is always answered.

Dev results (practice set, known instances — a replay score, not a promised win): 5 of 10 solved (i001, i002, i003, i004, i006), score **500,000 / 1,000,000**; the house baseline line-guess 1.0.0 scores 200,000 on the same set. Runtime ≈ 10 s of the 60 s wall; two runs byte-identical.

Run locally: `MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts`

Referral: `515temp1`
