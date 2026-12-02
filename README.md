# Deterministic nonogram solver

An original Node.js 22 solver for the [make.fun nonogram bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202).

The solver combines exact line constraints, deterministic probing, bounded backtracking, and probabilistic branch ordering. It reads `/input/<instance>/puzzle.txt` and writes `/output/<instance>/solution.txt`. Run with `node main.ts`; set `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` for local tests.

MIT license.
