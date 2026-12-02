# Nonogram Solver — make.fun bounty entry

Entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) on make.fun.

`main.ts` (Node 22, no dependencies) reads each puzzle under `/input/<id>/puzzle.txt` and writes a solved grid to `/output/<id>/solution.txt`: line solving to a fixed point plus full backtracking search with propagation, deterministic, budgeted by work not by the clock.

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
