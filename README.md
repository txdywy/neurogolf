# NeuroGolf 2026

Solutions for the [IJCAI-ECAI 2026 NeuroGolf Championship](https://www.kaggle.com/competitions/neurogolf-2026):
build the smallest ONNX networks that exactly implement 400 ARC-style grid transformations.
Score per task = `max(1, 25 - ln(memory + params))`.

## Status
- Best public score: **6254.61** (~rank 113 / 1574), confirmed. Path: m6208(6208)->n6252(6252)->safe 3-bundle blend(6254.61).
- Local scoring harness has exact parity with the official grader.

## Layout (`src/`)
- `golf.py` — local scoring harness reusing official `neurogolf_utils`; `score()` returns pass/memory/params/points, `quick_pass()` early-reject.
- `analyze.py` — categorizes the 400 tasks (shape change, color map, geometric, tiling, ...).
- `solvers.py` — exact hand solvers: Transpose (25 pts), color-map via Gather, bias-free conv fit.
- `train.py` — per-task CNN trainer (torch+MPS), per-channel hinge loss to exact-match decode, golf-cost-ordered architecture ladder, manual minimal ONNX export.
- `run.py` — runs solvers across all tasks, saves passing nets.
- `score_bundle.py` — validate a directory of `taskNNN.onnx` against current rules.
- `blend.py` / `blend2.py` — per-task "cheapest passing net" blend across multiple public bundles (dedup + params-prune + parallel).

## Notes
- A single Conv `input→output` has 0 intermediate memory (output excluded); cost = params only.
- Bias-free convs keep empty cells empty automatically.
- Submission must be a zip named exactly `submission.zip` of `task001.onnx..task400.onnx` at root.
- Pre-rule-change public artifacts contain parity traps (locally pass, fail the grader on held-out checks) — avoid.

## Setup
```
python3 -m venv .venv && .venv/bin/pip install kaggle onnx onnxruntime numpy ipython matplotlib onnx_tool
python3.10 -m venv .venv310 && .venv310/bin/pip install torch onnx onnxruntime numpy ipython matplotlib onnx_tool  # trainer
```
Data (`data/`) and bundles are git-ignored; download via the Kaggle CLI.

- `improve_holdout.py` — held-out-validated tiny-conv improver (trustworthy generalization test).
- Safe-blend principle: only blend nets from bundles verified local==Kaggle (all nets Kaggle-correct); cheapest-per-task is then guaranteed correct.
