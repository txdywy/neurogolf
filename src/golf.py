"""Local NeuroGolf harness: load tasks, verify & score ONNX nets with official parity."""
import json, math, os, glob, pathlib, sys, tempfile, contextlib
import onnx, onnxruntime

_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = _ROOT / "data"
sys.path.insert(0, str(DATA / "neurogolf_utils"))
import neurogolf_utils as ng  # noqa: E402


def load_task(n):
    if n == 0:
        return ng._TASK_ZERO
    return json.load(open(DATA / f"task{n:03d}.json"))


def points(memory, params):
    return max(1.0, 25.0 - math.log(max(1.0, memory + params)))


def quick_pass(network, examples, limit=8):
    """Fast reject: run first `limit` train+test examples, early-exit on mismatch. No scoring."""
    import onnxruntime, numpy as np
    try:
        s = ng.sanitize_model(network)
        if not s:
            return False
        sess = onnxruntime.InferenceSession(s.SerializeToString())
    except Exception:
        return False
    exs = (examples["train"] + examples["test"])[:limit]
    for e in exs:
        b = ng.convert_to_numpy(e)
        if not b:
            continue
        try:
            out = (sess.run(["output"], {"input": b["input"]})[0] > 0.0).astype(float)
        except Exception:
            return False
        if not np.array_equal(out, b["output"]):
            return False
    return True


def score(network, examples, task_num=999):
    """Return dict with passed, wrong, memory, params, points. Mirrors verify_network's scoring path."""
    with tempfile.TemporaryDirectory() as d:
        fn = os.path.join(d, f"task{task_num:03d}.onnx")
        onnx.save(network, fn)
        if not ng.check_network(fn):
            return {"passed": False, "reason": "filesize", "wrong": -1, "memory": None, "params": None, "points": 0.0}
        sanitized = ng.sanitize_model(onnx.load(fn))
        if not sanitized:
            return {"passed": False, "reason": "sanitize", "wrong": -1, "memory": None, "params": None, "points": 0.0}
        opts = onnxruntime.SessionOptions()
        opts.enable_profiling = True
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.profile_file_prefix = os.path.join(d, f"{task_num:03d}")
        try:
            sess = onnxruntime.InferenceSession(sanitized.SerializeToString(), opts)
        except Exception as e:
            return {"passed": False, "reason": f"load:{e}", "wrong": -1, "memory": None, "params": None, "points": 0.0}
        r1, w1, _ = ng.verify_subset(sess, examples["train"] + examples["test"])
        r2, w2, _ = ng.verify_subset(sess, examples.get("arc-gen", []))
        trace = sess.end_profiling()
        mem, par = ng.score_network(sanitized, trace)
        wrong = w1 + w2
        if mem is None or par is None or mem < 0 or par < 0:
            return {"passed": False, "reason": "unmeasurable", "wrong": wrong, "memory": mem, "params": par, "points": 0.0}
        passed = wrong == 0
        return {"passed": passed, "reason": "", "wrong": wrong, "right": r1 + r2,
                "memory": mem, "params": par, "points": points(mem, par) if passed else 0.0}
