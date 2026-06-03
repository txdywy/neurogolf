"""Golf solvers: produce minimal ONNX nets for tasks. Each returns a model or None."""
import numpy as np
import onnx
from onnx import helper, TensorProto

GS = [1, 10, 30, 30]
OP = [helper.make_opsetid("", 10)]


def _model(nodes, inits, value_info=None):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GS)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, GS)
    g = helper.make_graph(nodes, "g", [x], [y], inits, value_info=value_info or [])
    return helper.make_model(g, ir_version=10, opset_imports=OP)


def _exs(task):
    return task["train"] + task["test"] + task.get("arc-gen", [])


def same_shape(task):
    return all(np.array(e["input"]).shape == np.array(e["output"]).shape for e in _exs(task))


# --- cheap exact solvers ---
def solve_transpose(task):
    """Single Transpose node swapping H,W. 0 params, 0 mem."""
    if not all(np.array_equal(np.array(e["input"]).T, np.array(e["output"])) for e in _exs(task)):
        return None
    n = helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])
    return _model([n], [])


def solve_colormap(task):
    """Cellwise global color map via Gather on channel axis. ~10 params."""
    if not same_shape(task):
        return None
    m = {}
    for e in _exs(task):
        i, o = np.array(e["input"]), np.array(e["output"])
        for a, b in zip(i.flatten(), o.flatten()):
            if a in m and m[a] != b:
                return None
            m[a] = b
    # output channel c должен брать input channel src where map[src]==c. Build indices[c].
    idx = list(range(10))
    for src, dst in m.items():
        # need a source for dst; if collision (two srcs -> same dst) Gather can't, bail
        pass
    # invert: for each dst find unique src
    inv = {}
    for src, dst in m.items():
        if dst in inv and inv[dst] != src:
            return None
        inv[dst] = src
    for c in range(10):
        idx[c] = inv.get(c, c)
    ind = helper.make_tensor("idx", TensorProto.INT64, [10], idx)
    n = helper.make_node("Gather", ["input", "idx"], ["output"], axis=1)
    return _model([n], [ind])


def _patches(exs, k, cap=40000):
    """Build (X[N,10*k*k], color[N]) from in-grid cells across examples (zero-padded)."""
    pad = k // 2
    Xs, Ys = [], []
    rows = 0
    for e in exs:
        i = np.array(e["input"]); o = np.array(e["output"])
        if i.shape != o.shape:
            return None, None
        h, w = i.shape
        oneh = np.zeros((10, h + 2 * pad, w + 2 * pad), np.float32)
        for r in range(h):
            for c in range(w):
                oneh[i[r, c], r + pad, c + pad] = 1.0
        for r in range(h):
            for c in range(w):
                patch = oneh[:, r:r + k, c:c + k].reshape(-1)
                Xs.append(patch); Ys.append(o[r, c])
                rows += 1
        if rows >= cap:
            break
    return np.array(Xs, np.float32), np.array(Ys, np.int64)


def solve_conv(task, ks=(1, 3, 5)):
    """Fit a single bias-free KxK conv per output channel via least squares; smallest k that passes."""
    if not same_shape(task):
        return None
    exs = _exs(task)
    for k in ks:
        X, Y = _patches(exs, k)
        if X is None or len(X) == 0:
            continue
        W = np.zeros((10, 10 * k * k), np.float32)
        for b in range(10):
            y = np.where(Y == b, 1.0, -1.0).astype(np.float32)
            sol, *_ = np.linalg.lstsq(X, y, rcond=None)
            W[b] = sol
        scores = X @ W.T  # [N,10]
        pred = (scores > 0).astype(int)
        good = ((pred.sum(1) == 1) & (pred.argmax(1) == Y)).mean()
        if good < 1.0:
            # gate: if even smallest kernel is far from separable, larger k won't help
            if k == ks[0] and good < 0.97:
                return None
            continue
        w = W.reshape(10, 10, k, k)
        wt = helper.make_tensor("W", TensorProto.FLOAT, [10, 10, k, k], w.flatten().tolist())
        node = helper.make_node("Conv", ["input", "W"], ["output"],
                                kernel_shape=[k, k], pads=[k // 2] * 4)
        return _model([node], [wt])
    return None


SOLVERS = [solve_transpose, solve_colormap, solve_conv]
