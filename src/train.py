"""Per-task CNN trainer (torch+MPS). Hinge loss to exact-match decode; minimal ONNX export."""
import numpy as np, torch, torch.nn as nn
import onnx
from onnx import helper, TensorProto

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
GS = [1, 10, 30, 30]
OP = [helper.make_opsetid("", 10)]
MARGIN = 1.0


def encode(task):
    """All examples -> X (N,10,30,30) one-hot, T (N,10,30,30) target signs (+1 correct, -1 else). Same-shape only."""
    exs = task["train"] + task["test"] + task.get("arc-gen", [])
    X = np.zeros((len(exs), 10, 30, 30), np.float32)
    T = -np.ones((len(exs), 10, 30, 30), np.float32)
    for n, e in enumerate(exs):
        i, o = np.array(e["input"]), np.array(e["output"])
        if i.shape != o.shape or max(i.shape) > 30:
            return None, None
        h, w = i.shape
        for r in range(h):
            for c in range(w):
                X[n, i[r, c], r, c] = 1.0
                T[n, o[r, c], r, c] = 1.0
    return torch.from_numpy(X).to(DEV), torch.from_numpy(T).to(DEV)


def build(arch):
    """arch: list of (out_ch, k). Last layer must output 10 ch. Bias-free convs + ReLU between."""
    layers, cin = [], 10
    for j, (co, k) in enumerate(arch):
        layers.append(nn.Conv2d(cin, co, k, padding=k // 2, bias=False))
        if j < len(arch) - 1:
            layers.append(nn.ReLU())
        cin = co
    return nn.Sequential(*layers).to(DEV)


def exact(model, X, T):
    with torch.no_grad():
        pred = (model(X) > 0).float()
    return torch.equal(pred, (T > 0).float())


def train(model, X, T, steps=1500):
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for s in range(steps):
        opt.zero_grad()
        loss = torch.relu(MARGIN - T * model(X)).mean()
        loss.backward()
        opt.step()
        if s % 40 == 0 and exact(model, X, T):
            return True
    return exact(model, X, T)


def to_onnx(model):
    nodes, inits, vinfo, cin, prev = [], [], [], 10, "input"
    convs = [m for m in model if isinstance(m, nn.Conv2d)]
    relus = len([m for m in model if isinstance(m, nn.ReLU)])
    for j, conv in enumerate(convs):
        w = conv.weight.detach().cpu().numpy().astype(np.float32)
        co, ci, k, _ = w.shape
        wn = f"W{j}"
        inits.append(helper.make_tensor(wn, TensorProto.FLOAT, list(w.shape), w.flatten().tolist()))
        out = "output" if j == len(convs) - 1 else f"h{j}"
        nodes.append(helper.make_node("Conv", [prev, wn], [out], kernel_shape=[k, k], pads=[k // 2] * 4))
        if out != "output":
            vinfo.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, co, 30, 30]))
            rn = f"r{j}"
            nodes.append(helper.make_node("Relu", [out], [rn]))
            vinfo.append(helper.make_tensor_value_info(rn, TensorProto.FLOAT, [1, co, 30, 30]))
            prev = rn
        cin = co
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GS)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, GS)
    g = helper.make_graph(nodes, "g", [x], [y], inits, value_info=vinfo)
    return helper.make_model(g, ir_version=10, opset_imports=OP)


# golf-cost-ordered ladder: linear convs (0 memory) first, then small 2-layer, then 3-layer
LADDER = ([[(10, k)] for k in (1, 3, 5, 7, 9, 11)] +
          [[(c, k), (10, k)] for k in (3, 5) for c in (8, 16, 24)] +
          [[(c, 3), (c, 3), (10, 3)] for c in (16, 24)])


def solve(task, ladder=LADDER):
    """Return first ONNX model in ladder achieving exact match, else None."""
    X, T = encode(task)
    if X is None:
        return None
    for arch in ladder:
        torch.manual_seed(0)
        m = build(arch)
        if train(m, X, T):
            return to_onnx(m)
    return None
