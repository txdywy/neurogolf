"""Held-out validated tiny-conv improver: fit on 60% arc-gen, require exact on unseen 40%.
Only single convs (<=2500 params, can't memorize) -> trustworthy generalization. Accept if cheaper than n6252."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, onnx
from onnx import helper, TensorProto
import golf, solvers

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUTD = os.path.join(ROOT, "improved_ho")


def holdout_conv(task, ks=(1, 3, 5, 7)):
    exs = task["train"] + task["test"] + task.get("arc-gen", [])
    ag = task.get("arc-gen", [])
    if len(ag) < 10:
        return None
    cut = int(len(ag) * 0.6)
    fit = task["train"] + task["test"] + ag[:cut]
    hold = ag[cut:]
    for k in ks:
        Xf, Yf = solvers._patches(fit, k)
        if Xf is None or len(Xf) == 0:
            continue
        W = np.zeros((10, 10 * k * k), np.float32)
        for b in range(10):
            y = np.where(Yf == b, 1.0, -1.0).astype(np.float32)
            W[b] = np.linalg.lstsq(Xf, y, rcond=None)[0]
        # exact on FIT
        if not _ok(Xf, Yf, W):
            continue
        # exact on unseen HOLDOUT -> generalizes
        Xh, Yh = solvers._patches(hold, k)
        if Xh is None or len(Xh) == 0 or not _ok(Xh, Yh, W):
            continue
        w = W.reshape(10, 10, k, k)
        wt = helper.make_tensor("W", TensorProto.FLOAT, [10, 10, k, k], w.flatten().tolist())
        nd = helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[k, k], pads=[k // 2] * 4)
        return solvers._model([nd], [wt])
    return None


def _ok(X, Y, W):
    pred = (X @ W.T > 0).astype(int)
    return ((pred.sum(1) == 1) & (pred.argmax(1) == Y)).mean() == 1.0


def main():
    os.makedirs(OUTD, exist_ok=True)
    n6252 = {int(k): v for k, v in json.load(open(f"{ROOT}/verified_costs.json"))["n6252"].items()}
    a = json.load(open(f"{ROOT}/analysis.json"))
    wins = {}
    for n in range(1, 401):
        if a.get(str(n), {}).get("ratio") != [1, 1]:
            continue
        if n6252[n] <= 2500:  # already cheaper than any conv we'd build
            continue
        net = holdout_conv(golf.load_task(n))
        if net is None:
            continue
        r = golf.score(net, golf.load_task(n), n)
        cost = (r["memory"] or 0) + (r["params"] or 0)
        if r["passed"] and cost < n6252[n]:
            onnx.save(net, f"{OUTD}/task{n:03d}.onnx")
            old = max(1, 25 - math.log(max(1, n6252[n])))
            wins[n] = {"cost": cost, "old_cost": n6252[n], "gain": round(r["points"] - old, 2)}
            print(f"task{n:03d}: WIN cost {n6252[n]}->{cost} +{wins[n]['gain']:.2f}", flush=True)
    json.dump(wins, open(f"{ROOT}/ho_wins.json", "w"))
    print(f"=== {len(wins)} holdout-validated wins, +{sum(w['gain'] for w in wins.values()):.2f} ===", flush=True)


if __name__ == "__main__":
    main()
