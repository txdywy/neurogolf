"""Targeted improver: for given tasks, find a net cheaper than m6208 that passes. Save to improved/."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, onnx
from onnx import helper, TensorProto
import golf, solvers, train

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUTD = os.path.join(ROOT, "improved")


def lstsq_conv(task, ks=(1, 3, 5, 7, 9)):
    """Bias-free KxK conv fit via lstsq, no gate. Return smallest-k exact net or None."""
    exs = task["train"] + task["test"] + task.get("arc-gen", [])
    for k in ks:
        X, Y = solvers._patches(exs, k)
        if X is None or len(X) == 0:
            continue
        W = np.zeros((10, 10 * k * k), np.float32)
        for b in range(10):
            y = np.where(Y == b, 1.0, -1.0).astype(np.float32)
            W[b] = np.linalg.lstsq(X, y, rcond=None)[0]
        s = X @ W.T
        pred = (s > 0).astype(int)
        if ((pred.sum(1) == 1) & (pred.argmax(1) == Y)).mean() == 1.0:
            w = W.reshape(10, 10, k, k)
            wt = helper.make_tensor("W", TensorProto.FLOAT, [10, 10, k, k], w.flatten().tolist())
            nd = helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[k, k], pads=[k // 2] * 4)
            return solvers._model([nd], [wt])
    return None


# short 2-layer ladder only (linear handled by lstsq above)
LADDER2 = [[(c, k), (10, k)] for k in (3, 5) for c in (8, 12, 16, 24)]


def improve(nums):
    os.makedirs(OUTD, exist_ok=True)
    m6208 = {int(k): v for k, v in json.load(open(f"{ROOT}/m6208_costs.json")).items()}
    wins = {}
    for n in nums:
        t0 = time.time()
        task = golf.load_task(n)
        target = m6208[n]
        net = lstsq_conv(task)
        if net is None:
            net = train.solve(task, ladder=LADDER2)
        if net is None:
            print(f"task{n:03d}: none ({time.time()-t0:.0f}s)", flush=True)
            continue
        r = golf.score(net, task, n)
        cost = (r["memory"] or 0) + (r["params"] or 0)
        if r["passed"] and cost < target:
            onnx.save(net, f"{OUTD}/task{n:03d}.onnx")
            wins[n] = {"cost": cost, "old": target, "old_pts": round(25 - __import__('math').log(max(1, target)), 2),
                       "new_pts": round(r["points"], 2)}
            print(f"task{n:03d}: WIN cost {target}->{cost} pts +{wins[n]['new_pts']-wins[n]['old_pts']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        else:
            print(f"task{n:03d}: no gain (pass={r['passed']} cost={cost} vs {target}) ({time.time()-t0:.0f}s)", flush=True)
    json.dump(wins, open(f"{ROOT}/improve_wins.json", "w"))
    tot = sum(w["new_pts"] - w["old_pts"] for w in wins.values())
    print(f"\n=== {len(wins)} wins, +{tot:.2f} pts total ===", flush=True)


if __name__ == "__main__":
    nums = [int(x) for x in sys.argv[1:]]
    improve(nums)
