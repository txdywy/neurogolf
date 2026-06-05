"""Enhanced CNN trainer: more architectures, multi-seed, longer training, lr scheduling."""
import numpy as np, torch, torch.nn as nn
import onnx
from onnx import helper, TensorProto
import sys, os, json, math

sys.path.insert(0, os.path.dirname(__file__))
import golf

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
GS = [1, 10, 30, 30]
OP = [helper.make_opsetid("", 10)]
MARGIN = 1.0


def encode(task):
    """All examples -> X (N,10,30,30) one-hot, T signs. Same-shape only."""
    exs = task["train"] + task["test"] + task.get("arc-gen", [])
    X = np.zeros((len(exs), 10, 30, 30), np.float32)
    T = -np.ones((len(exs), 10, 30, 30), np.float32)
    for n, e in enumerate(exs):
        i, o = np.array(e["input"]), np.array(e["output"])
        if i.shape != o.shape or max(i.shape) > 30:
            return None, None, None
        h, w = i.shape
        for r in range(h):
            for c in range(w):
                X[n, i[r, c], r, c] = 1.0
                T[n, o[r, c], r, c] = 1.0
    return torch.from_numpy(X).to(DEV), torch.from_numpy(T).to(DEV), exs


def encode_holdout(task, holdout_frac=0.3):
    """Split arc-gen examples into train/holdout. Returns (X_train, T_train, X_hold, T_hold) or None."""
    exs_train = task["train"] + task["test"]
    exs_arcgen = task.get("arc-gen", [])
    if not exs_arcgen:
        return encode(task) + (None, None)  # No holdout possible

    # Use train+test for training, split arc-gen
    n_hold = max(1, int(len(exs_arcgen) * holdout_frac))
    exs_hold = exs_arcgen[:n_hold]
    exs_extra = exs_arcgen[n_hold:]
    all_train = exs_train + exs_extra

    def _encode(exs):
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

    Xt, Tt = _encode(all_train)
    Xh, Th = _encode(exs_hold)
    if Xt is None or Xh is None:
        return None, None, None, None
    return Xt, Tt, Xh, Th


def build(arch):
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


def train(model, X, T, steps=3000, lr=0.02, check_interval=50, patience=500):
    """Train with cosine lr schedule and early stopping on loss plateau."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    best_loss = float('inf')
    no_improve = 0

    for s in range(steps):
        opt.zero_grad()
        loss = torch.relu(MARGIN - T * model(X)).mean()
        loss.backward()
        opt.step()
        scheduler.step()

        if s % check_interval == 0:
            if exact(model, X, T):
                return True
            lv = loss.item()
            if lv < best_loss - 1e-6:
                best_loss = lv
                no_improve = 0
            else:
                no_improve += check_interval
                if no_improve >= patience and s > 300:
                    return exact(model, X, T)

    return exact(model, X, T)


def to_onnx(model):
    nodes, inits, vinfo, cin, prev = [], [], [], 10, "input"
    convs = [m for m in model if isinstance(m, nn.Conv2d)]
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


# Extended architecture ladder
# Cost = params + memory. Single conv memory=0. Multi-layer memory depends on channel count.
# Cost ordering for 2-layer: (4,3)->(10,3) ≈ 400, (8,3)->(10,3) ≈ 800, etc.
LADDER = (
    # Single layer (memory=0, cost=params only)
    [[(10, k)] for k in (1, 3, 5, 7, 9, 11)] +
    # Two layer
    [[(c, k), (10, k)] for k in (3, 5, 7) for c in (4, 8, 12, 16, 20, 24, 32)] +
    # Two layer with different kernels
    [[(c, 3), (10, 5)] for c in (8, 16)] +
    [[(c, 5), (10, 3)] for c in (8, 16)] +
    # Three layer
    [[(c, 3), (c, 3), (10, 3)] for c in (8, 12, 16, 24)] +
    [[(c, 3), (c, 5), (10, 3)] for c in (8, 12, 16)] +
    # Four layer (small)
    [[(c, 3), (c, 3), (c, 3), (10, 3)] for c in (8, 12, 16)]
)

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]


def cost_of(arch):
    """Approximate cost: params + memory. Single layer has 0 memory."""
    params = 0
    memory = 0
    cin = 10
    for j, (co, k) in enumerate(arch):
        params += co * cin * k * k
        if j > 0:
            memory += co * 30 * 30  # intermediate tensor
        cin = co
    return params + memory


def solve(task_num, max_cost=None, verbose=False):
    """Try all architectures × seeds, validate with holdout. Returns (onnx_model, cost) or (None, None)."""
    task = golf.load_task(task_num)

    # Try holdout validation first
    result = encode_holdout(task)
    if result[0] is None:
        return None, None
    Xt, Tt, Xh, Th = result

    # Sort ladder by approximate cost
    sorted_ladder = sorted(LADDER, key=cost_of)

    for arch in sorted_ladder:
        approx_cost = cost_of(arch)
        if max_cost and approx_cost >= max_cost:
            break  # Skip architectures that can't possibly be cheaper

        for seed in SEEDS:
            torch.manual_seed(seed)
            m = build(arch)
            if train(m, Xt, Tt, steps=3000):
                # Verify on holdout
                if Xh is not None and Th is not None:
                    if not exact(m, Xh, Th):
                        if verbose:
                            print(f'  arch={arch} seed={seed}: train OK but holdout FAIL', flush=True)
                        continue
                # Holdout passed (or no holdout). Export and score.
                onnx_model = to_onnx(m)
                r = golf.score(onnx_model, task, task_num)
                if r['passed']:
                    cost = (r.get('memory', 0) or 0) + (r.get('params', 0) or 0)
                    if verbose:
                        print(f'  arch={arch} seed={seed}: cost={cost}', flush=True)
                    return onnx_model, cost
                else:
                    if verbose:
                        print(f'  arch={arch} seed={seed}: local FAIL {r.get("reason","")}', flush=True)

    return None, None


def main():
    """Run on specified tasks or top-30 worst non-POISON tasks."""
    POISON = {66, 219, 255, 285, 319, 324, 366}
    bp = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'blend7_pick.json')))

    if len(sys.argv) > 1:
        tasks = [int(x) for x in sys.argv[1:]]
    else:
        # Top 30 worst non-POISON tasks
        worst = sorted([(c, n) for n, (c, _) in bp.items() if int(n) not in POISON], reverse=True)
        tasks = [n for _, n in worst[:30]]

    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'improved3'), exist_ok=True)
    wins = {}

    for task_num in tasks:
        task_num = int(task_num)
        cur_cost = bp.get(str(task_num), [float('inf')])[0]
        print(f'\ntask{task_num:03d}: current_cost={cur_cost}', flush=True)

        model, cost = solve(task_num, max_cost=cur_cost, verbose=True)
        if model and cost < cur_cost:
            out_path = os.path.join(os.path.dirname(__file__), '..', f'improved3/task{task_num:03d}.onnx')
            onnx.save(model, out_path)
            wins[str(task_num)] = {'old_cost': cur_cost, 'new_cost': cost, 'gain': max(1, 25 - math.log(max(1, cost))) - max(1, 25 - math.log(max(1, cur_cost)))}
            print(f'  WIN! {cur_cost} -> {cost} (+{wins[str(task_num)]["gain"]:.3f})', flush=True)
        else:
            print(f'  No improvement found', flush=True)

    # Save wins
    wins_path = os.path.join(os.path.dirname(__file__), '..', 'improve3_wins.json')
    json.dump(wins, open(wins_path, 'w'), indent=2)
    print(f'\nTotal wins: {len(wins)}', flush=True)
    total_gain = sum(w['gain'] for w in wins.values())
    print(f'Total gain: {total_gain:.2f} pts', flush=True)


if __name__ == "__main__":
    main()
