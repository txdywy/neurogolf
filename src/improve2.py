# shebang: use .venv310 which has torch installed
# Run with: .venv310/bin/python src/improve2.py [task_nums...]
"""Extended improver: broader architecture + seed search with holdout validation.

Targets the top-50 most expensive non-POISON tasks in blend4_pick.json.
Key improvements over improve.py:
  - lstsq_conv with kernels up to 11x11
  - Multi-channel conv via least-squares (1 hidden conv -> 10 output)
  - Extended CNN ladder: 1/2/3-layer, wider channels, more kernel sizes
  - Multiple random seeds (0-4) per architecture
  - 3000 training steps with check every 50
  - Holdout validation: 60/40 split on arc-gen examples
  - Parallel task processing via multiprocessing
"""
import sys, os, json, time, math

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import onnx
from onnx import helper, TensorProto
import golf
import solvers

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUTD = os.path.join(ROOT, "improved2")
SEEDS = (0, 1, 2, 3, 4)
TRAIN_STEPS = 3000
SCREEN_STEPS = 300  # quick screening before full training
CHECK_EVERY = 50
HOLDOUT_RATIO = 0.4  # fraction of arc-gen used for validation
POISON = {66, 219, 255, 285, 319, 324, 366}

# Lazily loaded globals (set by _init_worker via fork)
_BLEND4 = None
_ANALYSIS = None


def _load_blend4():
    global _BLEND4
    if _BLEND4 is None:
        _BLEND4 = {int(k): v for k, v in json.load(open(os.path.join(ROOT, "blend4_pick.json"))).items()}
    return _BLEND4


def _load_analysis():
    global _ANALYSIS
    if _ANALYSIS is None:
        _ANALYSIS = json.load(open(os.path.join(ROOT, "analysis.json")))
    return _ANALYSIS


# ── ONNX helpers ──────────────────────────────────────────────────────────────

GS = [1, 10, 30, 30]
OP = [helper.make_opsetid("", 10)]


def _make_model(nodes, inits, value_info=None):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, GS)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, GS)
    g = helper.make_graph(nodes, "g", [x], [y], inits, value_info=value_info or [])
    return helper.make_model(g, ir_version=10, opset_imports=OP)


# ── Extended lstsq conv ───────────────────────────────────────────────────────

def _lstsq_conv_extended(task):
    """Bias-free KxK conv via least squares, extended kernel sizes 1..11."""
    exs = task["train"] + task["test"] + task.get("arc-gen", [])
    best_net, best_k = None, 999
    for k in (1, 3, 5, 7, 9, 11):
        if k >= best_k:
            break  # prefer smaller kernel
        X, Y = solvers._patches(exs, k)
        if X is None or len(X) == 0:
            continue
        W = np.zeros((10, 10 * k * k), np.float32)
        for b in range(10):
            y = np.where(Y == b, 1.0, -1.0).astype(np.float32)
            W[b] = np.linalg.lstsq(X, y, rcond=None)[0]
        scores = X @ W.T
        pred = (scores > 0).astype(int)
        if not (((pred.sum(1) == 1) & (pred.argmax(1) == Y)).mean() == 1.0):
            continue
        w = W.reshape(10, 10, k, k)
        wt = helper.make_tensor("W", TensorProto.FLOAT, [10, 10, k, k], w.flatten().tolist())
        nd = helper.make_node("Conv", ["input", "W"], ["output"],
                              kernel_shape=[k, k], pads=[k // 2] * 4)
        best_net = _make_model([nd], [wt])
        best_k = k
    return best_net


# ── Multi-channel conv via least squares ──────────────────────────────────────

# (Removed: multi-channel lstsq logic is integrated into Phase 3 of _solve_task)


# ── CNN encode/build/train/export (for same-shape tasks) ─────────────────────

def _encode(task):
    """Encode task examples to one-hot tensors. Same-shape only."""
    import torch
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
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.from_numpy(X).to(dev), torch.from_numpy(T).to(dev)


def _build_model(arch):
    """arch: list of (out_ch, k). Last layer outputs 10 ch. Bias-free convs + ReLU."""
    import torch
    import torch.nn as nn
    layers, cin = [], 10
    for j, (co, k) in enumerate(arch):
        layers.append(nn.Conv2d(cin, co, k, padding=k // 2, bias=False))
        if j < len(arch) - 1:
            layers.append(nn.ReLU())
        cin = co
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return nn.Sequential(*layers).to(dev)


def _exact_subset(model, X, T, indices):
    """Check exact match on a subset of examples."""
    import torch
    with torch.no_grad():
        pred = (model(X[indices]) > 0).float()
    return torch.equal(pred, (T[indices] > 0).float())


def _train_model(model, X, T, steps=TRAIN_STEPS):
    """Train with hinge loss. Returns True if exact match achieved."""
    import torch
    MARGIN = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for s in range(steps):
        opt.zero_grad()
        loss = torch.relu(MARGIN - T * model(X)).mean()
        loss.backward()
        opt.step()
        if s % CHECK_EVERY == 0:
            with torch.no_grad():
                pred = (model(X) > 0).float()
            if torch.equal(pred, (T > 0).float()):
                return True
    with torch.no_grad():
        pred = (model(X) > 0).float()
    return torch.equal(pred, (T > 0).float())


def _train_on_split(model, X, T, train_idx, steps=TRAIN_STEPS):
    """Train on a subset of indices. Returns True if exact on train_idx.
    Early-exits if loss plateaus for 3 consecutive checks."""
    import torch
    MARGIN = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    Xt, Tt = X[train_idx], T[train_idx]
    prev_loss = float("inf")
    plateau_count = 0
    for s in range(steps):
        opt.zero_grad()
        loss = torch.relu(MARGIN - Tt * model(Xt)).mean()
        loss.backward()
        opt.step()
        if s % CHECK_EVERY == 0:
            with torch.no_grad():
                pred = (model(Xt) > 0).float()
            if torch.equal(pred, (Tt > 0).float()):
                return True
            cur_loss = loss.item()
            if abs(prev_loss - cur_loss) < 1e-7:
                plateau_count += 1
                if plateau_count >= 3:
                    return False  # stuck
            else:
                plateau_count = 0
            prev_loss = cur_loss
    with torch.no_grad():
        pred = (model(Xt) > 0).float()
    return torch.equal(pred, (Tt > 0).float())


def _to_onnx(model):
    """Export model to ONNX, or None on failure."""
    import torch
    convs = [m for m in model if isinstance(m, torch.nn.Conv2d)]
    nodes, inits, vinfo = [], [], []
    prev = "input"
    for j, conv in enumerate(convs):
        w = conv.weight.detach().cpu().numpy().astype(np.float32)
        co, ci, k, _ = w.shape
        wn = f"W{j}"
        inits.append(helper.make_tensor(wn, TensorProto.FLOAT, list(w.shape), w.flatten().tolist()))
        out = "output" if j == len(convs) - 1 else f"h{j}"
        nodes.append(helper.make_node("Conv", [prev, wn], [out],
                                      kernel_shape=[k, k], pads=[k // 2] * 4))
        if out != "output":
            vinfo.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, co, 30, 30]))
            rn = f"r{j}"
            nodes.append(helper.make_node("Relu", [out], [rn]))
            vinfo.append(helper.make_tensor_value_info(rn, TensorProto.FLOAT, [1, co, 30, 30]))
            prev = rn
    return _make_model(nodes, inits, vinfo)


def _net_cost_full(net, task, task_num):
    """Full golf.score with examples. Returns (cost, points, result_dict)."""
    r = golf.score(net, task, task_num)
    if r["passed"] and r["memory"] is not None and r["params"] is not None:
        cost = r["memory"] + r["params"]
        return cost, r["points"], r
    return float("inf"), 0.0, r


# ── Top-50 task selection ─────────────────────────────────────────────────────

def get_top50_tasks():
    """Return sorted list of (task_num, blend4_cost) for top 50 non-POISON tasks."""
    blend4 = _load_blend4()
    items = [(n, v[0]) for n, v in blend4.items() if n not in POISON and v[0] > 0]
    items.sort(key=lambda x: -x[1])
    return items[:50]


# ── Per-task solver ───────────────────────────────────────────────────────────

def _eval_candidate(arch, seed, X_full, T_full, train_idx, holdout_idx,
                    task, task_num, screen_steps=SCREEN_STEPS):
    """Evaluate one (arch, seed) candidate with tiered training.
    1. Screen: train for screen_steps on training subset
    2. If screen passes: holdout validation + full retrain + golf.score
    Returns (onnx_net, cost) or (None, inf)."""
    import torch

    try:
        # --- Screen: quick train on subset ---
        torch.manual_seed(seed)
        model = _build_model(arch)
        screened = _train_on_split(model, X_full, T_full, train_idx, screen_steps)
        if not screened:
            return None, float("inf")

        # --- Holdout validation ---
        if holdout_idx:
            if not _exact_subset(model, X_full, T_full, holdout_idx):
                return None, float("inf")

        # --- Full retrain on all data ---
        torch.manual_seed(seed)
        model = _build_model(arch)
        if not _train_model(model, X_full, T_full, TRAIN_STEPS):
            return None, float("inf")

        # --- Score ---
        net = _to_onnx(model)
        if net is None:
            return None, float("inf")
        cost, pts, r = _net_cost_full(net, task, task_num)
        if r["passed"]:
            return net, cost
        return None, float("inf")

    except Exception:
        return None, float("inf")


def _solve_task(args):
    """Solve a single task. Returns (task_num, win_info_or_None)."""
    import torch

    task_num, target_cost = args
    t0 = time.time()
    analysis = _load_analysis()

    task = golf.load_task(task_num)
    is_same_shape = analysis.get(str(task_num), {}).get("same_shape", False)

    best_net = None
    best_cost = target_cost

    # ---- Phase 1: Extended lstsq conv (same-shape only) ----
    if is_same_shape:
        print(f"task{task_num:03d}: Phase 1 (lstsq conv)...", flush=True)
        net = _lstsq_conv_extended(task)
        if net is not None:
            cost, pts, r = _net_cost_full(net, task, task_num)
            if r["passed"] and cost < best_cost:
                best_cost = cost
                best_net = net

    # ---- Phase 2a: Fast CNN pass (single seed, smaller archs) ----
    print(f"task{task_num:03d}: Phase 2a (fast CNN)...", flush=True)
    FAST_LADDER = (
        [[(10, k)] for k in (1, 3, 5, 7)] +
        [[(c, k), (10, k)] for k in (3, 5) for c in (8, 16)]
    )
    if is_same_shape:
        X_full, T_full = _encode(task)
        if X_full is not None:
            N = X_full.shape[0]
            n_original = len(task["train"]) + len(task["test"])
            n_arcgen = N - n_original

            if n_arcgen >= 5:
                n_holdout = max(1, int(n_arcgen * HOLDOUT_RATIO))
                n_train_arcgen = n_arcgen - n_holdout
                train_idx = list(range(n_original + n_train_arcgen))
                holdout_idx = list(range(n_original + n_train_arcgen, N))
            else:
                train_idx = list(range(N))
                holdout_idx = None

            for arch in FAST_LADDER:
                for seed in (0,):
                    net, cost = _eval_candidate(
                        arch, seed, X_full, T_full, train_idx, holdout_idx,
                        task, task_num, SCREEN_STEPS
                    )
                    if net is not None and cost < best_cost:
                        best_cost = cost
                        best_net = net

    # ---- Phase 2b: Full CNN ladder (only if fast pass found nothing) ----
    FULL_LADDER = (
        [[(c, k), (10, k)] for k in (3, 5) for c in (4, 8, 12, 16, 24)] +
        [[(c, 3), (c, 3), (10, 3)] for c in (8, 12, 16)]
    )
    if is_same_shape and best_cost >= target_cost:
        print(f"task{task_num:03d}: Phase 2b (full CNN, {len(FULL_LADDER)} archs x {len(SEEDS)} seeds)...", flush=True)
        if X_full is None:
            X_full, T_full = _encode(task)
        if X_full is not None:
            N = X_full.shape[0]
            n_original = len(task["train"]) + len(task["test"])
            n_arcgen = N - n_original

            if n_arcgen >= 5:
                n_holdout = max(1, int(n_arcgen * HOLDOUT_RATIO))
                n_train_arcgen = n_arcgen - n_holdout
                train_idx = list(range(n_original + n_train_arcgen))
                holdout_idx = list(range(n_original + n_train_arcgen, N))
            else:
                train_idx = list(range(N))
                holdout_idx = None

            for arch in FULL_LADDER:
                for seed in SEEDS:
                    net, cost = _eval_candidate(
                        arch, seed, X_full, T_full, train_idx, holdout_idx,
                        task, task_num, SCREEN_STEPS
                    )
                    if net is not None and cost < best_cost:
                        best_cost = cost
                        best_net = net

    # ---- Phase 3: Multi-channel lstsq conv (only if no improvement yet) ----
    if is_same_shape and best_cost >= target_cost:
        print(f"task{task_num:03d}: Phase 3 (multi-channel CNN)...", flush=True)
        X_full, T_full = _encode(task)
        if X_full is not None:
            N = X_full.shape[0]
            n_original = len(task["train"]) + len(task["test"])
            n_arcgen = N - n_original

            if n_arcgen >= 5:
                n_holdout = max(1, int(n_arcgen * HOLDOUT_RATIO))
                n_train_arcgen = n_arcgen - n_holdout
                train_idx = list(range(n_original + n_train_arcgen))
                holdout_idx = list(range(n_original + n_train_arcgen, N))
            else:
                train_idx = list(range(N))
                holdout_idx = None

            for C in (4, 8, 16, 24):
                for k in (3, 5):
                    arch = [(C, k), (10, 1)]
                    for seed in (0, 1, 2):
                        net, cost = _eval_candidate(
                            arch, seed, X_full, T_full, train_idx, holdout_idx,
                            task, task_num, SCREEN_STEPS
                        )
                        if net is not None and cost < best_cost:
                            best_cost = cost
                            best_net = net

    # ---- Phase 4: lstsq conv -> CNN residual (only if no improvement yet) ----
    if is_same_shape and best_cost >= target_cost:
        import torch.nn as nn

        X_full, T_full = _encode(task)
        if X_full is not None:
            # Try lstsq conv to reduce the residual, then CNN on top
            # Only try if lstsq conv doesn't already solve it
            exs = task["train"] + task["test"] + task.get("arc-gen", [])
            for base_k in (3, 5, 7, 9):
                X_patches, Y_patches = solvers._patches(exs, base_k)
                if X_patches is None or len(X_patches) == 0:
                    continue
                W = np.zeros((10, 10 * base_k * base_k), np.float32)
                for b in range(10):
                    y = np.where(Y_patches == b, 1.0, -1.0).astype(np.float32)
                    W[b] = np.linalg.lstsq(X_patches, y, rcond=None)[0]
                scores = X_patches @ W.T
                pred = (scores > 0).astype(int)
                base_acc = ((pred.sum(1) == 1) & (pred.argmax(1) == Y_patches)).mean()
                if base_acc < 0.9:
                    continue  # lstsq base too weak

                # Build base conv net
                w = W.reshape(10, 10, base_k, base_k)
                wt = helper.make_tensor("W0", TensorProto.FLOAT, [10, 10, base_k, base_k],
                                        w.flatten().tolist())
                base_node = helper.make_node("Conv", ["input", "W0"], ["base_out"],
                                             kernel_shape=[base_k, base_k],
                                             pads=[base_k // 2] * 4)

                # Try adding a CNN refinement layer on top
                for refine_k in (1, 3, 5):
                    for seed in SEEDS:
                        try:
                            torch.manual_seed(seed)
                            refine = nn.Conv2d(10, 10, refine_k, padding=refine_k // 2, bias=False)

                            # Compute base conv output for all examples
                            base_w_tensor = torch.from_numpy(w).float()
                            dev = next(refine.parameters()).device
                            base_w_tensor = base_w_tensor.to(dev)
                            with torch.no_grad():
                                base_out = torch.nn.functional.conv2d(
                                    X_full, base_w_tensor,
                                    padding=base_k // 2
                                )

                            # Train refinement: target T, input base_out
                            MARGIN = 1.0
                            opt = torch.optim.Adam(refine.parameters(), lr=0.02)
                            converged = False
                            for s in range(TRAIN_STEPS):
                                opt.zero_grad()
                                loss = torch.relu(MARGIN - T_full * refine(base_out)).mean()
                                loss.backward()
                                opt.step()
                                if s % CHECK_EVERY == 0:
                                    with torch.no_grad():
                                        pred = (refine(base_out) > 0).float()
                                    if torch.equal(pred, (T_full > 0).float()):
                                        converged = True
                                        break
                            if not converged:
                                with torch.no_grad():
                                    pred = (refine(base_out) > 0).float()
                                converged = torch.equal(pred, (T_full > 0).float())

                            if not converged:
                                continue

                            # Export combined ONNX: base_conv -> refine_conv
                            rw = refine.weight.detach().cpu().numpy().astype(np.float32)
                            rwt = helper.make_tensor("W1", TensorProto.FLOAT,
                                                     list(rw.shape), rw.flatten().tolist())
                            refine_node = helper.make_node(
                                "Conv", ["base_out", "W1"], ["output"],
                                kernel_shape=[refine_k, refine_k],
                                pads=[refine_k // 2] * 4
                            )
                            base_out_vi = helper.make_tensor_value_info(
                                "base_out", TensorProto.FLOAT, [1, 10, 30, 30]
                            )
                            net = _make_model([base_node, refine_node], [wt, rwt],
                                              value_info=[base_out_vi])

                            cost, pts, r = _net_cost_full(net, task, task_num)
                            if r["passed"] and cost < best_cost:
                                best_cost = cost
                                best_net = net

                        except Exception:
                            continue

                if best_net is not None and best_cost < target_cost:
                    break  # Found improvement, stop searching base_k

    # ---- Report ----
    elapsed = time.time() - t0
    if best_net is not None and best_cost < target_cost:
        os.makedirs(OUTD, exist_ok=True)
        onnx.save(best_net, os.path.join(OUTD, f"task{task_num:03d}.onnx"))
        pts_old = round(25.0 - math.log(max(1, target_cost)), 2)
        pts_new = round(25.0 - math.log(max(1, best_cost)), 2)
        win = {
            "cost": best_cost,
            "old": target_cost,
            "old_pts": pts_old,
            "new_pts": pts_new,
        }
        print(f"task{task_num:03d}: WIN cost {target_cost}->{best_cost} "
              f"pts +{pts_new - pts_old:.2f} ({elapsed:.0f}s)", flush=True)
        return task_num, win
    else:
        print(f"task{task_num:03d}: no improvement "
              f"(best={best_cost} vs target={target_cost}) ({elapsed:.0f}s)", flush=True)
        return task_num, None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    use_parallel = "--parallel" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--parallel"]

    if args:
        nums = [int(x) for x in args]
        blend4 = _load_blend4()
        tasks = [(n, blend4[n][0]) for n in nums if n in blend4]
    else:
        tasks = get_top50_tasks()

    print(f"improve2: {len(tasks)} tasks", flush=True)
    for n, c in tasks[:10]:
        print(f"  task{n:03d}: cost={c}", flush=True)
    if len(tasks) > 10:
        print(f"  ... and {len(tasks) - 10} more", flush=True)

    wins = {}
    t_total = time.time()

    if use_parallel:
        # Use spawn to avoid MPS + fork deadlocks on macOS
        import multiprocessing as mp
        mp.set_start_method("spawn", force=True)
        n_workers = min(4, len(tasks))
        print(f"  Running with {n_workers} workers (spawn)", flush=True)
        with mp.Pool(n_workers) as pool:
            for task_num, win in pool.map(_solve_task, tasks):
                if win is not None:
                    wins[task_num] = win
    else:
        for task_args in tasks:
            task_num, win = _solve_task(task_args)
            if win is not None:
                wins[task_num] = win

    elapsed_total = time.time() - t_total
    total_pts = sum(w["new_pts"] - w["old_pts"] for w in wins.values())

    print(f"\n=== {len(wins)} wins, +{total_pts:.2f} pts total, "
          f"{elapsed_total:.0f}s elapsed ===", flush=True)

    json.dump(wins, open(os.path.join(ROOT, "improve2_wins.json"), "w"), indent=2)
    print(f"Wrote {os.path.join(ROOT, 'improve2_wins.json')}", flush=True)


if __name__ == "__main__":
    main()
