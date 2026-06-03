"""Analyze all 400 tasks: categorize transformation types to guide golf solvers."""
import json, glob, collections
import numpy as np

DATA = "data"


def grids(ex):
    return np.array(ex["input"]), np.array(ex["output"])


def all_examples(task):
    return task["train"] + task["test"] + task.get("arc-gen", [])


def classify(task):
    exs = all_examples(task)
    same_shape = all(np.array(e["input"]).shape == np.array(e["output"]).shape for e in exs)
    identity = same_shape and all(np.array_equal(*grids(e)) for e in exs)
    # constant output: every output identical
    outs = [np.array(e["output"]) for e in exs]
    const_out = all(o.shape == outs[0].shape and np.array_equal(o, outs[0]) for o in outs)
    # consistent cellwise color map (only meaningful if same shape)
    color_map = None
    if same_shape and not identity:
        m = {}
        ok = True
        for e in exs:
            i, o = grids(e)
            for a, b in zip(i.flatten(), o.flatten()):
                if a in m and m[a] != b:
                    ok = False; break
                m[a] = b
            if not ok: break
        color_map = m if ok else None
    # shape ratio consistency (output = k_h*in_h, k_w*in_w)
    ratios = set()
    ratio_ok = True
    for e in exs:
        i, o = grids(e)
        ih, iw = i.shape; oh, ow = o.shape
        if ih == 0 or iw == 0 or oh % ih or ow % iw:
            ratio_ok = False; break
        ratios.add((oh // ih, ow // iw))
    ratio = ratios.pop() if (ratio_ok and len(ratios) == 1) else None
    # geometric: output is a fixed transform of input (same shape required for flips/rot180; transpose for rot90)
    geo = []
    if same_shape and not identity:
        cands = {"flip_lr": lambda a: a[:, ::-1], "flip_ud": lambda a: a[::-1],
                 "rot180": lambda a: a[::-1, ::-1], "transpose": lambda a: a.T}
        for name, fn in cands.items():
            if all(np.array_equal(fn(np.array(e["input"])), np.array(e["output"])) for e in exs):
                geo.append(name)
    return {"same_shape": same_shape, "identity": identity, "const_out": const_out,
            "color_map": color_map is not None, "ratio": ratio, "geo": geo,
            "n_ex": len(exs)}


def main():
    files = sorted(glob.glob(f"{DATA}/task*.json"))
    cats = collections.Counter()
    ratio_ct = collections.Counter()
    geo_ct = collections.Counter()
    details = {}
    for f in files:
        n = int(f.split("task")[-1].split(".")[0])
        task = json.load(open(f))
        c = classify(task)
        details[n] = c
        if c["identity"]: cats["identity"] += 1
        elif c["const_out"]: cats["const_out"] += 1
        elif c["color_map"]: cats["color_map"] += 1
        elif c["geo"]: cats["geo"] += 1
        elif c["ratio"]: cats["tiling/ratio"] += 1
        elif c["same_shape"]: cats["same_shape_other"] += 1
        else: cats["shape_change_other"] += 1
        if c["ratio"]: ratio_ct[c["ratio"]] += 1
        for g in c["geo"]: geo_ct[g] += 1
    print("=== CATEGORY COUNTS (priority order) ===")
    for k, v in cats.most_common():
        print(f"  {k:24s} {v}")
    print("=== SHAPE RATIOS (output/input) ===")
    for k, v in ratio_ct.most_common():
        print(f"  {k}: {v}")
    print("=== GEOMETRIC ===")
    for k, v in geo_ct.most_common():
        print(f"  {k}: {v}")
    json.dump(details, open("analysis.json", "w"))
    print("wrote analysis.json")


if __name__ == "__main__":
    main()
