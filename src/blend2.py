"""Fast blend: seed from m6208, dedup by hash, prune by params, parallel-score survivors."""
import sys, os, glob, json, math, hashlib, shutil
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import onnx

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRCS = sorted(glob.glob(os.path.join(ROOT, "bundles", "*")))


def src_file(src, n):
    for c in (f"{src}/task{n:03d}.onnx", f"{src}/submission/task{n:03d}.onnx"):
        if os.path.exists(c):
            return c
    return None


def all_candidates(n):
    """Every taskNNN.onnx anywhere under bundles/ (any subdir)."""
    return glob.glob(os.path.join(ROOT, "bundles", "**", f"task{n:03d}.onnx"), recursive=True)


POISON = {66, 219, 255, 285, 319, 324, 366}  # locally pass, fail Kaggle grader


def score_job(args):
    """Worker: return (task, cost, path) if passes current rules and cost<seed, else None."""
    import golf
    n, path = args
    try:
        m = onnx.load(path)
        if not golf.quick_pass(m, golf.load_task(n)):
            return None
        r = golf.score(m, golf.load_task(n), n)
    except Exception:
        return None
    if r["passed"]:
        return (n, r["memory"] + r["params"], path)
    return None


def main():
    seed = {int(k): v for k, v in json.load(open(f"{ROOT}/m6208_costs.json")).items()}
    best = {n: (seed.get(n, 1e18), src_file(f"{ROOT}/bundles/m6208", n)) for n in range(1, 401)}
    total0 = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())

    # build dedup'd, params-pruned job list
    jobs, seen = [], set()
    import golf
    for n in range(1, 401):
        if n in POISON:
            continue
        for f in all_candidates(n):
            if "m6208" in f:
                continue
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            if (n, h) in seen:
                continue
            seen.add((n, h))
            try:
                par = golf.ng.calculate_params(onnx.load(f))
            except Exception:
                continue
            if par is None or par >= best[n][0]:
                continue
            jobs.append((n, f))
    print(f"seed total={total0:.2f} | candidate jobs after dedup+prune: {len(jobs)}", flush=True)

    with Pool(8) as p:
        for res in p.imap_unordered(score_job, jobs, chunksize=4):
            if res:
                n, cost, path = res
                if cost < best[n][0]:
                    best[n] = (cost, path)

    os.makedirs(f"{ROOT}/blend", exist_ok=True)
    for n in range(1, 401):
        shutil.copy(best[n][1], f"{ROOT}/blend/task{n:03d}.onnx")
    tot = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
    json.dump({str(n): best[n] for n in best}, open(f"{ROOT}/blend_pick.json", "w"))
    print(f"=== BLEND total={tot:.2f} (seed {total0:.2f}, +{tot-total0:.2f}) ===", flush=True)


if __name__ == "__main__":
    main()
