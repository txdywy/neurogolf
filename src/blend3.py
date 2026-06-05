"""Comprehensive blend: seed from current best, try ALL usable bundles including n6252."""
import sys, os, glob, json, math, hashlib, shutil
from multiprocessing import Pool
import onnx

sys.path.insert(0, os.path.dirname(__file__))
import golf

ROOT = os.path.join(os.path.dirname(__file__), "..")

# All usable bundles (no forbidden ops)
USABLE_BUNDLES = [
    "n6252", "m6208", "kojimar", "konbu",
    "b6113", "j6029", "0", "a6225", "v205",
]

POISON = {66, 219, 255, 285, 319, 324, 366}


def all_candidates(n):
    """Every taskNNN.onnx anywhere under bundles/."""
    return glob.glob(os.path.join(ROOT, "bundles", "**", f"task{n:03d}.onnx"), recursive=True)


def score_job(args):
    """Worker: return (task, cost, path) if passes, else None."""
    import golf as _golf
    import onnx as _onnx
    n, path = args
    try:
        m = _onnx.load(path)
        if not _golf.quick_pass(m, _golf.load_task(n)):
            return None
        r = _golf.score(m, _golf.load_task(n), n)
    except Exception:
        return None
    if r["passed"]:
        cost = (r["memory"] or 0) + (r["params"] or 0)
        return (n, cost, path)
    return None


def main():
    # Seed from current blend_pick.json
    bp = json.load(open(os.path.join(ROOT, "blend_pick.json")))
    best = {}
    for k, (cost, path) in bp.items():
        best[int(k)] = (cost, path)

    total0 = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
    print(f"Seed total: {total0:.2f} from {len(best)} tasks", flush=True)

    # Build candidate jobs: all bundles except what's already the best
    jobs, seen = [], set()
    for n in range(1, 401):
        if n in POISON:
            continue
        for f in all_candidates(n):
            # Skip if this is the exact same file as current best
            if best.get(n, (None, None))[1] and os.path.abspath(f) == os.path.abspath(best[n][1]):
                continue
            # Skip forbidden bundles
            if any(bad in f for bad in ["/a6272/", "/a6281/", "/a6284/", "/a6285/", "/a6323/", "/a6335/"]):
                continue
            # Dedup by hash
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            if (n, h) in seen:
                continue
            seen.add((n, h))
            # Quick param prune
            try:
                par = golf.ng.calculate_params(onnx.load(f))
            except Exception:
                continue
            if par is None or par >= best[n][0]:
                continue
            jobs.append((n, f))

    print(f"Candidate jobs after dedup+prune: {len(jobs)}", flush=True)

    improved = 0
    with Pool(8) as p:
        for res in p.imap_unordered(score_job, jobs, chunksize=4):
            if res:
                n, cost, path = res
                if cost < best[n][0]:
                    old_cost = best[n][0]
                    best[n] = (cost, path)
                    improved += 1
                    gain = max(1.0, 25 - math.log(max(1.0, cost))) - max(1.0, 25 - math.log(max(1.0, old_cost)))
                    print(f"  IMPROVED task{n:03d}: {old_cost} -> {cost} (+{gain:.3f} pts)", flush=True)

    # Write results
    os.makedirs(os.path.join(ROOT, "blend3"), exist_ok=True)
    for n in range(1, 401):
        shutil.copy(best[n][1], os.path.join(ROOT, f"blend3/task{n:03d}.onnx"))

    tot = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
    json.dump(
        {str(n): [best[n][0], best[n][1]] for n in best},
        open(os.path.join(ROOT, "blend3_pick.json"), "w"),
    )
    print(f"\n=== BLEND3 total={tot:.2f} (seed {total0:.2f}, +{tot-total0:.2f}, {improved} improvements) ===", flush=True)


if __name__ == "__main__":
    main()
