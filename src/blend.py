"""Blend: per task, pick cheapest net (across all bundle sources) that passes current-rules harness."""
import sys, os, glob, json, csv, math, shutil
sys.path.insert(0, os.path.dirname(__file__))
import onnx, golf

OUT = os.path.join(os.path.dirname(__file__), "..", "blend")
SRCS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "bundles", "*")))


def src_file(src, n):
    for cand in (f"{src}/task{n:03d}.onnx", f"{src}/submission/task{n:03d}.onnx"):
        if os.path.exists(cand):
            return cand
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    # seed best from v205 manifest
    man = {int(r["task"]): float(r["cost"]) for r in csv.DictReader(open("bundles/v205/v205_costs.csv"))}
    best = {}  # task -> (cost, path)
    for n in range(1, 401):
        f = src_file("bundles/v205", n)
        best[n] = (man.get(n, 1e18), f)
    total0 = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
    print(f"seed (v205) total={total0:.2f}", flush=True)

    improved = 0
    for src in SRCS:
        if "v205" in src:
            continue
        sname = os.path.basename(src)
        for n in range(1, 401):
            f = src_file(src, n)
            if not f:
                continue
            cur_cost = best[n][0]
            try:
                m = onnx.load(f)
                par = golf.ng.calculate_params(m)
            except Exception:
                continue
            if par is None or par >= cur_cost:  # params alone >= best cost -> can't win
                continue
            if not golf.quick_pass(m, golf.load_task(n)):
                continue
            r = golf.score(m, golf.load_task(n), n)
            if r["passed"] and (r["memory"] + r["params"]) < cur_cost:
                best[n] = (r["memory"] + r["params"], f)
                improved += 1
        tot = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
        print(f"after {sname}: total={tot:.2f} improved={improved}", flush=True)

    # write blend dir + summary
    for n in range(1, 401):
        shutil.copy(best[n][1], f"{OUT}/task{n:03d}.onnx")
    tot = sum(max(1.0, 25 - math.log(max(1.0, c))) for c, _ in best.values())
    json.dump({str(n): {"cost": best[n][0], "src": best[n][1]} for n in best}, open(f"{OUT}/../blend_pick.json", "w"))
    print(f"\n=== BLEND total={tot:.2f} (seed {total0:.2f}, +{tot-total0:.2f}) improved={improved} ===", flush=True)


if __name__ == "__main__":
    main()
