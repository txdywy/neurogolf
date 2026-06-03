"""Run solvers across all tasks, score, save best passing net per task."""
import sys, glob, json, os, pathlib
sys.path.insert(0, os.path.dirname(__file__))
import onnx
import golf, solvers

NETS = pathlib.Path(__file__).resolve().parent.parent / "nets"


def run(task_nums=None):
    NETS.mkdir(exist_ok=True)
    files = sorted(glob.glob(str(golf.DATA / "task*.json")))
    results = {}
    total = 0.0
    solved = 0
    for f in files:
        n = int(f.split("task")[-1].split(".")[0])
        if task_nums and n not in task_nums:
            continue
        task = json.load(open(f))
        best = None
        for solve in solvers.SOLVERS:
            try:
                net = solve(task)
            except Exception:
                net = None
            if net is None:
                continue
            r = golf.score(net, task, n)
            if r["passed"] and (best is None or r["points"] > best[1]["points"]):
                best = (net, r)
        if best:
            onnx.save(best[0], NETS / f"task{n:03d}.onnx")
            total += best[1]["points"]
            solved += 1
            results[n] = best[1]
            print(f"task{n:03d}: PASS {best[1]['points']:.2f}pts mem={best[1]['memory']} par={best[1]['params']}")
        else:
            results[n] = {"passed": False}
    print(f"\n=== solved {solved}/{len(results)} | total {total:.1f} pts | "
          f"max possible {25*len(results)} ===")
    json.dump({str(k): v for k, v in results.items()}, open(NETS.parent / "results.json", "w"))
    return results


if __name__ == "__main__":
    args = [int(x) for x in sys.argv[1:]] or None
    run(args)
