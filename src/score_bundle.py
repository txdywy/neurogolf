"""Score a directory of taskNNN.onnx against task data using the parity harness."""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(__file__))
import onnx, golf


def run(bundle_dir, nums=None):
    total, npass, fails = 0.0, 0, []
    files = sorted(glob.glob(os.path.join(bundle_dir, "task*.onnx")))
    for f in files:
        n = int(os.path.basename(f).split("task")[1].split(".")[0])
        if nums and n not in nums:
            continue
        task = golf.load_task(n)
        try:
            r = golf.score(onnx.load(f), task, n)
        except Exception as e:
            r = {"passed": False, "points": 0.0, "reason": str(e)[:60]}
        if r["passed"]:
            npass += 1
            total += r["points"]
        else:
            fails.append((n, r.get("reason", "wrong")))
        print(f"task{n:03d}: {'OK ' if r['passed'] else 'FAIL'} {r['points']:.2f} "
              f"mem={r.get('memory')} par={r.get('params')} {r.get('reason','')}", flush=True)
    print(f"\n=== pass {npass} | total {total:.2f} pts | fails {len(fails)} ===", flush=True)
    if fails:
        print("FAILS:", fails[:40], flush=True)
    return total, fails


if __name__ == "__main__":
    d = sys.argv[1]
    nums = [int(x) for x in sys.argv[2:]] or None
    run(d, nums)
