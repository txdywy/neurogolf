"""ONNX graph optimizer for NeuroGolf nets.

Applies structural rewrites that reduce measured cost (params + memory)
while preserving correctness.  Each optimisation is verified via
golf.quick_pass() before being kept.

Usage:
    python optimize_onnx.py <task_num> <onnx_path> [--out PATH]

Optimisations applied (in order):
  1. Remove unused initializers
  2. Remove dead Constant nodes
  3. Deduplicate identical initializers
  4. Remove identity Transpose / Reshape nodes
  5. Fuse Cast(bool)->Mul into Where (bool mask multiply pattern)
  6. Simplify Pad+Slice when Slice undoes the Pad
  7. Convert fp32 weights to fp16 when that reduces total cost
"""

import argparse
import hashlib
import math
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

# ── project setup ──────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
_DATA = os.path.join(_ROOT, "data", "neurogolf_utils")
if _DATA not in sys.path:
    sys.path.insert(0, _DATA)

import golf  # noqa: E402

# ── helpers ────────────────────────────────────────────────────────────
_FLOAT16 = TensorProto.FLOAT16


def _shallow_copy(model):
    """Fast protobuf-level deep copy."""
    return onnx.load_from_string(model.SerializeToString())


def _used_names(model):
    """Return the set of tensor names referenced by any node input/output."""
    names = set()
    for n in model.graph.node:
        for t in list(n.input) + list(n.output):
            if t:
                names.add(t)
    return names


def _build_node_index(model):
    """Build output_name -> node and node_name -> node maps."""
    out_map = {}
    name_map = {}
    for n in model.graph.node:
        name_map[n.name] = n
        for o in n.output:
            if o:
                out_map[o] = n
    return out_map, name_map


def _find_tensor_value(model, name):
    """Look up an initializer's numpy array by name."""
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def _find_zero_init(model, dtype, shape=()):
    """Find an existing zero-valued initializer of the given dtype and shape."""
    target = np.zeros(shape, dtype=onnx.helper.tensor_dtype_to_np_dtype(dtype))
    for init in model.graph.initializer:
        if init.data_type != dtype:
            continue
        if list(init.dims) != list(target.shape):
            continue
        arr = numpy_helper.to_array(init)
        if np.all(arr == 0):
            return init.name
    return None


# ── optimisation passes ───────────────────────────────────────────────


def remove_unused(model):
    """Remove initializers not referenced by any node and dead Constant nodes."""
    used = _used_names(model)
    changed = False

    # Remove unused initializers
    kept = []
    for init in model.graph.initializer:
        if init.name in used:
            kept.append(init)
        else:
            changed = True
    if changed:
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)

    # Remove dead Constant nodes (output not used by any other node)
    # Do NOT remove Constants whose output feeds graph.output directly
    output_names = {o.name for o in model.graph.output}
    live_nodes = []
    dead_constants = 0
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output[0] not in used:
            if n.output[0] not in output_names:
                dead_constants += 1
                continue
        live_nodes.append(n)
    if dead_constants:
        del model.graph.node[:]
        model.graph.node.extend(live_nodes)
        changed = True

    return changed


def deduplicate_initializers(model):
    """Replace duplicate initializers that have identical content AND shape."""
    # Group by (content hash, shape, dtype)
    hash_to_name = {}
    name_to_canonical = {}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        h = hashlib.md5(arr.tobytes() + str(init.dims).encode() + str(init.data_type).encode()).hexdigest()
        if h in hash_to_name:
            name_to_canonical[init.name] = hash_to_name[h]
        else:
            hash_to_name[h] = init.name
            name_to_canonical[init.name] = init.name

    dupes = {k: v for k, v in name_to_canonical.items() if k != v}
    if not dupes:
        return False

    # Redirect all references
    for node in model.graph.node:
        for i in range(len(node.input)):
            if node.input[i] in dupes:
                node.input[i] = dupes[node.input[i]]

    # Remove duplicate initializers
    keep_names = set(hash_to_name.values())
    kept = [init for init in model.graph.initializer if init.name in keep_names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return True


def remove_identity_nodes(model):
    """Remove Transpose with identity permutation and Reshape to same shape."""
    changed = False

    # Pass 1: identity Transpose
    out_map, _ = _build_node_index(model)
    removable = {}
    for n in model.graph.node:
        if n.op_type != "Transpose":
            continue
        perm = None
        for a in n.attribute:
            if a.name == "perm":
                perm = list(a.ints)
        # Identity permutations: None (default = reversed) is NOT identity for 4D
        # True identity for 4D: [0, 1, 2, 3]
        if perm is not None and perm == list(range(len(perm))):
            removable[n.output[0]] = n.input[0]
    if removable:
        for n in model.graph.node:
            for i in range(len(n.input)):
                if n.input[i] in removable:
                    n.input[i] = removable[n.input[i]]
        live = [n for n in model.graph.node if n.output[0] not in removable]
        del model.graph.node[:]
        model.graph.node.extend(live)
        changed = True

    # Pass 2: Reshape to same shape
    # This requires knowing the input shape, which needs shape inference.
    # We try: if a Reshape's target shape tensor equals the input's shape,
    # it's a no-op.  But without full shape info we check if the reshape
    # target is the same static shape as input value_info.
    try:
        inferred = onnx.shape_inference.infer_shapes(model, check_type=False)
        vi_map = {}
        for vi in list(inferred.graph.input) + list(inferred.graph.value_info):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                dims = []
                for d in vi.type.tensor_type.shape.dim:
                    if d.HasField("dim_value") and d.dim_value > 0:
                        dims.append(d.dim_value)
                    else:
                        dims = None
                        break
                if dims:
                    vi_map[vi.name] = dims
    except Exception:
        vi_map = {}

    if vi_map:
        out_map, _ = _build_node_index(model)
        removable2 = {}
        for n in model.graph.node:
            if n.op_type != "Reshape":
                continue
            if n.input[0] not in vi_map:
                continue
            input_shape = vi_map[n.input[0]]
            # The second input to Reshape is the target shape tensor
            target_arr = _find_tensor_value(model, n.input[1])
            if target_arr is None:
                continue
            target_shape = list(target_arr)
            # -1 in target means "infer", so skip those
            if -1 in target_shape:
                continue
            # Replace 0 with corresponding input dim (ONNX convention)
            resolved = []
            for j, d in enumerate(target_shape):
                if d == 0 and j < len(input_shape):
                    resolved.append(input_shape[j])
                else:
                    resolved.append(d)
            if resolved == input_shape:
                removable2[n.output[0]] = n.input[0]

        if removable2:
            for n in model.graph.node:
                for i in range(len(n.input)):
                    if n.input[i] in removable2:
                        n.input[i] = removable2[n.input[i]]
            live = [n for n in model.graph.node if n.output[0] not in removable2]
            del model.graph.node[:]
            model.graph.node.extend(live)
            changed = True

    return changed


def fuse_cast_mul(model):
    """Fuse Cast(bool)->Mul(masking) into Where.

    Pattern:  bool_comparison -> Cast(to=FLOAT16/FLOAT) -> Mul(other_value)
    Replace:  Where(bool_comparison, other_value, zero_tensor)

    Only applied when:
    - Cast source produces BOOL (detected via shape inference)
    - Cast target is FLOAT16 or FLOAT
    - At least one consumer of the Cast output is a Mul node
    - A compatible zero tensor already exists in initializers
    - Non-Mul consumers keep the Cast node (only Mul consumers are replaced)
    """
    # Use shape inference to detect BOOL source types
    try:
        inferred = onnx.shape_inference.infer_shapes(model, check_type=False)
    except Exception:
        return False

    vi_map = {}
    for vi in list(inferred.graph.value_info):
        vi_map[vi.name] = vi

    out_map, _ = _build_node_index(model)

    # Find zero tensors for common dtypes
    zero_cache = {}
    for dtype in (_FLOAT16, TensorProto.FLOAT):
        z = _find_zero_init(model, dtype, shape=())
        if z is None:
            for init in model.graph.initializer:
                if init.data_type == dtype:
                    arr = numpy_helper.to_array(init)
                    if np.all(arr == 0):
                        z = init.name
                        break
        zero_cache[dtype] = z

    any_change = False
    # Use output names as keys (unique per node) instead of node.name (often empty)
    dead_muls = {}  # mul_output_name -> where_node
    casts_with_mul_consumers = set()

    for n in model.graph.node:
        if n.op_type != "Cast":
            continue
        # Check source is BOOL via shape inference
        src_vi = vi_map.get(n.input[0])
        if src_vi is None or not src_vi.type.HasField("tensor_type"):
            continue
        if src_vi.type.tensor_type.elem_type != TensorProto.BOOL:
            continue

        to_type = None
        for a in n.attribute:
            if a.name == "to":
                to_type = a.i
        if to_type not in (_FLOAT16, TensorProto.FLOAT):
            continue

        # Find a compatible zero tensor
        zero_name = zero_cache.get(to_type)
        if zero_name is None:
            continue

        # Find Mul consumers and replace each with Where
        mul_consumers = [c for c in model.graph.node if c.op_type == "Mul" and n.output[0] in c.input]
        if not mul_consumers:
            continue

        casts_with_mul_consumers.add(n.name)
        for mul_node in mul_consumers:
            other = [i for i in mul_node.input if i != n.output[0]][0]
            where_node = onnx.helper.make_node(
                "Where",
                [n.input[0], other, zero_name],
                [mul_node.output[0]],
                name=mul_node.output[0],
            )
            dead_muls[mul_node.output[0]] = where_node
            any_change = True

    if not any_change:
        return False

    # Rebuild node list: remove dead Muls (replace with Where in-place)
    # Keep Cast nodes (they may have non-Mul consumers)
    new_nodes = []
    for n in model.graph.node:
        if n.output[0] in dead_muls:
            new_nodes.append(dead_muls[n.output[0]])
            continue
        new_nodes.append(n)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return True


def simplify_pad_slice(model):
    """Remove Pad->Slice when the Slice exactly undoes the Pad.

    Uses shape inference to check that Slice output shape == Pad input shape,
    and that Slice starts match Pad begins on all padded dimensions.
    Only applied when Pad has a single consumer (the Slice).
    """
    # Shape inference for static shapes
    try:
        inferred = onnx.shape_inference.infer_shapes(model, check_type=False)
    except Exception:
        return False

    shape_map = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = []
            for d in vi.type.tensor_type.shape.dim:
                if d.HasField("dim_value") and d.dim_value > 0:
                    dims.append(d.dim_value)
                else:
                    dims = None
                    break
            if dims:
                shape_map[vi.name] = dims

    consumer_count = {}
    for n in model.graph.node:
        for t in n.input:
            if t:
                consumer_count[t] = consumer_count.get(t, 0) + 1

    removable = {}
    remove_nodes = set()

    for n in model.graph.node:
        if n.op_type != "Pad":
            continue
        if consumer_count.get(n.output[0], 0) != 1:
            continue

        # Find Pad's pads value
        pads_name = n.input[1] if len(n.input) > 1 else None
        if pads_name is None:
            continue
        pads_arr = _find_tensor_value(model, pads_name)
        if pads_arr is None:
            continue
        pads = list(pads_arr.flatten().astype(int))
        if len(pads) != 8:
            continue

        # Check that Pad input and its consumer Slice output have the same shape
        pad_input_shape = shape_map.get(n.input[0])
        if pad_input_shape is None:
            continue

        # Find the Slice consumer
        slice_node = None
        for c in model.graph.node:
            if c.op_type == "Slice" and n.output[0] in c.input:
                slice_node = c
                break
        if slice_node is None:
            continue

        slice_output_shape = shape_map.get(slice_node.output[0])
        if slice_output_shape is None:
            continue

        # Quick shape check: if shapes differ, not an identity
        if pad_input_shape != slice_output_shape:
            continue

        # Parse Slice parameters
        starts_arr = _find_tensor_value(model, slice_node.input[1])
        ends_arr = _find_tensor_value(model, slice_node.input[2])
        axes_arr = _find_tensor_value(model, slice_node.input[3]) if len(slice_node.input) > 3 else None
        if starts_arr is None or ends_arr is None:
            continue
        starts = list(starts_arr.flatten().astype(int))
        ends = list(ends_arr.flatten().astype(int))
        axes = list(axes_arr.flatten().astype(int)) if axes_arr is not None else list(range(len(starts)))

        # Check that Slice starts match Pad begins on all sliced axes
        is_identity = True
        for i, ax in enumerate(axes):
            pad_begin = pads[ax]
            if starts[i] != pad_begin:
                is_identity = False
                break
        if not is_identity:
            continue

        # Check steps (if present) are all 1
        if len(slice_node.input) > 4:
            steps_arr = _find_tensor_value(model, slice_node.input[4])
            if steps_arr is not None:
                if not all(s == 1 for s in steps_arr.flatten()):
                    continue

        removable[slice_node.output[0]] = n.input[0]
        remove_nodes.add(n.name)
        remove_nodes.add(slice_node.name)

    if not removable:
        return False

    for n in model.graph.node:
        for i in range(len(n.input)):
            if n.input[i] in removable:
                n.input[i] = removable[n.input[i]]

    live = [n for n in model.graph.node if n.name not in remove_nodes]
    del model.graph.node[:]
    model.graph.node.extend(live)
    return True


def cast_fp32_to_fp16(model):
    """Convert fp32 initializers to fp16 when that reduces total cost.

    For each fp32 multi-element initializer:
    - Check if all consumers have ONLY fp16 inputs (no mixed fp32/fp16)
    - If so, convert to fp16 (halves param count, no Cast needed)
    - If any consumer mixes fp32 and fp16, skip (would break type constraints)
    - Also verify precision is acceptable (allclose after roundtrip)
    """
    # Build dtype map from shape inference
    try:
        inferred = onnx.shape_inference.infer_shapes(model, check_type=False)
    except Exception:
        return False

    dtype_map = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info):
        if vi.type.HasField("tensor_type"):
            dtype_map[vi.name] = vi.type.tensor_type.elem_type

    # fp16 type IDs in ONNX
    _FP16 = TensorProto.FLOAT16
    _FP32 = TensorProto.FLOAT

    fp32_inits = []
    for init in model.graph.initializer:
        if init.data_type == _FP32:
            nelem = math.prod(init.dims) if init.dims else 1
            if nelem > 1:
                fp32_inits.append((init.name, nelem))

    if not fp32_inits:
        return False

    changed = False
    for name, nelem in fp32_inits:
        consumers = [n for n in model.graph.node if name in n.input]
        if not consumers:
            continue

        # Check if ALL consumers can work with fp16 for this input.
        # A consumer is safe if ALL its inputs are fp16 or have no fp32 type
        # info (meaning they're initializers/constants that can be converted).
        safe = True
        for cnode in consumers:
            for inp in cnode.input:
                if not inp:
                    continue
                inp_dtype = dtype_map.get(inp)
                if inp_dtype == _FP32:
                    # This consumer has a confirmed fp32 input -> mixing risk
                    safe = False
                    break
            if not safe:
                break

        if not safe:
            continue

        # Safe to convert - do it
        init_idx = None
        for i, init in enumerate(model.graph.initializer):
            if init.name == name:
                init_idx = i
                break
        if init_idx is None:
            continue

        init = model.graph.initializer[init_idx]
        arr = numpy_helper.to_array(init)
        fp16_arr = arr.astype(np.float16)

        # Precision check
        roundtrip = fp16_arr.astype(np.float32)
        if not np.allclose(arr, roundtrip, atol=1e-3, rtol=1e-3):
            continue

        new_init = numpy_helper.from_array(fp16_arr, name=name)
        del model.graph.initializer[init_idx]
        model.graph.initializer.insert(init_idx, new_init)
        # Update dtype_map so subsequent conversions see this as fp16
        dtype_map[name] = _FP16
        changed = True

    return changed


# ── main pipeline ──────────────────────────────────────────────────────


def optimize(task_num, onnx_path, out_path=None, verbose=True):
    """Load and optimize an ONNX net for the given task.

    Returns (optimized_model, report_dict).
    """
    model = onnx.load(onnx_path)
    examples = golf.load_task(task_num)

    def _log(msg):
        if verbose:
            print(msg, flush=True)

    # Baseline
    _log(f"=== Optimizing task{task_num:03d}: {onnx_path} ===")
    base_score = golf.score(model, examples, task_num)
    if not base_score["passed"]:
        _log(f"  BASELINE FAILS: {base_score}")
        return model, {"baseline": base_score, "optimizations": []}

    base_cost = (base_score["memory"] or 0) + (base_score["params"] or 0)
    _log(f"  Baseline: cost={base_cost}  mem={base_score['memory']}  params={base_score['params']}  pts={base_score['points']:.3f}")

    current_model = model
    current_cost = base_cost
    applied = []

    # Ordered list of optimisations
    opt_passes = [
        ("unused_init", remove_unused),
        ("dedup_init", deduplicate_initializers),
        ("identity_nodes", remove_identity_nodes),
        ("cast_mul_fusion", fuse_cast_mul),
        ("pad_slice", simplify_pad_slice),
        ("fp32_to_fp16", cast_fp32_to_fp16),
    ]

    for opt_name, opt_fn in opt_passes:
        try:
            candidate = _shallow_copy(current_model)
            changed = opt_fn(candidate)
            if not changed:
                _log(f"  [{opt_name}] no changes")
                continue

            # Quick sanity: does it still pass?
            if not golf.quick_pass(candidate, examples):
                _log(f"  [{opt_name}] FAILS quick_pass -- reverted")
                continue

            # Full score
            new_score = golf.score(candidate, examples, task_num)
            if not new_score["passed"]:
                _log(f"  [{opt_name}] FAILS full score -- reverted")
                continue

            new_cost = (new_score["memory"] or 0) + (new_score["params"] or 0)
            if new_cost < current_cost:
                _log(f"  [{opt_name}] KEPT  cost {current_cost} -> {new_cost}  (mem {new_score['memory']}  params {new_score['params']})")
                current_model = candidate
                current_cost = new_cost
                applied.append(opt_name)
            else:
                _log(f"  [{opt_name}] no cost reduction ({current_cost} -> {new_cost}) -- reverted")
        except Exception as e:
            _log(f"  [{opt_name}] ERROR: {e} -- reverted")

    # Final pass: remove unused again (fp32->fp16 may leave dead initializers)
    try:
        candidate = _shallow_copy(current_model)
        if remove_unused(candidate) and golf.quick_pass(candidate, examples):
            new_score = golf.score(candidate, examples, task_num)
            if new_score["passed"]:
                new_cost = (new_score["memory"] or 0) + (new_score["params"] or 0)
                if new_cost <= current_cost:
                    current_model = candidate
                    current_cost = new_cost
                    if "final_cleanup" not in applied:
                        applied.append("final_cleanup")
    except Exception:
        pass

    final_score = golf.score(current_model, examples, task_num)
    final_cost = (final_score["memory"] or 0) + (final_score["params"] or 0)

    _log(f"\n  Final: cost={final_cost}  mem={final_score['memory']}  params={final_score['params']}  pts={final_score['points']:.3f}")
    _log(f"  Delta: {base_cost} -> {final_cost}  ({base_cost - final_cost} saved)")
    _log(f"  Applied: {applied}")

    if out_path:
        onnx.save(current_model, out_path)
        _log(f"  Saved: {out_path}")

    report = {
        "baseline": base_score,
        "final": final_score,
        "applied": applied,
        "cost_delta": base_cost - final_cost,
    }
    return current_model, report


def main():
    parser = argparse.ArgumentParser(description="Optimize a NeuroGolf ONNX net")
    parser.add_argument("task_num", type=int, help="Task number")
    parser.add_argument("onnx_path", type=str, help="Path to input ONNX file")
    parser.add_argument("--out", type=str, default=None, help="Path for optimized output")
    args = parser.parse_args()

    _, report = optimize(args.task_num, args.onnx_path, args.out)
    return report


if __name__ == "__main__":
    main()
