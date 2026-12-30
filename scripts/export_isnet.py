#!/usr/bin/env python3
"""Export ISNet-general-use ONNX to .rmbg v1 FP16 NHWC flat binary + self-verify."""

import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = ROOT / "weights" / "isnet-general-use.onnx"
OUT_PATH = ROOT / "weights" / "isnet-general-use.fp16.rmbg"
PHOTO_PATH = ROOT / "bench" / "assets" / "01_portrait_hair.jpg"

MAGIC = b"RMBGWT01"
VERSION = 1
ARCH_ID = 1  # ISNet-general-use-FP16-NHWC
PAGE_SIZE = 16384
TENSOR_ALIGN = 64

OP_CONV2D = 1
OP_MAXPOOL2D = 2
OP_UPSAMPLE_BILINEAR = 3
OP_CONCAT = 4
OP_ADD = 5
OP_SIGMOID = 6

FLAG_FUSE_RELU = 1 << 0
FLAG_ALIGN_CORNERS = 1 << 1
FLAG_HALF_PIXEL = 1 << 2
FLAG_OUTPUT_FP32 = 1 << 3
FLAG_CONV_IN_4CH = 1 << 4
FLAG_CONV_OUT_1CH = 1 << 5

DTYPE_FP16 = 1
DTYPE_FP32 = 2


def align_up(x, a):
    return (x + a - 1) & ~(a - 1)


def crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == onnx.AttributeProto.INT:
                return int(a.i)
            if a.type == onnx.AttributeProto.INTS:
                return [int(v) for v in a.ints]
            if a.type == onnx.AttributeProto.FLOAT:
                return float(a.f)
            if a.type == onnx.AttributeProto.STRING:
                return a.s.decode("utf-8")
    return default


def infer_shapes_and_prune(model):
    import copy, onnxruntime as ort
    from onnx import helper
    g = model.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    shapes = {}
    for vi in list(g.input) + list(g.output):
        if vi.type.tensor_type.HasField("shape"):
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if all(d > 0 for d in dims):
                shapes[vi.name] = tuple(dims)
    # Expose every node output in a temp model and run one zero input through ORT to capture exact shapes.
    tmp_m = copy.deepcopy(model)
    existing_outs = {o.name for o in tmp_m.graph.output}
    prod0 = {o: n for n in model.graph.node for o in n.output}
    feat_names = set()
    stk = [model.graph.output[0].name]
    vis = set()
    while stk:
        t = stk.pop()
        if t in vis or not t: continue
        vis.add(t)
        nd = prod0.get(t)
        if nd is None: continue
        feat_names.add(t)
        if nd.op_type == "Resize":
            if nd.input[0]: stk.append(nd.input[0])
        elif nd.op_type == "Conv":
            stk.append(nd.input[0])
        else:
            for inp in nd.input:
                if inp and inp not in inits: stk.append(inp)
    for o in sorted(feat_names):
        if o not in existing_outs:
            tmp_m.graph.output.append(helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
            existing_outs.add(o)
    sess = ort.InferenceSession(tmp_m.SerializeToString(), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
    out_names = [o.name for o in tmp_m.graph.output]
    vals = sess.run(out_names, {g.input[0].name: dummy})
    for name, arr in zip(out_names, vals):
        if arr.ndim == 4:
            shapes[name] = tuple(int(x) for x in arr.shape)

    # Trace ancestors of output_image, skipping Shape/Slice/Constant shape subgraphs of Resize.
    out_name = g.output[0].name
    prod = {}
    for n in g.node:
        for o in n.output:
            prod[o] = n

    needed_nodes = set()
    stack = [out_name]
    visited = set()
    while stack:
        t = stack.pop()
        if t in visited or not t:
            continue
        visited.add(t)
        n = prod.get(t)
        if n is None:
            continue
        needed_nodes.add(id(n))
        if n.op_type == "Resize":
            # Only data input[0] is a feature tensor; sizes come from inferred shape!
            if n.input[0]:
                stack.append(n.input[0])
        elif n.op_type == "Conv":
            stack.append(n.input[0])
        else:
            for inp in n.input:
                if inp and inp not in inits:
                    stack.append(inp)

    topo = [n for n in g.node if id(n) in needed_nodes]
    return topo, shapes, inits, out_name


def build_ops(topo, shapes, inits, out_name):
    # Count consumers for Relu fusion into Conv
    consumers = {}
    for n in topo:
        if n.op_type == "Resize":
            inps = [n.input[0]]
        elif n.op_type == "Conv":
            inps = [n.input[0]]
        else:
            inps = [x for x in n.input if x and x not in inits]
        for x in inps:
            consumers.setdefault(x, []).append(n)

    ops = []
    tensors = []  # list of dict(name, dtype, dims, data_bytes)
    tensor_idx_map = {}

    def add_tensor(name, dtype, dims, arr):
        raw = arr.tobytes()
        dims4 = list(dims) + [0] * (4 - len(dims))
        idx = len(tensors)
        tensors.append({
            "name": name,
            "dtype": dtype,
            "ndims": len(dims),
            "dims": dims4[:4],
            "bytes": raw,
            "crc32": crc32_u32(raw),
        })
        tensor_idx_map[name] = idx
        return idx

    # Remap fused Relu output -> Conv output tensor name
    alias = {}

    def resolve(t):
        while t in alias:
            t = alias[t]
        return t

    skip_ids = set()
    for n in topo:
        if id(n) in skip_ids:
            continue
        op_type = n.op_type
        if op_type == "Conv":
            x_name = resolve(n.input[0])
            w = inits[n.input[1]].astype(np.float32)  # [Cout, Cin, Kh, Kw]
            b = inits[n.input[2]].astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros(w.shape[0], dtype=np.float32)
            out_t = n.output[0]
            fuse_relu = False
            cons = consumers.get(out_t, [])
            if len(cons) == 1 and cons[0].op_type == "Relu":
                relu_node = cons[0]
                skip_ids.add(id(relu_node))
                alias[relu_node.output[0]] = out_t
                fuse_relu = True

            _, c_in, h_in, w_in = shapes[n.input[0]]
            _, c_out, h_out, w_out = shapes[out_t]
            kh, kw = get_attr(n, "kernel_shape", [w.shape[2], w.shape[3]])
            sh, sw = get_attr(n, "strides", [1, 1])
            pads = get_attr(n, "pads", [0, 0, 0, 0])
            ph, pw, pad_b, pad_r = pads
            dh, dw = get_attr(n, "dilations", [1, 1])
            groups = get_attr(n, "group", 1)
            assert groups == 1, f"Unexpected group={groups} in {n.name}"
            assert ph == pad_b and pw == pad_r, f"Asym pad {pads} in {n.name}"

            flags = FLAG_FUSE_RELU if fuse_relu else 0
            clean_name = n.name.strip("/").replace("/", "_")[:52]
            if c_in == 3:
                flags |= FLAG_CONV_IN_4CH
                # [Cout, Kh, Kw, 4] FP16
                wp = np.zeros((c_out, kh, kw, 4), dtype=np.float16)
                wp[:, :, :, :3] = np.transpose(w, (0, 2, 3, 1)).astype(np.float16)
                w_idx = add_tensor(clean_name + ".w", DTYPE_FP16, (c_out, kh, kw, 4), wp)
            elif c_out == 1:
                flags |= FLAG_CONV_OUT_1CH
                # [Cout, Kh, Kw, Cin] FP16
                wp = np.transpose(w, (0, 2, 3, 1)).astype(np.float16)
                w_idx = add_tensor(clean_name + ".w", DTYPE_FP16, (c_out, kh, kw, c_in), wp)
            else:
                # General [Kh*Kw*Cin, align_up(Cout, 8)] FP16
                n_pad = align_up(c_out, 8)
                k_dim = kh * kw * c_in
                wp_nhwc = np.transpose(w, (2, 3, 1, 0)).reshape(k_dim, c_out)
                wp = np.zeros((k_dim, n_pad), dtype=np.float16)
                wp[:, :c_out] = wp_nhwc.astype(np.float16)
                w_idx = add_tensor(clean_name + ".w", DTYPE_FP16, (k_dim, n_pad), wp)

            b_idx = add_tensor(clean_name + ".b", DTYPE_FP32, (c_out,), b.astype(np.float32))
            ops.append({
                "op_type": OP_CONV2D, "flags": flags,
                "in0_name": x_name, "in1_name": None, "out_name": out_t,
                "w_tensor": w_idx, "b_tensor": b_idx,
                "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": ph, "pw": pw, "dh": dh, "dw": dw,
                "h_in": h_in, "w_in": w_in, "c_in": c_in,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": 0, "pad_b": pad_b, "pad_r": pad_r, "groups": groups,
            })
        elif op_type == "MaxPool":
            x_name = resolve(n.input[0])
            out_t = n.output[0]
            _, c_in, h_in, w_in = shapes[n.input[0]]
            _, c_out, h_out, w_out = shapes[out_t]
            kh, kw = get_attr(n, "kernel_shape", [2, 2])
            sh, sw = get_attr(n, "strides", [2, 2])
            pads = get_attr(n, "pads", [0, 0, 0, 0])
            ops.append({
                "op_type": OP_MAXPOOL2D, "flags": 0,
                "in0_name": x_name, "in1_name": None, "out_name": out_t,
                "w_tensor": -1, "b_tensor": -1,
                "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": pads[0], "pw": pads[1], "dh": 1, "dw": 1,
                "h_in": h_in, "w_in": w_in, "c_in": c_in,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": 0, "pad_b": pads[2], "pad_r": pads[3], "groups": 1,
            })
        elif op_type == "Resize":
            x_name = resolve(n.input[0])
            out_t = n.output[0]
            _, c_in, h_in, w_in = shapes[n.input[0]]
            _, c_out, h_out, w_out = shapes[out_t]
            ctm = get_attr(n, "coordinate_transformation_mode", "half_pixel")
            flags = FLAG_HALF_PIXEL if ctm == "half_pixel" else (FLAG_ALIGN_CORNERS if ctm == "align_corners" else 0)
            ops.append({
                "op_type": OP_UPSAMPLE_BILINEAR, "flags": flags,
                "in0_name": x_name, "in1_name": None, "out_name": out_t,
                "w_tensor": -1, "b_tensor": -1,
                "kh": 0, "kw": 0, "sh": 0, "sw": 0, "ph": 0, "pw": 0, "dh": 0, "dw": 0,
                "h_in": h_in, "w_in": w_in, "c_in": c_in,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": 0, "pad_b": 0, "pad_r": 0, "groups": 1,
            })
        elif op_type == "Concat":
            assert len(n.input) == 2
            x0 = resolve(n.input[0])
            x1 = resolve(n.input[1])
            out_t = n.output[0]
            _, c0, h_in, w_in = shapes[n.input[0]]
            _, c1, h1, w1 = shapes[n.input[1]]
            assert h_in == h1 and w_in == w1
            _, c_out, h_out, w_out = shapes[out_t]
            assert c0 + c1 == c_out
            ops.append({
                "op_type": OP_CONCAT, "flags": 0,
                "in0_name": x0, "in1_name": x1, "out_name": out_t,
                "w_tensor": -1, "b_tensor": -1,
                "kh": 0, "kw": 0, "sh": 0, "sw": 0, "ph": 0, "pw": 0, "dh": 0, "dw": 0,
                "h_in": h_in, "w_in": w_in, "c_in": c0,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": c1, "pad_b": 0, "pad_r": 0, "groups": 1,
            })
        elif op_type == "Add":
            assert len(n.input) == 2
            x0 = resolve(n.input[0])
            x1 = resolve(n.input[1])
            out_t = n.output[0]
            _, c_in, h_in, w_in = shapes[n.input[0]]
            _, c_out, h_out, w_out = shapes[out_t]
            ops.append({
                "op_type": OP_ADD, "flags": 0,
                "in0_name": x0, "in1_name": x1, "out_name": out_t,
                "w_tensor": -1, "b_tensor": -1,
                "kh": 0, "kw": 0, "sh": 0, "sw": 0, "ph": 0, "pw": 0, "dh": 0, "dw": 0,
                "h_in": h_in, "w_in": w_in, "c_in": c_in,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": 0, "pad_b": 0, "pad_r": 0, "groups": 1,
            })
        elif op_type == "Sigmoid":
            x_name = resolve(n.input[0])
            out_t = n.output[0]
            _, c_in, h_in, w_in = shapes[n.input[0]]
            _, c_out, h_out, w_out = shapes[out_t]
            ops.append({
                "op_type": OP_SIGMOID, "flags": FLAG_OUTPUT_FP32,
                "in0_name": x_name, "in1_name": None, "out_name": out_t,
                "w_tensor": -1, "b_tensor": -1,
                "kh": 0, "kw": 0, "sh": 0, "sw": 0, "ph": 0, "pw": 0, "dh": 0, "dw": 0,
                "h_in": h_in, "w_in": w_in, "c_in": c_in,
                "h_out": h_out, "w_out": w_out, "c_out": c_out,
                "in1_c": 0, "pad_b": 0, "pad_r": 0, "groups": 1,
            })
        else:
            raise ValueError(f"Unsupported op: {op_type} ({n.name})")

    return ops, tensors, resolve(out_name)


def allocate_slots(ops, input_name, output_name):
    # Static liveness analysis with greedy slot reuse to minimize GPU activation memory.
    last_use = {output_name: len(ops)}
    for i, op in enumerate(ops):
        last_use[op["in0_name"]] = max(last_use.get(op["in0_name"], -1), i)
        if op["in1_name"] is not None:
            last_use[op["in1_name"]] = max(last_use.get(op["in1_name"], -1), i)

    # Slot 0 is reserved for network input [1024, 1024, 4] FP16.
    # Final output slot gets flagged as FP32 output slot.
    slots = [{"max_bytes": 1024 * 1024 * 4 * 2, "max_c": 4, "flags": 1}]
    name_to_slot = {input_name: 0}
    slot_owner = {0: input_name}

    def op_out_bytes(op):
        if op["op_type"] == OP_SIGMOID and (op["flags"] & FLAG_OUTPUT_FP32):
            return op["h_out"] * op["w_out"] * op["c_out"] * 4
        return op["h_out"] * op["w_out"] * op["c_out"] * 2

    def is_slot_free(s_idx, cur_i):
        owner = slot_owner.get(s_idx)
        if owner is None:
            return True
        if s_idx == 0:
            return False  # keep input slot dedicated
        return last_use.get(owner, -1) < cur_i

    for i, op in enumerate(ops):
        op["in0_slot"] = name_to_slot[op["in0_name"]]
        op["in1_slot"] = name_to_slot[op["in1_name"]] if op["in1_name"] is not None else -1

        need_bytes = op_out_bytes(op)
        is_fp32_out = bool(op["op_type"] == OP_SIGMOID and (op["flags"] & FLAG_OUTPUT_FP32))

        if is_fp32_out:
            s_idx = len(slots)
            slots.append({"max_bytes": need_bytes, "max_c": op["c_out"], "flags": 2})
        else:
            # Pick best-fit free FP16 slot to avoid blowing up small slots into giant ones.
            candidates = []
            for s_idx in range(1, len(slots)):
                if slots[s_idx]["flags"] != 0:
                    continue
                if is_slot_free(s_idx, i):
                    waste = slots[s_idx]["max_bytes"] - need_bytes
                    # Prefer already-large-enough slot with smallest waste, else smallest growth
                    rank = (0, waste) if waste >= 0 else (1, -waste)
                    candidates.append((rank, s_idx))
            if candidates:
                candidates.sort()
                s_idx = candidates[0][1]
                slots[s_idx]["max_bytes"] = max(slots[s_idx]["max_bytes"], need_bytes)
                slots[s_idx]["max_c"] = max(slots[s_idx]["max_c"], op["c_out"])
            else:
                s_idx = len(slots)
                slots.append({"max_bytes": need_bytes, "max_c": op["c_out"], "flags": 0})

        op["out_slot"] = s_idx
        name_to_slot[op["out_name"]] = s_idx
        slot_owner[s_idx] = op["out_name"]

    # Round slot sizes up to 64 bytes
    for s in slots:
        s["max_bytes"] = align_up(s["max_bytes"], 64)
    return slots


def write_rmbg(out_path, ops, tensors, slots):
    num_slots = len(slots)
    tensor_count = len(tensors)
    op_count = len(ops)
    tables_end = 64 + num_slots * 16 + tensor_count * 96 + op_count * 64
    data_start = align_up(tables_end + 4, PAGE_SIZE)

    cur_off = data_start
    for t in tensors:
        cur_off = align_up(cur_off, TENSOR_ALIGN)
        t["offset"] = cur_off
        cur_off += len(t["bytes"])
    file_len = align_up(cur_off, PAGE_SIZE)

    buf = bytearray(file_len)
    header_wo_crc = struct.pack(
        "<8sIIII6fIII",
        MAGIC, VERSION, ARCH_ID, 1024, 1024,
        0.5, 0.5, 0.5, 1.0, 1.0, 1.0,
        tensor_count, op_count, num_slots,
    )
    assert len(header_wo_crc) == 60
    hdr_crc = crc32_u32(header_wo_crc)
    buf[0:60] = header_wo_crc
    struct.pack_into("<I", buf, 60, hdr_crc)

    pos = 64
    for s in slots:
        struct.pack_into("<QII", buf, pos, s["max_bytes"], s["max_c"], s["flags"])
        pos += 16
    for t in tensors:
        name_b = t["name"].encode("utf-8")[:55]
        name_pad = name_b + b"\x00" * (56 - len(name_b))
        struct.pack_into(
            "<56sHHI4IQQ", buf, pos,
            name_pad, t["dtype"], t["ndims"], t["crc32"],
            t["dims"][0], t["dims"][1], t["dims"][2], t["dims"][3],
            t["offset"], len(t["bytes"]),
        )
        pos += 96
    for op in ops:
        struct.pack_into(
            "<HHhhhhii18H8s", buf, pos,
            op["op_type"], op["flags"],
            op["in0_slot"], op["in1_slot"], op["out_slot"], 0,
            op["w_tensor"], op["b_tensor"],
            op["kh"], op["kw"], op["sh"], op["sw"], op["ph"], op["pw"], op["dh"], op["dw"],
            op["h_in"], op["w_in"], op["c_in"], op["h_out"], op["w_out"], op["c_out"],
            op["in1_c"], op["pad_b"], op["pad_r"], op["groups"],
            b"\x00" * 8,
        )
        pos += 64
    assert pos == tables_end
    t_crc = crc32_u32(bytes(buf[64:tables_end]))
    struct.pack_into("<I", buf, tables_end, t_crc)

    for t in tensors:
        off = t["offset"]
        buf[off:off + len(t["bytes"])] = t["bytes"]

    out_path.write_bytes(buf)
    total_slot_mb = sum(s["max_bytes"] for s in slots) / (1024 * 1024)
    print(f"Wrote {out_path}: {file_len} bytes ({file_len / (1024*1024):.2f} MiB)")
    print(f"  ops={op_count}, tensors={tensor_count}, slots={num_slots} (activation arena={total_slot_mb:.2f} MiB), data_start={data_start}")
    return file_len


def verify_fp16_vs_ort(ops, tensors, slots):
    import onnxruntime as ort
    from PIL import Image

    print("Running exporter self-verification (FP16 folded graph vs ONNX Runtime FP32)...")
    # Resize to 256x256? No, ISNet has fixed shapes in ops; run exact 1024x1024 using numpy im2col!
    im = Image.open(PHOTO_PATH).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    px = np.asarray(im)
    max_px = max(float(px.max()), 1e-6)
    x_nchw = ((px.astype(np.float32) / max_px) - 0.5).transpose(2, 0, 1)[None, :, :, :]

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input_image": x_nchw})[0][0, 0]
    mi, ma = float(ort_out.min()), float(ort_out.max())
    ref_norm = (ort_out - mi) / (ma - mi) if ma > mi else np.clip(ort_out, 0, 1)

    # Interpret emitted op table in FP16 storage + FP32 accumulation
    slot_bufs = {}
    in_nhwc = np.zeros((1024, 1024, 4), dtype=np.float16)
    in_nhwc[:, :, :3] = ((px.astype(np.float32) / max_px) - 0.5).astype(np.float16)
    slot_bufs[0] = in_nhwc

    def get_w(idx):
        t = tensors[idx]
        arr = np.frombuffer(t["bytes"], dtype=np.float16 if t["dtype"] == DTYPE_FP16 else np.float32)
        return arr.reshape(tuple(d for d in t["dims"][:t["ndims"]]))

    def bilinear_half_pixel(src, h_out, w_out):
        h_in, w_in, c = src.shape
        if h_in == h_out and w_in == w_out:
            return src.copy()
        sy = (np.arange(h_out, dtype=np.float32) + 0.5) * (h_in / h_out) - 0.5
        sx = (np.arange(w_out, dtype=np.float32) + 0.5) * (w_in / w_out) - 0.5
        sy = np.clip(sy, 0.0, h_in - 1.0)
        sx = np.clip(sx, 0.0, w_in - 1.0)
        y0 = np.floor(sy).astype(np.int32)
        x0 = np.floor(sx).astype(np.int32)
        y1 = np.minimum(y0 + 1, h_in - 1)
        x1 = np.minimum(x0 + 1, w_in - 1)
        wy = (sy - y0).astype(np.float32)[:, None, None]
        wx = (sx - x0).astype(np.float32)[None, :, None]
        s = src.astype(np.float32)
        top = s[y0][:, x0] * (1.0 - wx) + s[y0][:, x1] * wx
        bot = s[y1][:, x0] * (1.0 - wx) + s[y1][:, x1] * wx
        out = top * (1.0 - wy) + bot * wy
        return out.astype(np.float16)

    for i, op in enumerate(ops):
        ot = op["op_type"]
        x = slot_bufs[op["in0_slot"]]
        h_in, w_in, c_in = op["h_in"], op["w_in"], op["c_in"]
        h_out, w_out, c_out = op["h_out"], op["w_out"], op["c_out"]
        if ot == OP_CONV2D:
            w = get_w(op["w_tensor"])
            b = get_w(op["b_tensor"])
            kh, kw, sh, sw, ph, pw, dh, dw = op["kh"], op["kw"], op["sh"], op["sw"], op["ph"], op["pw"], op["dh"], op["dw"]
            if op["flags"] & FLAG_CONV_IN_4CH:
                # w: [Cout, 3, 3, 4], x: [1024, 1024, 4]
                xp = np.pad(x, ((ph, ph), (pw, pw), (0, 0)), mode="constant").astype(np.float32)
                cols = np.empty((h_out, w_out, kh * kw * 4), dtype=np.float32)
                idx_c = 0
                for ky in range(kh):
                    for kx in range(kw):
                        cols[:, :, idx_c:idx_c + 4] = xp[ky*dh:ky*dh + h_out*sh:sh, kx*dw:kx*dw + w_out*sw:sw, :]
                        idx_c += 4
                wm = w.reshape(c_out, kh * kw * 4).astype(np.float32).T
                y = cols @ wm + b
            elif op["flags"] & FLAG_CONV_OUT_1CH:
                xp = np.pad(x, ((ph, ph), (pw, pw), (0, 0)), mode="constant").astype(np.float32)
                acc = np.zeros((h_out, w_out, c_out), dtype=np.float32)
                wf = w.astype(np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        patch = xp[ky*dh:ky*dh + h_out*sh:sh, kx*dw:kx*dw + w_out*sw:sw, :]
                        acc += np.tensordot(patch, wf[:, ky, kx, :], axes=([2], [1]))
                y = acc + b
            else:
                # w: [kh*kw*c_in, n_pad]
                xp = np.pad(x, ((ph, ph), (pw, pw), (0, 0)), mode="constant").astype(np.float32)
                wm = w[:, :c_out].astype(np.float32)
                acc = np.zeros((h_out, w_out, c_out), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        patch = xp[ky*dh:ky*dh + h_out*sh:sh, kx*dw:kx*dw + w_out*sw:sw, :]
                        k_off = (ky * kw + kx) * c_in
                        acc += patch @ wm[k_off:k_off + c_in, :]
                y = acc + b
            if op["flags"] & FLAG_FUSE_RELU:
                y = np.maximum(y, 0.0)
            slot_bufs[op["out_slot"]] = y.astype(np.float16)
        elif ot == OP_MAXPOOL2D:
            kh, kw, sh, sw = op["kh"], op["kw"], op["sh"], op["sw"]
            assert kh == 2 and kw == 2 and sh == 2 and sw == 2 and op["ph"] == 0 and op["pw"] == 0
            xh = x[:h_out*2, :w_out*2, :].reshape(h_out, 2, w_out, 2, c_in)
            slot_bufs[op["out_slot"]] = xh.max(axis=(1, 3)).astype(np.float16)
        elif ot == OP_UPSAMPLE_BILINEAR:
            slot_bufs[op["out_slot"]] = bilinear_half_pixel(x, h_out, w_out)
        elif ot == OP_CONCAT:
            x1 = slot_bufs[op["in1_slot"]]
            slot_bufs[op["out_slot"]] = np.concatenate([x, x1], axis=2).astype(np.float16)
        elif ot == OP_ADD:
            x1 = slot_bufs[op["in1_slot"]]
            slot_bufs[op["out_slot"]] = (x.astype(np.float32) + x1.astype(np.float32)).astype(np.float16)
        elif ot == OP_SIGMOID:
            y = 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32), -80.0, 80.0)))
            slot_bufs[op["out_slot"]] = y.astype(np.float32)
        if i % 40 == 0:
            print(f"  verified op {i}/{len(ops)}...")

    pred = slot_bufs[ops[-1]["out_slot"]][:, :, 0]
    pmi, pma = float(pred.min()), float(pred.max())
    pred_norm = (pred - pmi) / (pma - pmi) if pma > pmi else np.clip(pred, 0, 1)
    mae = float(np.mean(np.abs(pred_norm - ref_norm)))
    inter = float(np.logical_and(pred_norm >= 0.5, ref_norm >= 0.5).sum())
    union = float(np.logical_or(pred_norm >= 0.5, ref_norm >= 0.5).sum())
    iou = inter / union if union > 0 else 1.0
    print(f"Self-verify FP16 vs ORT FP32: MAE={mae:.6f} IoU={iou:.6f}")
    assert mae < 0.005 and iou > 0.99, f"Verification failed: MAE={mae}, IoU={iou}"


def main():
    model = onnx.load(str(ONNX_PATH))
    topo, shapes, inits, out_name = infer_shapes_and_prune(model)
    input_name = model.graph.input[0].name
    ops, tensors, final_name = build_ops(topo, shapes, inits, out_name)
    slots = allocate_slots(ops, input_name, final_name)
    write_rmbg(OUT_PATH, ops, tensors, slots)
    if "--no-verify" not in sys.argv:
        verify_fp16_vs_ort(ops, tensors, slots)


if __name__ == "__main__":
    main()
