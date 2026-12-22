#!/usr/bin/env python3
"""
Super-Block Scale Baking (SBSB) — Linux port covering all IQ2/IQ3/K-quant/Q4_0/Q8_0 matrices.

Modifies ONLY the existing FP16 super-block scales (`ggml_half d`, plus `dmin` where present)
directly inside frozen GGUF tensors (+0 extra bytes, stock llama.cpp compatible):
  - IQ2_XXS (66 B), IQ2_XS (74 B), IQ2_S (82 B): d @ offset 0 (256 elems)
  - IQ3_XXS (98 B), IQ3_S (110 B): d @ offset 0 (256 elems)
  - IQ4_XS (136 B): d @ offset 0 (256 elems); IQ4_NL (18 B): d @ offset 0 (32 elems)
  - Q2_K (84 B): d @ offset 80, dmin @ offset 82 (256 elems)
  - Q3_K (110 B): d @ offset 108 (256 elems)
  - Q4_K (144 B), Q5_K (176 B): d @ offset 0, dmin @ offset 2 (256 elems)
  - Q6_K (210 B): d @ offset 208 (256 elems)
  - Q4_0 (18 B), Q8_0 (34 B): d @ offset 0 (32 elems)
"""
import ctypes
import os
import shutil
import numpy as np
import gguf_surgeon as gs

# Exact ggml-common.h layouts: qtype_name -> (block_elems, block_bytes, tuple_of_fp16_byte_offsets)
SBSB_SPECS = {
    "IQ2_XXS": (256, 66,  (0,)),
    "IQ2_XS":  (256, 74,  (0,)),
    "IQ2_S":   (256, 82,  (0,)),
    "IQ3_XXS": (256, 98,  (0,)),
    "IQ3_S":   (256, 110, (0,)),
    "IQ4_XS":  (256, 136, (0,)),
    "IQ4_NL":  (32,  18,  (0,)),
    "Q2_K":    (256, 84,  (80, 82)),
    "Q3_K":    (256, 110, (108,)),
    "Q4_K":    (256, 144, (0, 2)),
    "Q5_K":    (256, 176, (0, 2)),
    "Q6_K":    (256, 210, (208,)),
    "Q4_0":    (32,  18,  (0,)),
    "Q8_0":    (32,  34,  (0,)),
}

DUAL_SCALE_QTYPES = {"Q2_K", "Q4_K", "Q5_K"}


def bake_sbsb_into_raw(raw_bytes: np.ndarray, qtype_name: str, rows: int, cols: int, alpha_rb: np.ndarray) -> np.ndarray:
    bs, bbytes, offsets = SBSB_SPECS[qtype_name]
    assert cols % bs == 0, f"cols={cols} not divisible by BS={bs} for {qtype_name}"
    nb = cols // bs
    expected_bytes = rows * nb * bbytes
    assert raw_bytes.size == expected_bytes, f"size mismatch: {raw_bytes.size} vs {expected_bytes}"
    assert alpha_rb.shape == (rows, nb), f"alpha shape {alpha_rb.shape} != {(rows, nb)}"

    out = np.array(raw_bytes, dtype=np.uint8, copy=True).reshape(rows, nb, bbytes)
    a = np.asarray(alpha_rb, dtype=np.float32)

    for off in offsets:
        d_u16 = out[:, :, off : off + 2].copy().view(np.float16).reshape(rows, nb)
        d_f32 = d_u16.astype(np.float32)
        d_new = np.clip(d_f32 * a, -65504.0, 65504.0).astype(np.float16)
        out[:, :, off : off + 2] = d_new.view(np.uint8).reshape(rows, nb, 2)

    return out.reshape(-1)


def export_baked_gguf(src_gguf: str, dst_gguf: str, trained_norms: dict, sbsb_alphas: dict):
    if os.path.abspath(src_gguf) != os.path.abspath(dst_gguf):
        shutil.copy2(src_gguf, dst_gguf)

    idx = gs.read_gguf_index(dst_gguf)
    n_norms = 0
    n_sbsb = 0
    with open(dst_gguf, "r+b") as f:
        for name, arr in trained_norms.items():
            t = idx["by_name"][name]
            assert t["qtype_name"] == "F32", f"{name} is {t['qtype_name']}, expected F32"
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            assert len(raw) == t["n_bytes"]
            f.seek(idx["data_start"] + t["offset"])
            f.write(raw)
            n_norms += 1

        for name, alpha_rb in sbsb_alphas.items():
            t = idx["by_name"][name]
            qt = t["qtype_name"]
            if qt not in SBSB_SPECS:
                raise ValueError(f"Tensor {name} has unsupported SBSB qtype {qt}")
            dims = gs.squeeze_dims(t["dims"])
            cols, rows = int(dims[0]), int(dims[1])
            f.seek(idx["data_start"] + t["offset"])
            raw = np.frombuffer(f.read(t["n_bytes"]), dtype=np.uint8)
            baked = bake_sbsb_into_raw(raw, qt, rows, cols, alpha_rb)
            f.seek(idx["data_start"] + t["offset"])
            f.write(baked.tobytes())
            n_sbsb += 1

    print(f"[SBSB EXPORT] Baked {n_norms} F32 norms + {n_sbsb} quantized scale tensors (+0 bytes) -> {dst_gguf}", flush=True)


def self_test(gguf_path: str, so_path: str = "./libggml_deq_omp.so", max_types: int = 16):
    """Verify FP16 linearity: dequant(bake(raw, alpha)) ~= alpha * dequant(raw) for every SBSB qtype in GGUF."""
    dll = ctypes.CDLL(so_path)
    dll.dequant_ggml_2d.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
    ]
    dll.dequant_ggml_2d.restype = ctypes.c_int

    idx = gs.read_gguf_index(gguf_path)
    tested_types = set()
    rng = np.random.default_rng(42)
    results = {}

    with open(gguf_path, "rb") as f:
        for t in idx["tensors"]:
            qt = t["qtype_name"]
            if qt not in SBSB_SPECS or qt in tested_types:
                continue
            dims = gs.squeeze_dims(t["dims"])
            if len(dims) != 2:
                continue
            cols, rows = int(dims[0]), int(dims[1])
            bs = SBSB_SPECS[qt][0]
            if cols % bs != 0:
                continue
            nb = cols // bs
            f.seek(idx["data_start"] + t["offset"])
            raw = np.frombuffer(f.read(t["n_bytes"]), dtype=np.uint8)

            sr = rng.uniform(0.85, 1.18, size=(rows, 1)).astype(np.float32)
            sc = rng.uniform(0.85, 1.18, size=(1, nb)).astype(np.float32)
            alpha = sr * sc
            baked = bake_sbsb_into_raw(raw, qt, rows, cols, alpha)

            w0 = np.empty(rows * cols, dtype=np.float32)
            w1 = np.empty(rows * cols, dtype=np.float32)
            rc0 = dll.dequant_ggml_2d(int(t["ttype"]), raw.ctypes.data, w0.ctypes.data, rows, cols, ctypes.c_float(1.0))
            rc1 = dll.dequant_ggml_2d(int(t["ttype"]), baked.ctypes.data, w1.ctypes.data, rows, cols, ctypes.c_float(1.0))
            assert rc0 == 0 and rc1 == 0, f"dequant rc={rc0},{rc1} on {qt}"

            w0_blk = w0.reshape(rows, nb, bs)
            w1_blk = w1.reshape(rows, nb, bs)
            w_exp = w0_blk * alpha[:, :, None]

            rel_l2 = float(np.linalg.norm(w1_blk - w_exp) / max(1e-12, np.linalg.norm(w_exp)))
            max_abs = float(np.max(np.abs(w1_blk - w_exp)))
            tol = 2.5e-3 if qt in DUAL_SCALE_QTYPES else 1.0e-3
            print(f"  [PASS] {qt:8s} ({t['name']}, {rows}x{cols}): rel_L2_err = {rel_l2:.6f} (tol {tol:.4f}) | max_abs = {max_abs:.6f}", flush=True)
            assert rel_l2 < tol, f"SBSB linearity FAILED for {qt}: rel_l2={rel_l2} >= {tol}"
            results[qt] = {"rel_l2": rel_l2, "max_abs": max_abs, "tensor": t["name"]}
            tested_types.add(qt)
            if len(tested_types) >= max_types:
                break

    print(f"[SBSB SELF-TEST] Verified {len(results)} quant types in {os.path.basename(gguf_path)}: {sorted(results.keys())}", flush=True)
    return results


if __name__ == "__main__":
    import sys
    self_test(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "./libggml_deq_omp.so")
