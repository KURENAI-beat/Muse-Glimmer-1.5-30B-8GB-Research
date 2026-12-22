#!/usr/bin/env python3
"""
Linux-ported Muse Glimmer 1.5 30B SBSB-v2 Forward-KL Distillation (Colab L4 24GB).

Key improvements over upstream noMasGPUs script:
  1. 65-bucket Tail-KL (adds residual probability mass 1 - sum(top64) without rebuilding cache).
  2. Q4_0 + Q4_K + Q3_K + IQ2_* support via updated sbsb_bake.py.
  3. Document-level stratified validation split (n_val=32 = 16,384 tok, 8 per JA/EN/Code/Tool category).
  4. Tighter regularization: sbsb_rank=2, log_a clamp [-0.40, 0.40], mid-epoch best checkpointing.
  5. 5-step wall-clock ETA extrapolation + ablation mode (both / norms_only / scales_only).
  6. 3-stage bake verification: (1) PyTorch virtual -> (2) Post-bake GGUF dequant -> JSON report.
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gguf_surgeon as gs
import sbsb_bake as sb

# Muse Glimmer 1.5 30B architecture constants (verified from src/models/muse-glimmer.cpp)
N_LAYER = 52
D_MODEL = 6656
N_HEAD = 32
N_HEAD_KV = 2
HEAD_DIM = 128
N_FF = 19968
ROPE_BASE = 500000.0
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
LOGIT_SCALE = 0.19611613513818404  # 1/sqrt(26)
SOFTCAP = 20.0
SBSB_MAT_KEYS = ("attn_q", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
NORM_KEYS = ("attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm", "ffn_norm", "post_ffw_norm")


def load_deq_so(so_path: str):
    dll = ctypes.CDLL(so_path)
    dll.dequant_ggml_2d.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
    ]
    dll.dequant_ggml_2d.restype = ctypes.c_int
    dll.dequant_ggml_2d_bf16.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
    ]
    dll.dequant_ggml_2d_bf16.restype = ctypes.c_int
    return dll


def rms_norm(x: torch.Tensor, weight: torch.Tensor = None, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def build_rope_cos_sin(seq_len: int, device="cuda"):
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope_norm(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    c, s = cos[None, None, :, :], sin[None, None, :, :]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)


def tail_aware_topk_kl(log_ps: torch.Tensor, tidx: torch.Tensor, tlogp: torch.Tensor) -> torch.Tensor:
    """
    65-bucket split Forward-KL: Top-64 teacher tokens + 1 explicit residual tail bucket.
    Prevents probability leakage outside top-64 without rebuilding the teacher cache.
    """
    tp = tlogp.exp()                                   # (B, T, K)
    mass_top = tp.sum(dim=-1, keepdim=True).clamp(max=1.0)
    p_tail = (1.0 - mass_top).clamp_min(0.0)           # (B, T, 1)

    log_ps_top = torch.gather(log_ps, -1, tidx)        # (B, T, K)
    ps_top_sum = log_ps_top.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    log_ps_tail = torch.log((1.0 - ps_top_sum).clamp_min(1e-7))

    kl_top = (tp * (tlogp - log_ps_top)).sum(dim=-1)
    kl_tail_raw = (p_tail * (torch.log(p_tail.clamp_min(1e-9)) - log_ps_tail)).squeeze(-1)
    kl_tail = torch.where(p_tail.squeeze(-1) > 1e-7, kl_tail_raw, torch.zeros_like(kl_tail_raw))
    return (kl_top + kl_tail).mean()


class FastRAMGGUF:
    def __init__(self, path: str, dll):
        self.path = path
        self.dll = dll
        self.idx = gs.read_gguf_index(path)
        t0 = time.perf_counter()
        raw_all = np.fromfile(path, dtype=np.uint8)
        self.data = raw_all[self.idx["data_start"]:]
        self.pin_bf16 = torch.empty(N_FF * D_MODEL, dtype=torch.bfloat16, pin_memory=True)
        print(f"[RAM GGUF] Loaded {Path(path).name} ({len(self.data)/1024**3:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)

    def load_tensor(self, name: str, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
        t = self.idx["by_name"][name]
        dims = gs.squeeze_dims(t["dims"])
        off = t["offset"]
        raw = self.data[off : off + t["n_bytes"]]
        if len(dims) == 1:
            rows, cols, shape = 1, int(dims[0]), (int(dims[0]),)
        else:
            cols, rows = int(dims[0]), int(dims[1])
            shape = (rows, cols)
        n = rows * cols
        if dtype == torch.bfloat16 and n <= self.pin_bf16.numel():
            rc = self.dll.dequant_ggml_2d_bf16(int(t["ttype"]), raw.ctypes.data, self.pin_bf16.data_ptr(), rows, cols, ctypes.c_float(1.0))
            if rc != 0:
                raise RuntimeError(f"dequant_ggml_2d_bf16 rc={rc} on {name} ({t['qtype_name']})")
            return self.pin_bf16[:n].view(shape).to(device, non_blocking=False) if device == "cuda" else self.pin_bf16[:n].view(shape).clone()
        buf = np.empty(n, dtype=np.float32)
        rc = self.dll.dequant_ggml_2d(int(t["ttype"]), raw.ctypes.data, buf.ctypes.data, rows, cols, ctypes.c_float(1.0))
        if rc != 0:
            raise RuntimeError(f"dequant_ggml_2d rc={rc} on {name} ({t['qtype_name']})")
        return torch.from_numpy(buf.reshape(shape)).to(device=device, dtype=dtype, non_blocking=False)

    def load_layer_weights(self, il: int, device="cuda"):
        p = f"blk.{il}."
        keys = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
        return {k: self.load_tensor(f"{p}{k}.weight", device, torch.bfloat16) for k in keys}


def tokenize_category_corpus(tokenize_bin: str, model_path: str, cat_files: list, seqs_per_cat: int, seq_len: int):
    """Tokenize 4 separate category files (JA, EN, Code, Tool) so train/val split never leaks adjacent chunks."""
    all_ids = []
    all_cats = []
    for ci, fpath in enumerate(cat_files):
        out = subprocess.check_output(
            [tokenize_bin, "-m", model_path, "-f", str(fpath), "--ids"],
            stderr=subprocess.DEVNULL, text=True,
        )
        s = out.strip()
        ids = [int(x.strip()) for x in s[s.find("[") + 1 : s.rfind("]")].split(",") if x.strip()]
        need = seqs_per_cat * seq_len
        if len(ids) < need:
            reps = (need // len(ids)) + 1
            ids = (ids * reps)[:need]
        else:
            ids = ids[:need]
        all_ids.append(torch.tensor(ids, dtype=torch.long).view(seqs_per_cat, seq_len))
        all_cats.extend([ci] * seqs_per_cat)
    return torch.cat(all_ids, dim=0), torch.tensor(all_cats, dtype=torch.long)


def build_or_load_teacher_cache(
    teacher_path: str,
    cat_files: list,
    cache_path: str,
    so_path: str,
    tokenize_bin: str,
    seqs_per_cat: int = 64,
    seq_len: int = 512,
    topk: int = 64,
):
    cp = Path(cache_path)
    n_seqs = len(cat_files) * seqs_per_cat
    if cp.is_file():
        d = torch.load(cp, map_location="cpu", weights_only=False)
        if d["input_ids"].shape == (n_seqs, seq_len) and d["topk_idx"].shape[-1] == topk:
            print(f"[TEACHER CACHE] Loaded {cp} ({tuple(d['input_ids'].shape)})", flush=True)
            return d

    t0 = time.perf_counter()
    dll = load_deq_so(so_path)
    teacher = FastRAMGGUF(teacher_path, dll)
    input_ids, cat_ids = tokenize_category_corpus(tokenize_bin, teacher_path, cat_files, seqs_per_cat, seq_len)
    print(f"[TEACHER CACHE] Running 52-layer Q8_0 pass on {tuple(input_ids.shape)} ({input_ids.numel():,} tokens)...", flush=True)

    cos, sin = build_rope_cos_sin(seq_len, "cuda")
    tok = teacher.load_tensor("token_embd.weight", "cpu", torch.bfloat16)
    with torch.no_grad():
        X = rms_norm(tok[input_ids], None, RMS_EPS).to("cuda")
    del tok
    torch.cuda.empty_cache()

    mb = 8
    with torch.no_grad():
        for il in range(N_LAYER):
            w = teacher.load_layer_weights(il, "cuda")
            nm = {k: teacher.load_tensor(f"blk.{il}.{k}.weight", "cuda", torch.float32) for k in NORM_KEYS}
            for s0 in range(0, n_seqs, mb):
                s1 = min(n_seqs, s0 + mb)
                X[s0:s1] = forward_layer_rk(X[s0:s1], w, il, cos, sin, nm, None, 0.40)
            del w, nm
            if (il + 1) % 13 == 0:
                print(f"  [TEACHER] Layer {il+1:2d}/52 done ({time.perf_counter()-t0:.1f}s)", flush=True)

        onorm = teacher.load_tensor("output_norm.weight", "cuda", torch.float32)
        ow = teacher.load_tensor("output.weight", "cuda", torch.bfloat16)
        topk_idx = torch.empty((n_seqs, seq_len, topk), dtype=torch.int32)
        topk_logp = torch.empty((n_seqs, seq_len, topk), dtype=torch.float16)
        for s0 in range(0, n_seqs, 2):
            s1 = min(n_seqs, s0 + 2)
            xn = rms_norm(X[s0:s1], onorm, RMS_EPS)
            logits = F.linear(xn, ow).float() * LOGIT_SCALE
            logits = SOFTCAP * torch.tanh(logits / SOFTCAP)
            log_p = F.log_softmax(logits, dim=-1)
            vals, idxs = torch.topk(log_p, topk, dim=-1)
            topk_idx[s0:s1] = idxs.to(torch.int32).cpu()
            topk_logp[s0:s1] = vals.to(torch.float16).cpu()
        del X, onorm, ow, teacher
        torch.cuda.empty_cache()

    mass = float(topk_logp.float().exp().sum(dim=-1).mean().item())
    print(f"[TEACHER CACHE] Built in {time.perf_counter()-t0:.1f}s | Top-{topk} mean prob mass = {mass*100:.2f}% (tail={(1-mass)*100:.2f}%)", flush=True)
    cache = {
        "input_ids": input_ids,
        "cat_ids": cat_ids,
        "topk_idx": topk_idx,
        "topk_logp": topk_logp,
        "top64_mean_mass": mass,
    }
    torch.save(cache, cp)
    return cache


def sbsb_rk_linear(h: torch.Tensor, W: torch.Tensor, key: str, sbsb_layer: dict, log_a_clamp: float) -> torch.Tensor:
    if not sbsb_layer or key not in sbsb_layer:
        return F.linear(h, W)
    log_r, log_c, U, V, bs = sbsb_layer[key]
    R, C = W.shape
    nb = C // bs
    log_a = log_r[:, None] + log_c[None, :]
    if U is not None:
        log_a = log_a + (U @ V)
    alpha = torch.exp(log_a.clamp(-log_a_clamp, log_a_clamp)).to(W.dtype)
    W_eff = (W.view(R, nb, bs) * alpha[:, :, None]).view(R, C)
    return F.linear(h, W_eff)


def forward_layer_rk(x, w, il, cos, sin, nm, sbsb_layer, log_a_clamp: float):
    B, T, _ = x.shape
    inpSA = x
    h = rms_norm(x, nm["attn_norm"], RMS_EPS)

    q = sbsb_rk_linear(h, w["attn_q"], "attn_q", sbsb_layer, log_a_clamp).view(B, T, N_HEAD, HEAD_DIM)
    k = F.linear(h, w["attn_k"]).view(B, T, N_HEAD_KV, HEAD_DIM)
    v = F.linear(h, w["attn_v"]).view(B, T, N_HEAD_KV, HEAD_DIM)

    q = rms_norm(q, nm["attn_q_norm"], RMS_EPS).transpose(1, 2)
    k = rms_norm(k, nm["attn_k_norm"], RMS_EPS).transpose(1, 2)
    v = v.transpose(1, 2)

    if (il % 4) != 3:
        q = apply_rope_norm(q, cos, sin)
        k = apply_rope_norm(k, cos, sin)

    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, N_HEAD * HEAD_DIM)

    gate_pre = sbsb_rk_linear(h, w["attn_gate"], "attn_gate", sbsb_layer, log_a_clamp)
    attn_gated = attn_out * torch.sigmoid(gate_pre)

    o = sbsb_rk_linear(attn_gated, w["attn_output"], "attn_output", sbsb_layer, log_a_clamp)
    o = rms_norm(o, nm["post_attention_norm"], POST_NORM_EPS)
    ffn_inp = inpSA + o

    fh = rms_norm(ffn_inp, nm["ffn_norm"], RMS_EPS)
    fg = sbsb_rk_linear(fh, w["ffn_gate"], "ffn_gate", sbsb_layer, log_a_clamp)
    fu = sbsb_rk_linear(fh, w["ffn_up"], "ffn_up", sbsb_layer, log_a_clamp)
    fmid = F.silu(fg) * fu
    fd = sbsb_rk_linear(fmid, w["ffn_down"], "ffn_down", sbsb_layer, log_a_clamp)
    fd = rms_norm(fd, nm["post_ffw_norm"], POST_NORM_EPS)
    return ffn_inp + fd


def eval_student_metrics(sgguf, input_ids, topk_idx_all, topk_logp_all, idx_tensor, cos, sin, norms_list, onorm, sbsb_list, log_a_clamp: float):
    """Returns (tail_aware_kl, nll_ppl, top1_agree)."""
    tok_s = sgguf.load_tensor("token_embd.weight", "cpu", torch.bfloat16)
    ow_s = sgguf.load_tensor("output.weight", "cuda", torch.bfloat16)
    kls, nlls, hits, total_toks = [], [], 0, 0
    with torch.no_grad():
        x = rms_norm(tok_s[input_ids[idx_tensor]], None, RMS_EPS).to("cuda")
        for il in range(N_LAYER):
            w = sgguf.load_layer_weights(il, "cuda")
            nm = norms_list[il] if norms_list is not None else {k: sgguf.load_tensor(f"blk.{il}.{k}.weight", "cuda", torch.float32) for k in NORM_KEYS}
            sl = sbsb_list[il] if sbsb_list is not None else None
            for m0 in range(0, len(idx_tensor), 8):
                m1 = min(len(idx_tensor), m0 + 8)
                x[m0:m1] = forward_layer_rk(x[m0:m1], w, il, cos, sin, nm, sl, log_a_clamp)
            del w
        on = onorm if onorm is not None else sgguf.load_tensor("output_norm.weight", "cuda", torch.float32)
        xn = rms_norm(x, on, RMS_EPS)
        for c0 in range(0, len(idx_tensor), 2):
            c1 = min(len(idx_tensor), c0 + 2)
            ls = F.linear(xn[c0:c1], ow_s).float() * LOGIT_SCALE
            ls = SOFTCAP * torch.tanh(ls / SOFTCAP)
            log_ps = F.log_softmax(ls, dim=-1)
            tidx = topk_idx_all[idx_tensor[c0:c1]].to("cuda", dtype=torch.long)
            tlogp = topk_logp_all[idx_tensor[c0:c1]].to("cuda", dtype=torch.float32)
            kls.append(float(tail_aware_topk_kl(log_ps, tidx, tlogp).item()))
            # NLL on next tokens
            tgt = input_ids[idx_tensor[c0:c1], 1:].to("cuda")
            nll = F.cross_entropy(ls[:, :-1, :].reshape(-1, ls.size(-1)), tgt.reshape(-1))
            nlls.append(float(nll.item()))
            # Top-1 agreement with teacher argmax (index 0 of topk_idx)
            s_top1 = ls.argmax(dim=-1)
            t_top1 = tidx[..., 0]
            hits += int((s_top1 == t_top1).sum().item())
            total_toks += int(t_top1.numel())
    del tok_s, ow_s
    torch.cuda.empty_cache()
    mean_kl = sum(kls) / len(kls)
    mean_ppl = math.exp(sum(nlls) / len(nlls))
    top1 = hits / max(1, total_toks)
    return {"tail_kl": mean_kl, "ppl": mean_ppl, "top1_agree": top1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--so-path", default="./libggml_deq_omp.so")
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--report-json", default="sbsb_verify_report.json")
    ap.add_argument("--ablation", choices=["both", "norms_only", "scales_only"], default="both")
    ap.add_argument("--sbsb-rank", type=int, default=2)
    ap.add_argument("--log-a-clamp", type=float, default=0.40)
    ap.add_argument("--val-per-cat", type=int, default=8)  # 8 * 4 categories = 32 seqs (16,384 tok)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--lr-norm", type=float, default=1.2e-3)
    ap.add_argument("--lr-r1", type=float, default=1.5e-3)
    ap.add_argument("--lr-rk", type=float, default=2.0e-3)
    ap.add_argument("--wd-r1", type=float, default=3e-2)
    ap.add_argument("--wd-rk", type=float, default=8e-2)
    ap.add_argument("--anchor-wd", type=float, default=2e-4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
    input_ids = cache["input_ids"]
    cat_ids = cache["cat_ids"]
    topk_idx_all = cache["topk_idx"]
    topk_logp_all = cache["topk_logp"]
    n_seqs, seq_len = input_ids.shape

    # Document-level stratified split: hold out the LAST `val_per_cat` contiguous sequences of each category
    val_indices, train_indices = [], []
    for c in sorted(cat_ids.unique().tolist()):
        c_idx = (cat_ids == c).nonzero(as_tuple=True)[0].tolist()
        val_indices.extend(c_idx[-args.val_per_cat:])
        train_indices.extend(c_idx[:-args.val_per_cat])
    val_idx = torch.tensor(val_indices, dtype=torch.long)
    train_idx = torch.tensor(train_indices, dtype=torch.long)
    n_train = len(train_idx)
    print(f"[SPLIT] Stratified doc-end holdout: train={n_train} seqs | val={len(val_idx)} seqs ({len(val_idx)*seq_len:,} tok)", flush=True)

    dll = load_deq_so(args.so_path)
    sgguf = FastRAMGGUF(args.student, dll)
    cos, sin = build_rope_cos_sin(seq_len, "cuda")

    tok_s = sgguf.load_tensor("token_embd.weight", "cpu", torch.bfloat16)
    ow_s = sgguf.load_tensor("output.weight", "cuda", torch.bfloat16)

    train_norms = args.ablation in ("both", "norms_only")
    train_scales = args.ablation in ("both", "scales_only")

    norms, norms_init = [], []
    for il in range(N_LAYER):
        d, d0 = {}, {}
        for k in NORM_KEYS:
            t = sgguf.load_tensor(f"blk.{il}.{k}.weight", "cuda", torch.float32)
            d0[k] = t.detach().clone()
            d[k] = t.detach().clone().requires_grad_(train_norms)
        norms.append(d)
        norms_init.append(d0)
    onorm_init = sgguf.load_tensor("output_norm.weight", "cuda", torch.float32).detach().clone()
    onorm = onorm_init.clone().requires_grad_(train_norms)

    sbsb = [{} for _ in range(N_LAYER)]
    r1_params, rk_params = [], []
    n_tens = 0
    if train_scales:
        for il in range(N_LAYER):
            for key in SBSB_MAT_KEYS:
                tname = f"blk.{il}.{key}.weight"
                tmeta = sgguf.idx["by_name"][tname]
                qt = tmeta["qtype_name"]
                if qt not in sb.SBSB_SPECS:
                    continue
                bs = sb.SBSB_SPECS[qt][0]
                dims = gs.squeeze_dims(tmeta["dims"])
                cols, rows = int(dims[0]), int(dims[1])
                nb = cols // bs
                log_r = torch.zeros(rows, device="cuda", dtype=torch.float32, requires_grad=True)
                log_c = torch.zeros(nb, device="cuda", dtype=torch.float32, requires_grad=True)
                r1_params.extend([log_r, log_c])
                if args.sbsb_rank > 0:
                    U = (torch.randn(rows, args.sbsb_rank, device="cuda", dtype=torch.float32) * (0.02 / math.sqrt(args.sbsb_rank))).requires_grad_(True)
                    V = torch.zeros(args.sbsb_rank, nb, device="cuda", dtype=torch.float32, requires_grad=True)
                    rk_params.extend([U, V])
                else:
                    U, V = None, None
                sbsb[il][key] = (log_r, log_c, U, V, bs)
                n_tens += 1

    norm_params = [p for d in norms for p in d.values()] + [onorm] if train_norms else []
    n_r1 = sum(p.numel() for p in r1_params)
    n_rk = sum(p.numel() for p in rk_params)
    print(f"[SBSB-v2] ablation={args.ablation} | tensors={n_tens} | R1={n_r1/1e6:.2f}M + Rank-{args.sbsb_rank}={n_rk/1e6:.2f}M | clamp=[-{args.log_a_clamp},{args.log_a_clamp}]", flush=True)

    param_groups = []
    if norm_params:
        param_groups.append({"params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0})
    if r1_params:
        param_groups.append({"params": r1_params, "lr": args.lr_r1, "weight_decay": args.wd_r1})
    if rk_params:
        param_groups.append({"params": rk_params, "lr": args.lr_rk, "weight_decay": args.wd_rk})

    steps_per_epoch = n_train // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    opt = torch.optim.AdamW(param_groups)
    warmup = min(3, max(1, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda step: float(step + 1) / float(warmup)
        if step < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(step - warmup) / float(max(1, total_steps - warmup)))),
    )

    def snapshot_sbsb():
        return [
            {k: (lr.detach().cpu().clone(), lc.detach().cpu().clone(),
                 U.detach().cpu().clone() if U is not None else None,
                 V.detach().cpu().clone() if V is not None else None)
             for k, (lr, lc, U, V, _bs) in d.items()}
            for d in sbsb
        ]

    # Stage 0 baseline on held-out val set
    base_metrics = eval_student_metrics(sgguf, input_ids, topk_idx_all, topk_logp_all, val_idx, cos, sin, norms, onorm, sbsb, args.log_a_clamp)
    print(f"[BASELINE VAL] tail_KL={base_metrics['tail_kl']:.4f} | PPL={base_metrics['ppl']:.4f} | top1={base_metrics['top1_agree']*100:.2f}%", flush=True)

    best_val = base_metrics["tail_kl"]
    best_metrics = dict(base_metrics)
    best_norms = [{k: v.detach().cpu().clone() for k, v in d.items()} for d in norms]
    best_onorm = onorm.detach().cpu().clone()
    best_sbsb = snapshot_sbsb()

    gstep = 0
    step_times = []
    stop_early = False
    for ep in range(args.epochs):
        if stop_early:
            break
        perm = train_idx[torch.randperm(n_train)]
        for bi in range(steps_per_epoch):
            ts0 = time.perf_counter()
            b_idx = perm[bi * args.batch_size : (bi + 1) * args.batch_size]
            opt.zero_grad(set_to_none=True)

            saved_x = []
            with torch.no_grad():
                x = rms_norm(tok_s[input_ids[b_idx]], None, RMS_EPS).to("cuda")
                for il in range(N_LAYER):
                    saved_x.append(x)
                    w = sgguf.load_layer_weights(il, "cuda")
                    x_next = torch.empty_like(x)
                    for m0 in range(0, len(b_idx), 8):
                        m1 = min(len(b_idx), m0 + 8)
                        x_next[m0:m1] = forward_layer_rk(x[m0:m1], w, il, cos, sin, norms[il], sbsb[il], args.log_a_clamp)
                    x = x_next
                    del w
            x_final = x.detach().requires_grad_(True)

            total_kl = 0.0
            for c0 in range(0, len(b_idx), 2):
                c1 = min(len(b_idx), c0 + 2)
                w_chunk = float(c1 - c0) / float(len(b_idx))
                xc = x_final[c0:c1]
                xn = rms_norm(xc, onorm, RMS_EPS)
                ls = F.linear(xn, ow_s).float() * LOGIT_SCALE
                ls = SOFTCAP * torch.tanh(ls / SOFTCAP)
                log_ps = F.log_softmax(ls, dim=-1)
                tidx = topk_idx_all[b_idx[c0:c1]].to("cuda", dtype=torch.long)
                tlogp = topk_logp_all[b_idx[c0:c1]].to("cuda", dtype=torch.float32)
                kl = tail_aware_topk_kl(log_ps, tidx, tlogp) * w_chunk
                kl.backward()
                total_kl += float(kl.item())

            grad_y = x_final.grad.detach()
            del x_final

            for il in range(N_LAYER - 1, -1, -1):
                x_saved = saved_x[il]
                saved_x[il] = None
                w = sgguf.load_layer_weights(il, "cuda")
                grad_prev = torch.empty_like(grad_y)
                for m0 in range(0, len(b_idx), 8):
                    m1 = min(len(b_idx), m0 + 8)
                    x_in = x_saved[m0:m1].detach().requires_grad_(True)
                    y_out = forward_layer_rk(x_in, w, il, cos, sin, norms[il], sbsb[il], args.log_a_clamp)
                    if m0 == 0 and train_norms:
                        anchor = sum(((norms[il][k] - norms_init[il][k]) ** 2).mean() for k in NORM_KEYS) * args.anchor_wd
                        torch.autograd.backward([y_out, anchor], [grad_y[m0:m1], torch.ones_like(anchor)])
                        del anchor
                    else:
                        y_out.backward(grad_y[m0:m1])
                    grad_prev[m0:m1] = x_in.grad.detach()
                    del x_in, y_out
                grad_y = grad_prev
                del x_saved, w

            del grad_y, saved_x
            torch.nn.utils.clip_grad_norm_(norm_params + r1_params + rk_params, 1.0)
            opt.step()
            sched.step()
            gstep += 1
            dt = time.perf_counter() - ts0
            step_times.append(dt)

            if gstep == 5:
                avg_s = sum(step_times) / len(step_times)
                eta_min = (total_steps - gstep) * avg_s / 60.0
                print(f"[ETA CHECK] {avg_s:.1f}s/step -> estimated remaining: {eta_min:.1f} min (budget={args.max_minutes:.0f} min)", flush=True)

            elapsed_min = (time.perf_counter() - t0) / 60.0
            if gstep % args.eval_every == 0 or gstep == total_steps or elapsed_min >= args.max_minutes:
                vm = eval_student_metrics(sgguf, input_ids, topk_idx_all, topk_logp_all, val_idx, cos, sin, norms, onorm, sbsb, args.log_a_clamp)
                improved = ""
                if vm["tail_kl"] < best_val:
                    best_val = vm["tail_kl"]
                    best_metrics = dict(vm)
                    best_norms = [{k: v.detach().cpu().clone() for k, v in d.items()} for d in norms]
                    best_onorm = onorm.detach().cpu().clone()
                    best_sbsb = snapshot_sbsb()
                    torch.save({"norms": best_norms, "onorm": best_onorm, "sbsb": best_sbsb, "val": best_metrics, "step": gstep}, "best_sbsb_ckpt.pt")
                    improved = " *BEST*"
                print(
                    f"  [Step {gstep:2d}/{total_steps} | ep{ep+1}] ({dt:.1f}s, {elapsed_min:.1f}m) | "
                    f"train_KL={total_kl:.4f} | val_KL={vm['tail_kl']:.4f} | PPL={vm['ppl']:.4f} | top1={vm['top1_agree']*100:.2f}%{improved}",
                    flush=True,
                )
                if elapsed_min >= args.max_minutes:
                    print(f"[TIME BUDGET] Reached {args.max_minutes:.0f} min cap; exporting best checkpoint.", flush=True)
                    stop_early = True
                    break

    del tok_s, ow_s, sgguf
    torch.cuda.empty_cache()

    # Export baked GGUF (+0 bytes!)
    trained_norms = {"output_norm.weight": best_onorm.numpy()}
    for il in range(N_LAYER):
        for k in NORM_KEYS:
            trained_norms[f"blk.{il}.{k}.weight"] = best_norms[il][k].numpy()

    sbsb_alphas = {}
    if train_scales:
        for il in range(N_LAYER):
            for key, (lr, lc, U, V) in best_sbsb[il].items():
                log_a = lr[:, None] + lc[None, :]
                if U is not None:
                    log_a = log_a + (U @ V)
                sbsb_alphas[f"blk.{il}.{key}.weight"] = torch.exp(log_a.clamp(-args.log_a_clamp, args.log_a_clamp)).numpy().astype(np.float32)

    sb.export_baked_gguf(args.student, args.out_gguf, trained_norms if train_norms else {}, sbsb_alphas)

    # ── Stage 2 Verification: Reload newly baked GGUF via libggml_deq_omp.so (ZERO runtime multipliers) ──
    print("\n=== [STAGE 2 VERIFY] Reloading baked GGUF with ZERO runtime scaling ===", flush=True)
    baked_gguf = FastRAMGGUF(args.out_gguf, dll)
    baked_metrics = eval_student_metrics(baked_gguf, input_ids, topk_idx_all, topk_logp_all, val_idx, cos, sin, None, None, None, args.log_a_clamp)
    del baked_gguf
    torch.cuda.empty_cache()

    kl_drift = baked_metrics["tail_kl"] - best_metrics["tail_kl"]
    print(f"[STAGE 1 Virtual] tail_KL={best_metrics['tail_kl']:.4f} | PPL={best_metrics['ppl']:.4f} | top1={best_metrics['top1_agree']*100:.2f}%", flush=True)
    print(f"[STAGE 2 Baked  ] tail_KL={baked_metrics['tail_kl']:.4f} | PPL={baked_metrics['ppl']:.4f} | top1={baked_metrics['top1_agree']*100:.2f}% (drift={kl_drift:+.5f})", flush=True)

    report = {
        "student_in": args.student,
        "gguf_out": args.out_gguf,
        "ablation": args.ablation,
        "sbsb_rank": args.sbsb_rank,
        "log_a_clamp": args.log_a_clamp,
        "n_val_seqs": int(len(val_idx)),
        "stage0_baseline": base_metrics,
        "stage1_pytorch_virtual": best_metrics,
        "stage2_gguf_baked": baked_metrics,
        "stage1_to_2_kl_drift": kl_drift,
        "elapsed_sec": time.perf_counter() - t0,
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[REPORT] Saved -> {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
