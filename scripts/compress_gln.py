"""
Unified GLN Whisper-tiny compressor & `.glnc` flat-binary exporter (pure NumPy, zero PyTorch).

Supported compression modes:
  - universal-hq    (22.14 MB, ZERO calibration data — 3-iter alternating HN steep-head + bubble-64 lattice)
  - calibrated-13mb (15.95 MB, activation-weighted HN + Cholesky GPTQ + WSP drift compensation)
  - calibrated-11mb (14.28 MB, tighter calibrated HN + Cholesky GPTQ + WSP drift compensation)
  - q4-baseline     (20.73 MB, uncalibrated bubble-64 4-bit quantization baseline)
  - fp16            (76.12 MB, lossless FP16 reference in `.glnc` container for fair C-vs-C benchmarks)

Output `.glnc` files are self-contained, 64-byte-aligned binaries embedding the mel filterbank
and 51,865-token multilingual BPE vocabulary for direct zero-decompression execution in `gln_whisper.c`.
"""
import argparse
import base64
import json
import math
import struct
import time
from pathlib import Path
import numpy as np

from whisper_numpy import (
    DEFAULT_ASSETS_DIR,
    EOT,
    LANG_EN,
    LANG_RU,
    LANG_TOKENS,
    NO_TIMESTAMPS,
    SOT,
    TRANSCRIBE,
    conv1d_k3,
    gelu,
    greedy_transcribe,
    layer_norm,
    load_state_dict,
    load_vocab,
    load_wav_16k,
    log_mel_spectrogram,
    multihead_attn_cached,
    residual_block,
    softmax,
)

# .glnc tensor kinds
KIND_FP16_RAW = 0
KIND_SINUSOID = 1
KIND_HN_HEAD_ONLY = 2
KIND_PACKED_BLAT = 3
KIND_PACKED_HN_SPLIT = 4

# Per-64-element-bubble byte-aligned packing schemes
SCH_TRIT5 = 0   # qmax <= 1  -> 13 bytes / 64 elems (1.625 bpp)
SCH_QUINT3 = 1  # qmax <= 2  -> 22 bytes / 64 elems (2.750 bpp)
SCH_BIT3 = 2    # qmax <= 3  -> 24 bytes / 64 elems (3.000 bpp)
SCH_BIT4 = 3    # qmax <= 7  -> 32 bytes / 64 elems (4.000 bpp)
SCH_BIT5 = 4    # qmax <= 15 -> 40 bytes / 64 elems (5.000 bpp)


# ---------------------------------------------------------------------------
# Linear Algebra & Quantization Primitives
# ---------------------------------------------------------------------------
def fast_svd(M: np.ndarray):
    rows, cols = M.shape
    if rows > cols * 3 and cols <= 512:
        gram = (M.T @ M).astype(np.float64)
        ev, V = np.linalg.eigh(gram)
        idx = np.argsort(ev)[::-1]
        s = np.sqrt(np.maximum(ev[idx], 0.0)).astype(np.float32)
        Vt = V[:, idx].T.astype(np.float32)
        U = (M @ Vt.T) / np.maximum(s[None, :], 1e-12)
        return U, s, Vt
    if cols > rows * 3 and rows <= 512:
        gram = (M @ M.T).astype(np.float64)
        ev, U = np.linalg.eigh(gram)
        idx = np.argsort(ev)[::-1]
        s = np.sqrt(np.maximum(ev[idx], 0.0)).astype(np.float32)
        U = U[:, idx].astype(np.float32)
        Vt = (U.T @ M) / np.maximum(s[:, None], 1e-12)
        return U, s, Vt
    return np.linalg.svd(M, full_matrices=False)


def synth_sinusoid_flow(L: int, D: int, base: float = 10000.0) -> np.ndarray:
    half = D // 2
    log_timescale = math.log(base) / (half - 1)
    inv_timescales = np.exp(-log_timescale * np.arange(half, dtype=np.float64))
    scaled_time = np.arange(L, dtype=np.float64)[:, None] * inv_timescales[None, :]
    return np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1).astype(np.float32)


def quantize_int8_rows(A: np.ndarray) -> dict:
    orig_shape = A.shape
    M = A.reshape(A.shape[0], -1)
    scale = (np.max(np.abs(M), axis=1) / 127.0).astype(np.float16)
    scale_f32 = np.maximum(scale.astype(np.float32), 1e-12)[:, None]
    Q = np.clip(np.round(M / scale_f32), -127, 127).astype(np.int8)
    return {"shape": orig_shape, "scale": scale, "Q": Q}


def dequantize_int8_rows(obj: dict) -> np.ndarray:
    return (obj["Q"].astype(np.float32) * obj["scale"].astype(np.float32)[:, None]).reshape(obj["shape"])


def optimal_bubble_step_vectorized(B: np.ndarray, qmax: int) -> np.ndarray:
    """B: (M, bs). Returns per-bubble MSE-optimal lattice step (M,) in float16."""
    max_abs = np.max(np.abs(B), axis=1, keepdims=True)
    base_step = np.maximum(max_abs / float(qmax), 1e-12)
    if qmax == 1:
        alphas = np.array([0.35, 0.42, 0.50, 0.58, 0.66, 0.76, 0.88, 1.00], dtype=np.float32)
    elif qmax == 2:
        alphas = np.array([0.50, 0.60, 0.70, 0.80, 0.90, 1.00], dtype=np.float32)
    else:
        alphas = np.array([0.65, 0.75, 0.85, 0.93, 1.00], dtype=np.float32)

    M = B.shape[0]
    best_step = base_step[:, 0].astype(np.float32).copy()
    chunk = 65536
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        Bc = B[s:e]
        bsc = base_step[s:e]
        be = np.full(e - s, np.inf, dtype=np.float32)
        bs = bsc[:, 0].copy()
        for a in alphas:
            st = bsc * a
            q = np.clip(np.round(Bc / st), -qmax, qmax)
            err = np.mean((Bc - q * st) ** 2, axis=1)
            m = err < be
            be[m] = err[m]
            bs[m] = st[m, 0]
        best_step[s:e] = bs
    return best_step.astype(np.float16)


def quantize_bubble_lattice(W: np.ndarray, qmax: int, block_size: int = 64) -> dict:
    orig_shape = W.shape
    flat = W.reshape(-1)
    pad = (-flat.size) % block_size
    if pad:
        flat = np.pad(flat, (0, pad))
    B = flat.reshape(-1, block_size)
    step_fp16 = optimal_bubble_step_vectorized(B, qmax)
    step_f32 = np.maximum(step_fp16.astype(np.float32), 1e-12)[:, None]
    Q = np.clip(np.round(B / step_f32), -qmax, qmax).astype(np.int8)
    return {"kind": "blat", "shape": orig_shape, "pad": pad, "bs": block_size, "step": step_fp16, "Q": Q}


def dequantize_bubble_lattice(obj: dict) -> np.ndarray:
    step = obj["step"].astype(np.float32)[:, None]
    rec = (obj["Q"].astype(np.float32) * step).reshape(-1)
    if obj["pad"]:
        rec = rec[: -obj["pad"]]
    return rec.reshape(obj["shape"])


def encode_lowrank_int8(W: np.ndarray, rank: int) -> dict:
    U, s, Vt = fast_svd(W)
    r = min(rank, len(s))
    sq = np.sqrt(np.maximum(s[:r], 0.0)).astype(np.float32)
    A_q = quantize_int8_rows((U[:, :r] * sq[None, :]).T)
    B_q = quantize_int8_rows(sq[:, None] * Vt[:r, :])
    return {"kind": "hn_head_only", "orig_shape": W.shape, "r": r, "A_q": A_q, "B_q": B_q}


def decode_entry(entry: dict) -> np.ndarray:
    kind = entry["kind"]
    if kind == "fp16":
        return entry["data"].astype(np.float32)
    if kind == "sinusoid_flow":
        return synth_sinusoid_flow(entry["L"], entry["D"], entry["base"])
    if kind == "blat":
        return dequantize_bubble_lattice(entry)
    if kind == "hn_head_only":
        return (dequantize_int8_rows(entry["A_q"]).T @ dequantize_int8_rows(entry["B_q"])).astype(np.float32)
    if kind == "hn_split":
        steep = (dequantize_int8_rows(entry["A_q"]).T @ dequantize_int8_rows(entry["B_q"])).astype(np.float32)
        return steep + dequantize_bubble_lattice(entry["tail"])
    raise ValueError(f"Unknown entry kind: {kind}")


# ---------------------------------------------------------------------------
# Data-Free Alternating Harder-Narasimhan + Bubble-64 Solver (GLN_Universal_HQ)
# ---------------------------------------------------------------------------
def encode_datafree_alternating_hn(W: np.ndarray, rank: int, tail_qmax: int, n_iters: int = 3, block_size: int = 64):
    W_lat = np.zeros_like(W, dtype=np.float32)
    best_err = float("inf")
    best_entry = None
    best_rec = None

    for _ in range(n_iters):
        R = W - W_lat
        U, s, Vt = fast_svd(R)
        r_eff = min(rank, len(s))
        sq = np.sqrt(np.maximum(s[:r_eff], 0.0)).astype(np.float32)
        A = U[:, :r_eff] * sq[None, :]
        B = sq[:, None] * Vt[:r_eff, :]
        A_q = quantize_int8_rows(A.T)
        B_q = quantize_int8_rows(B)
        W_steep = (dequantize_int8_rows(A_q).T @ dequantize_int8_rows(B_q)).astype(np.float32)

        tail_obj = quantize_bubble_lattice(W - W_steep, qmax=tail_qmax, block_size=block_size)
        W_lat = dequantize_bubble_lattice(tail_obj)
        W_tot = W_steep + W_lat
        err = float(np.linalg.norm(W - W_tot))
        if err < best_err:
            best_err = err
            best_rec = W_tot
            best_entry = {
                "kind": "hn_split",
                "orig_shape": W.shape,
                "r": r_eff,
                "A_q": A_q,
                "B_q": B_q,
                "tail": tail_obj,
            }
    return best_entry, best_rec


def build_universal_hq(sd_ref: dict):
    payload, sd_rec = {}, {}
    for k, W in sd_ref.items():
        if W.ndim == 1:
            e = {"kind": "fp16", "data": W.astype(np.float16)}
            payload[k], sd_rec[k] = e, decode_entry(e)
        elif k == "encoder.positional_embedding":
            e = {"kind": "sinusoid_flow", "L": W.shape[0], "D": W.shape[1], "base": 10000.0}
            payload[k], sd_rec[k] = e, decode_entry(e)
        elif k == "decoder.positional_embedding":
            e = encode_lowrank_int8(W, rank=48)
            payload[k], sd_rec[k] = e, decode_entry(e)
        elif W.ndim == 3:
            e = quantize_bubble_lattice(W, qmax=15, block_size=64)
            payload[k], sd_rec[k] = e, decode_entry(e)
        elif k == "decoder.token_embedding.weight":
            payload[k], sd_rec[k] = encode_datafree_alternating_hn(W, rank=32, tail_qmax=3, n_iters=3, block_size=64)
        elif ".mlp." in k:
            payload[k], sd_rec[k] = encode_datafree_alternating_hn(W, rank=24, tail_qmax=7, n_iters=3, block_size=64)
        else:
            payload[k], sd_rec[k] = encode_datafree_alternating_hn(W, rank=24, tail_qmax=15, n_iters=3, block_size=64)
    return payload, sd_rec


# ---------------------------------------------------------------------------
# Calibrated Activation-Weighted HN + Cholesky GPTQ + Closed-Form WSP Drift
# ---------------------------------------------------------------------------
def build_h_factors(H_raw: np.ndarray, damp_frac: float):
    d = H_raw.shape[0]
    H = 0.5 * (H_raw + H_raw.T).astype(np.float64)
    mean_diag = float(np.mean(np.diag(H)))
    if mean_diag < 1e-12:
        mean_diag = 1.0
    H = H + (damp_frac * mean_diag) * np.eye(d, dtype=np.float64)
    L = np.linalg.cholesky(H)
    Linv = np.linalg.inv(L)
    # Upper-triangular R with R @ R.T = H => U = R^{-1} satisfies U.T @ U = H^{-1}
    R = np.linalg.cholesky(H[::-1, ::-1])[::-1, ::-1]
    U = np.linalg.inv(R)
    return H, L, Linv, U


def gptq_bubble_quantize(W: np.ndarray, U: np.ndarray, qmax: int, block_size: int = 64):
    M, N = W.shape
    assert N % block_size == 0
    n_blocks = N // block_size
    W_work = W.astype(np.float32).copy()
    U32 = U.astype(np.float32)
    Q_int = np.zeros((M, n_blocks, block_size), dtype=np.int8)
    steps_fp16 = np.zeros((M, n_blocks), dtype=np.float16)
    W_rec = np.zeros((M, N), dtype=np.float32)

    for b_idx in range(n_blocks):
        c0 = b_idx * block_size
        c1 = c0 + block_size
        W_blk = W_work[:, c0:c1].copy()
        U_blk = U32[c0:c1, c0:c1]

        st_fp16 = optimal_bubble_step_vectorized(W_blk, qmax)
        steps_fp16[:, b_idx] = st_fp16
        st = np.maximum(st_fp16.astype(np.float32), 1e-12)

        Err_blk = np.zeros_like(W_blk)
        for j in range(block_size):
            w_j = W_blk[:, j]
            q_int_j = np.clip(np.round(w_j / st), -qmax, qmax)
            q_val_j = q_int_j * st
            Q_int[:, b_idx, j] = q_int_j.astype(np.int8)
            W_rec[:, c0 + j] = q_val_j
            err_j = (w_j - q_val_j) / U_blk[j, j]
            Err_blk[:, j] = err_j
            if j + 1 < block_size:
                W_blk[:, j + 1 :] -= err_j[:, None] * U_blk[j, j + 1 :][None, :]

        if c1 < N:
            W_work[:, c1:] -= Err_blk @ U32[c0:c1, c1:]

    obj = {
        "kind": "blat",
        "shape": W.shape,
        "pad": 0,
        "bs": block_size,
        "step": steps_fp16.reshape(-1),
        "Q": Q_int.reshape(-1, block_size),
    }
    return obj, W_rec


def encode_calibrated_hn_gptq(W, L, Linv, U, rank: int, tail_qmax: int, n_iters: int = 3, block_size: int = 64):
    if rank <= 0:
        return gptq_bubble_quantize(W, U, tail_qmax, block_size=block_size)

    W_f64 = W.astype(np.float64)
    W_lat = np.zeros_like(W, dtype=np.float32)
    best_err = float("inf")
    best_pair = None

    for _ in range(n_iters):
        R = W_f64 - W_lat.astype(np.float64)
        R_white = (R @ L).astype(np.float32)
        U_s, s_s, Vt_s = fast_svd(R_white)
        r_eff = min(rank, len(s_s))
        sq = np.sqrt(np.maximum(s_s[:r_eff], 0.0)).astype(np.float64)
        A = (U_s[:, :r_eff].astype(np.float64) * sq[None, :]).astype(np.float32)
        B = ((sq[:, None] * Vt_s[:r_eff, :].astype(np.float64)) @ Linv).astype(np.float32)

        A_q = quantize_int8_rows(A.T)
        B_q = quantize_int8_rows(B)
        W_steep = (dequantize_int8_rows(A_q).T @ dequantize_int8_rows(B_q)).astype(np.float32)

        tail_obj, W_lat = gptq_bubble_quantize(W - W_steep, U, tail_qmax, block_size=block_size)
        W_tot = W_steep + W_lat
        h_err = float(np.linalg.norm((W_f64 - W_tot.astype(np.float64)) @ L))
        if h_err < best_err:
            best_err = h_err
            best_pair = (
                {
                    "kind": "hn_split",
                    "orig_shape": W.shape,
                    "r": r_eff,
                    "A_q": A_q,
                    "B_q": B_q,
                    "tail": tail_obj,
                },
                W_tot,
            )
    return best_pair


def wsp_drift_adjust(W: np.ndarray, X_cur: np.ndarray, Y_ref: np.ndarray, damp_frac: float, beta: float):
    if beta <= 0.0:
        return W
    N, d = X_cur.shape
    res = Y_ref.astype(np.float64) - (X_cur.astype(np.float64) @ W.astype(np.float64).T)
    err_before = float(np.mean(res * res))
    H_raw = (X_cur.astype(np.float64).T @ X_cur.astype(np.float64)) / float(N)
    mean_diag = float(np.mean(np.diag(H_raw))) + 1e-12
    H_reg = H_raw + (damp_frac * mean_diag) * np.eye(d, dtype=np.float64)
    rhs = (res.T @ X_cur.astype(np.float64)) / float(N)
    delta = np.linalg.solve(H_reg, rhs.T).T
    w_norm = float(np.linalg.norm(W)) + 1e-12
    d_norm = float(np.linalg.norm(delta))
    scale = beta * min(1.0, 0.25 * w_norm / (d_norm + 1e-12))
    W_new = (W.astype(np.float64) + scale * delta).astype(np.float32)
    res_after = Y_ref.astype(np.float64) - (X_cur.astype(np.float64) @ W_new.astype(np.float64).T)
    return W_new if float(np.mean(res_after * res_after)) < err_before else W


def compress_linear_with_cal(W, X_cur, X_ref, rank, qmax, damp_h, drift_beta, drift_damp, n_iters=3):
    Y_ref = X_ref @ W.T
    W_tgt = wsp_drift_adjust(W, X_cur, Y_ref, damp_frac=drift_damp, beta=drift_beta)
    H_raw = (X_cur.astype(np.float64).T @ X_cur.astype(np.float64)) / float(X_cur.shape[0])
    _, L, Linv, U = build_h_factors(H_raw, damp_frac=damp_h)
    return encode_calibrated_hn_gptq(W_tgt, L, Linv, U, rank=rank, tail_qmax=qmax, n_iters=n_iters, block_size=64)


def collect_calibration_data(sd_ref: dict, calib_dir: Path, assets_dir: Path, lang: str, max_clips: int = 16):
    manifest = calib_dir / "manifest.jsonl"
    clip_specs = []
    if manifest.exists():
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        cal_rows = [r for r in rows if r.get("split", "cal") == "cal"]
        for r in cal_rows[:max_clips]:
            lt = LANG_TOKENS.get(r.get("lang", lang), LANG_EN)
            clip_specs.append((calib_dir / r["wav"], lt))
    else:
        wavs = sorted(calib_dir.glob("*.wav"))[:max_clips]
        lt = LANG_TOKENS.get(lang, LANG_EN)
        clip_specs = [(p, lt) for p in wavs]

    if not clip_specs:
        raise ValueError(f"No calibration .wav files found in {calib_dir}")

    vocab = load_vocab(assets_dir)
    mels, dec_seqs, dec_ln_list = [], [], []
    print(f"Collecting calibration activations on {len(clip_specs)} WAV clips...", flush=True)
    for wav_path, lt in clip_specs:
        mel = log_mel_spectrogram(load_wav_16k(wav_path), assets_dir=assets_dir)
        mels.append(mel)
        _, gen, feat, _ = greedy_transcribe(wav_path, sd_ref, vocab, lang_token=lt, max_new=24, mel_override=mel, assets_dir=assets_dir)
        seq = [SOT, lt, TRANSCRIBE, NO_TIMESTAMPS] + gen + [EOT]
        dec_seqs.append(seq)
        x = sd_ref["decoder.token_embedding.weight"][seq] + sd_ref["decoder.positional_embedding"][: len(seq)]
        for i in range(4):
            x = residual_block(x, feat, sd_ref, f"decoder.blocks.{i}", causal=True, has_cross=True)
        dec_ln_list.append(layer_norm(x, sd_ref["decoder.ln.weight"], sd_ref["decoder.ln.bias"]))
    return {"mels": mels, "dec_seqs": dec_seqs, "dec_ln_ref": np.concatenate(dec_ln_list, axis=0)}


def build_calibrated_gln(sd_ref: dict, cal_data: dict, cfg: dict):
    payload = {}
    sd_cur = {k: v.copy() for k, v in sd_ref.items()}

    for k, W in sd_ref.items():
        if W.ndim == 1:
            payload[k] = {"kind": "fp16", "data": W.astype(np.float16)}

    ep = sd_ref["encoder.positional_embedding"]
    payload["encoder.positional_embedding"] = {"kind": "sinusoid_flow", "L": ep.shape[0], "D": ep.shape[1], "base": 10000.0}
    sd_cur["encoder.positional_embedding"] = decode_entry(payload["encoder.positional_embedding"])

    dp = sd_ref["decoder.positional_embedding"]
    payload["decoder.positional_embedding"] = encode_lowrank_int8(dp, rank=32)
    sd_cur["decoder.positional_embedding"] = decode_entry(payload["decoder.positional_embedding"])

    for ck in ("encoder.conv1.weight", "encoder.conv2.weight"):
        payload[ck] = quantize_bubble_lattice(sd_ref[ck], qmax=15, block_size=64)
        sd_cur[ck] = decode_entry(payload[ck])

    def enc_frontend(mel_list, sd):
        outs = []
        for mel in mel_list:
            x = gelu(conv1d_k3(mel, sd["encoder.conv1.weight"], sd["encoder.conv1.bias"], stride=1, padding=1))
            x = gelu(conv1d_k3(x, sd["encoder.conv2.weight"], sd["encoder.conv2.bias"], stride=2, padding=1))
            outs.append(x.T + sd["encoder.positional_embedding"])
        return outs

    X_enc_ref = enc_frontend(cal_data["mels"], sd_ref)
    X_enc_cur = enc_frontend(cal_data["mels"], sd_cur)
    frame_idx = np.concatenate([np.arange(0, 220), np.linspace(220, 1499, 80, dtype=int)])
    stack_frames = lambda xs: np.concatenate([x[frame_idx] for x in xs], axis=0)

    for i in range(4):
        pfx = f"encoder.blocks.{i}"
        H_ln_ref = stack_frames([layer_norm(x, sd_ref[f"{pfx}.attn_ln.weight"], sd_ref[f"{pfx}.attn_ln.bias"]) for x in X_enc_ref])
        H_ln_cur = stack_frames([layer_norm(x, sd_cur[f"{pfx}.attn_ln.weight"], sd_cur[f"{pfx}.attn_ln.bias"]) for x in X_enc_cur])
        for sub in ("query", "key", "value"):
            k = f"{pfx}.attn.{sub}.weight"
            payload[k], sd_cur[k] = compress_linear_with_cal(
                sd_ref[k], H_ln_cur, H_ln_ref, cfg["r_attn"], cfg["q_attn"], 0.015, 0.65, 0.15, cfg["iters"]
            )

        def attn_pre_out(xs, sd):
            outs = []
            for x in xs:
                h = layer_norm(x, sd[f"{pfx}.attn_ln.weight"], sd[f"{pfx}.attn_ln.bias"])
                T, D = h.shape
                sc = 64 ** -0.25
                q = (h @ sd[f"{pfx}.attn.query.weight"].T + sd[f"{pfx}.attn.query.bias"]).reshape(T, 6, 64).transpose(1, 0, 2) * sc
                kk = (h @ sd[f"{pfx}.attn.key.weight"].T).reshape(T, 6, 64).transpose(1, 2, 0) * sc
                vv = (h @ sd[f"{pfx}.attn.value.weight"].T + sd[f"{pfx}.attn.value.bias"]).reshape(T, 6, 64).transpose(1, 0, 2)
                outs.append(np.matmul(softmax(np.matmul(q, kk), axis=-1), vv).transpose(1, 0, 2).reshape(T, D))
            return outs

        k_out = f"{pfx}.attn.out.weight"
        payload[k_out], sd_cur[k_out] = compress_linear_with_cal(
            sd_ref[k_out], stack_frames(attn_pre_out(X_enc_cur, sd_cur)), stack_frames(attn_pre_out(X_enc_ref, sd_ref)),
            cfg["r_attn"], cfg["q_attn"], 0.015, 0.65, 0.15, cfg["iters"],
        )

        X_mid_ref = [x + multihead_attn_cached(layer_norm(x, sd_ref[f"{pfx}.attn_ln.weight"], sd_ref[f"{pfx}.attn_ln.bias"]), None, sd_ref, f"{pfx}.attn") for x in X_enc_ref]
        X_mid_cur = [x + multihead_attn_cached(layer_norm(x, sd_cur[f"{pfx}.attn_ln.weight"], sd_cur[f"{pfx}.attn_ln.bias"]), None, sd_cur, f"{pfx}.attn") for x in X_enc_cur]

        M0_in_ref = stack_frames([layer_norm(x, sd_ref[f"{pfx}.mlp_ln.weight"], sd_ref[f"{pfx}.mlp_ln.bias"]) for x in X_mid_ref])
        M0_in_cur = stack_frames([layer_norm(x, sd_cur[f"{pfx}.mlp_ln.weight"], sd_cur[f"{pfx}.mlp_ln.bias"]) for x in X_mid_cur])
        k_m0 = f"{pfx}.mlp.0.weight"
        payload[k_m0], sd_cur[k_m0] = compress_linear_with_cal(
            sd_ref[k_m0], M0_in_cur, M0_in_ref, cfg["r_mlp"], cfg["q_mlp"], 0.015, 0.65, 0.15, cfg["iters"]
        )

        M2_in_ref = gelu(M0_in_ref @ sd_ref[k_m0].T + sd_ref[f"{pfx}.mlp.0.bias"])
        M2_in_cur = gelu(M0_in_cur @ sd_cur[k_m0].T + sd_cur[f"{pfx}.mlp.0.bias"])
        k_m2 = f"{pfx}.mlp.2.weight"
        payload[k_m2], sd_cur[k_m2] = compress_linear_with_cal(
            sd_ref[k_m2], M2_in_cur, M2_in_ref, cfg["r_mlp"], cfg["q_mlp"], 0.025, 0.65, 0.20, cfg["iters"]
        )

        X_enc_ref = [x + (gelu(layer_norm(x, sd_ref[f"{pfx}.mlp_ln.weight"], sd_ref[f"{pfx}.mlp_ln.bias"]) @ sd_ref[k_m0].T + sd_ref[f"{pfx}.mlp.0.bias"]) @ sd_ref[k_m2].T + sd_ref[f"{pfx}.mlp.2.bias"]) for x in X_mid_ref]
        X_enc_cur = [x + (gelu(layer_norm(x, sd_cur[f"{pfx}.mlp_ln.weight"], sd_cur[f"{pfx}.mlp_ln.bias"]) @ sd_cur[k_m0].T + sd_cur[f"{pfx}.mlp.0.bias"]) @ sd_cur[k_m2].T + sd_cur[f"{pfx}.mlp.2.bias"]) for x in X_mid_cur]

    feat_ref = [layer_norm(x, sd_ref["encoder.ln_post.weight"], sd_ref["encoder.ln_post.bias"]) for x in X_enc_ref]
    feat_cur = [layer_norm(x, sd_cur["encoder.ln_post.weight"], sd_cur["encoder.ln_post.bias"]) for x in X_enc_cur]

    X_ln_all = cal_data["dec_ln_ref"]
    H_emb_raw = (X_ln_all.astype(np.float64).T @ X_ln_all.astype(np.float64)) / float(len(X_ln_all))
    _, L_e, Linv_e, U_e = build_h_factors(H_emb_raw, damp_frac=0.25)
    k_emb = "decoder.token_embedding.weight"
    payload[k_emb], sd_cur[k_emb] = encode_calibrated_hn_gptq(
        sd_ref[k_emb], L_e, Linv_e, U_e, rank=cfg["r_emb"], tail_qmax=cfg["q_emb"], n_iters=2, block_size=64
    )

    seqs = cal_data["dec_seqs"]
    X_dec_ref = [sd_ref[k_emb][s] + sd_ref["decoder.positional_embedding"][: len(s)] for s in seqs]
    X_dec_cur = [sd_cur[k_emb][s] + sd_cur["decoder.positional_embedding"][: len(s)] for s in seqs]

    for i in range(4):
        pfx = f"decoder.blocks.{i}"
        S_in_ref = np.concatenate([layer_norm(x, sd_ref[f"{pfx}.attn_ln.weight"], sd_ref[f"{pfx}.attn_ln.bias"]) for x in X_dec_ref], axis=0)
        S_in_cur = np.concatenate([layer_norm(x, sd_cur[f"{pfx}.attn_ln.weight"], sd_cur[f"{pfx}.attn_ln.bias"]) for x in X_dec_cur], axis=0)
        for sub in ("query", "key", "value"):
            k = f"{pfx}.attn.{sub}.weight"
            payload[k], sd_cur[k] = compress_linear_with_cal(
                sd_ref[k], S_in_cur, S_in_ref, cfg["r_attn"], cfg["q_attn"], 0.08, 0.35, 0.40, cfg["iters"]
            )

        def dec_self_pre_out(xs, sd):
            outs = []
            for x in xs:
                h = layer_norm(x, sd[f"{pfx}.attn_ln.weight"], sd[f"{pfx}.attn_ln.bias"])
                T, D = h.shape
                sc = 64 ** -0.25
                q = (h @ sd[f"{pfx}.attn.query.weight"].T + sd[f"{pfx}.attn.query.bias"]).reshape(T, 6, 64).transpose(1, 0, 2) * sc
                kk = (h @ sd[f"{pfx}.attn.key.weight"].T).reshape(T, 6, 64).transpose(1, 2, 0) * sc
                vv = (h @ sd[f"{pfx}.attn.value.weight"].T + sd[f"{pfx}.attn.value.bias"]).reshape(T, 6, 64).transpose(1, 0, 2)
                qk = np.matmul(q, kk) + np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)[None, :, :]
                outs.append(np.matmul(softmax(qk, axis=-1), vv).transpose(1, 0, 2).reshape(T, D))
            return np.concatenate(outs, axis=0)

        k_so = f"{pfx}.attn.out.weight"
        payload[k_so], sd_cur[k_so] = compress_linear_with_cal(
            sd_ref[k_so], dec_self_pre_out(X_dec_cur, sd_cur), dec_self_pre_out(X_dec_ref, sd_ref),
            cfg["r_attn"], cfg["q_attn"], 0.08, 0.35, 0.40, cfg["iters"],
        )

        X_d1_ref = [x + multihead_attn_cached(layer_norm(x, sd_ref[f"{pfx}.attn_ln.weight"], sd_ref[f"{pfx}.attn_ln.bias"]), None, sd_ref, f"{pfx}.attn", causal=True) for x in X_dec_ref]
        X_d1_cur = [x + multihead_attn_cached(layer_norm(x, sd_cur[f"{pfx}.attn_ln.weight"], sd_cur[f"{pfx}.attn_ln.bias"]), None, sd_cur, f"{pfx}.attn", causal=True) for x in X_dec_cur]

        CQ_ref = np.concatenate([layer_norm(x, sd_ref[f"{pfx}.cross_attn_ln.weight"], sd_ref[f"{pfx}.cross_attn_ln.bias"]) for x in X_d1_ref], axis=0)
        CQ_cur = np.concatenate([layer_norm(x, sd_cur[f"{pfx}.cross_attn_ln.weight"], sd_cur[f"{pfx}.cross_attn_ln.bias"]) for x in X_d1_cur], axis=0)
        k_cq = f"{pfx}.cross_attn.query.weight"
        payload[k_cq], sd_cur[k_cq] = compress_linear_with_cal(
            sd_ref[k_cq], CQ_cur, CQ_ref, cfg["r_attn"], cfg["q_attn"], 0.08, 0.35, 0.40, cfg["iters"]
        )

        CKV_ref, CKV_cur = stack_frames(feat_ref), stack_frames(feat_cur)
        for sub in ("key", "value"):
            k = f"{pfx}.cross_attn.{sub}.weight"
            payload[k], sd_cur[k] = compress_linear_with_cal(
                sd_ref[k], CKV_cur, CKV_ref, cfg["r_attn"], cfg["q_attn"], 0.02, 0.65, 0.20, cfg["iters"]
            )

        def dec_cross_pre_out(xs, feats, sd):
            outs = []
            for x, xa in zip(xs, feats):
                h = layer_norm(x, sd[f"{pfx}.cross_attn_ln.weight"], sd[f"{pfx}.cross_attn_ln.bias"])
                T, D = h.shape
                S = xa.shape[0]
                sc = 64 ** -0.25
                q = (h @ sd[f"{pfx}.cross_attn.query.weight"].T + sd[f"{pfx}.cross_attn.query.bias"]).reshape(T, 6, 64).transpose(1, 0, 2) * sc
                kk = (xa @ sd[f"{pfx}.cross_attn.key.weight"].T).reshape(S, 6, 64).transpose(1, 2, 0) * sc
                vv = (xa @ sd[f"{pfx}.cross_attn.value.weight"].T + sd[f"{pfx}.cross_attn.value.bias"]).reshape(S, 6, 64).transpose(1, 0, 2)
                outs.append(np.matmul(softmax(np.matmul(q, kk), axis=-1), vv).transpose(1, 0, 2).reshape(T, D))
            return np.concatenate(outs, axis=0)

        k_co = f"{pfx}.cross_attn.out.weight"
        payload[k_co], sd_cur[k_co] = compress_linear_with_cal(
            sd_ref[k_co], dec_cross_pre_out(X_d1_cur, feat_cur, sd_cur), dec_cross_pre_out(X_d1_ref, feat_ref, sd_ref),
            cfg["r_attn"], cfg["q_attn"], 0.08, 0.35, 0.40, cfg["iters"],
        )

        X_d2_ref = [x + multihead_attn_cached(layer_norm(x, sd_ref[f"{pfx}.cross_attn_ln.weight"], sd_ref[f"{pfx}.cross_attn_ln.bias"]), xa, sd_ref, f"{pfx}.cross_attn", causal=False) for x, xa in zip(X_d1_ref, feat_ref)]
        X_d2_cur = [x + multihead_attn_cached(layer_norm(x, sd_cur[f"{pfx}.cross_attn_ln.weight"], sd_cur[f"{pfx}.cross_attn_ln.bias"]), xa, sd_cur, f"{pfx}.cross_attn", causal=False) for x, xa in zip(X_d1_cur, feat_cur)]

        DM0_ref = np.concatenate([layer_norm(x, sd_ref[f"{pfx}.mlp_ln.weight"], sd_ref[f"{pfx}.mlp_ln.bias"]) for x in X_d2_ref], axis=0)
        DM0_cur = np.concatenate([layer_norm(x, sd_cur[f"{pfx}.mlp_ln.weight"], sd_cur[f"{pfx}.mlp_ln.bias"]) for x in X_d2_cur], axis=0)
        k_dm0 = f"{pfx}.mlp.0.weight"
        payload[k_dm0], sd_cur[k_dm0] = compress_linear_with_cal(
            sd_ref[k_dm0], DM0_cur, DM0_ref, cfg["r_mlp"], cfg["q_mlp"], 0.08, 0.35, 0.40, cfg["iters"]
        )

        DM2_ref = gelu(DM0_ref @ sd_ref[k_dm0].T + sd_ref[f"{pfx}.mlp.0.bias"])
        DM2_cur = gelu(DM0_cur @ sd_cur[k_dm0].T + sd_cur[f"{pfx}.mlp.0.bias"])
        k_dm2 = f"{pfx}.mlp.2.weight"
        payload[k_dm2], sd_cur[k_dm2] = compress_linear_with_cal(
            sd_ref[k_dm2], DM2_cur, DM2_ref, cfg["r_mlp"], cfg["q_mlp"], 0.18, 0.35, 0.50, cfg["iters"]
        )

        X_dec_ref = [x + (gelu(layer_norm(x, sd_ref[f"{pfx}.mlp_ln.weight"], sd_ref[f"{pfx}.mlp_ln.bias"]) @ sd_ref[k_dm0].T + sd_ref[f"{pfx}.mlp.0.bias"]) @ sd_ref[k_dm2].T + sd_ref[f"{pfx}.mlp.2.bias"]) for x in X_d2_ref]
        X_dec_cur = [x + (gelu(layer_norm(x, sd_cur[f"{pfx}.mlp_ln.weight"], sd_cur[f"{pfx}.mlp_ln.bias"]) @ sd_cur[k_dm0].T + sd_cur[f"{pfx}.mlp.0.bias"]) @ sd_cur[k_dm2].T + sd_cur[f"{pfx}.mlp.2.bias"]) for x in X_d2_cur]

    return payload, sd_cur


# ---------------------------------------------------------------------------
# .glnc Flat-Binary Exporter
# ---------------------------------------------------------------------------
def pack_bubbles_64(Q: np.ndarray) -> tuple[int, bytes]:
    assert Q.ndim == 2 and Q.shape[1] == 64
    qmax = int(np.max(np.abs(Q))) if Q.size else 0
    nb = Q.shape[0]

    if qmax <= 1:
        v = np.pad(Q.astype(np.int32) + 1, ((0, 0), (0, 1)), constant_values=1).reshape(nb, 13, 5)
        p = (v[:, :, 0] + 3 * v[:, :, 1] + 9 * v[:, :, 2] + 27 * v[:, :, 3] + 81 * v[:, :, 4]).astype(np.uint8)
        return SCH_TRIT5, p.tobytes()

    if qmax <= 2:
        v = np.pad(Q.astype(np.int32) + 2, ((0, 0), (0, 2)), constant_values=2).reshape(nb, 22, 3)
        p = (v[:, :, 0] + 5 * v[:, :, 1] + 25 * v[:, :, 2]).astype(np.uint8)
        return SCH_QUINT3, p.tobytes()

    if qmax <= 3:
        v = (Q.astype(np.uint32) + 3).reshape(nb, 8, 8)
        b24 = (
            v[:, :, 0] | (v[:, :, 1] << 3) | (v[:, :, 2] << 6) | (v[:, :, 3] << 9)
            | (v[:, :, 4] << 12) | (v[:, :, 5] << 15) | (v[:, :, 6] << 18) | (v[:, :, 7] << 21)
        )
        p = np.empty((nb, 8, 3), dtype=np.uint8)
        p[:, :, 0] = b24 & 0xFF
        p[:, :, 1] = (b24 >> 8) & 0xFF
        p[:, :, 2] = (b24 >> 16) & 0xFF
        return SCH_BIT3, p.tobytes()

    if qmax <= 7:
        v = (Q.astype(np.uint8) + 7).reshape(nb, 32, 2)
        return SCH_BIT4, (v[:, :, 0] | (v[:, :, 1] << 4)).astype(np.uint8).tobytes()

    if qmax <= 15:
        v = (Q.astype(np.uint64) + 15).reshape(nb, 8, 8)
        b40 = (
            v[:, :, 0] | (v[:, :, 1] << 5) | (v[:, :, 2] << 10) | (v[:, :, 3] << 15)
            | (v[:, :, 4] << 20) | (v[:, :, 5] << 25) | (v[:, :, 6] << 30) | (v[:, :, 7] << 35)
        )
        p = np.empty((nb, 8, 5), dtype=np.uint8)
        for j in range(5):
            p[:, :, j] = (b40 >> (8 * j)) & 0xFF
        return SCH_BIT5, p.tobytes()

    raise ValueError(f"Unsupported qmax={qmax}")


def _align64(buf: bytearray):
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def _serialize_int8_factor(f: dict) -> bytes:
    out = bytearray(f["scale"].astype(np.float16).tobytes())
    if len(out) % 4:
        out.extend(b"\x00" * (4 - len(out) % 4))
    out.extend(np.ascontiguousarray(f["Q"], dtype=np.int8).tobytes())
    return bytes(out)


def _build_vocab_blob(assets_dir: Path, n_vocab: int = 51865) -> bytes:
    id_to_bytes = {}
    with (assets_dir / "multilingual.tiktoken").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, idx = line.split()
            id_to_bytes[int(idx)] = base64.b64decode(b64)
    offsets = np.zeros(n_vocab + 1, dtype=np.uint32)
    raw = bytearray()
    for i in range(n_vocab):
        offsets[i] = len(raw)
        raw.extend(id_to_bytes.get(i, b""))
    offsets[n_vocab] = len(raw)
    return offsets.tobytes() + bytes(raw)


def export_glnc(payload: dict, out_path: Path, assets_dir: Path):
    mel_filters = np.load(assets_dir / "mel_filters.npz")["mel_80"].astype(np.float32)
    assert mel_filters.shape == (80, 201)
    vocab_blob = _build_vocab_blob(assets_dir, 51865)

    keys = sorted(payload.keys())
    n_tensors = len(keys)
    header_size = 64
    dir_entry_size = 128
    data_start = ((header_size + n_tensors * dir_entry_size + 63) // 64) * 64

    data_buf = bytearray()
    dir_entries = []

    for k in keys:
        _align64(data_buf)
        off = data_start + len(data_buf)
        v = payload[k]
        kind_str = v["kind"]
        d0 = d1 = d2 = r = bs = scheme = pad = 0

        if kind_str == "fp16":
            arr = np.ascontiguousarray(v["data"], dtype=np.float16)
            sh = arr.shape
            d0 = sh[0] if len(sh) >= 1 else 1
            d1 = sh[1] if len(sh) >= 2 else 1
            d2 = sh[2] if len(sh) >= 3 else 1
            kind_id = KIND_FP16_RAW
            blob = arr.tobytes()
        elif kind_str == "sinusoid_flow":
            kind_id = KIND_SINUSOID
            d0, d1, d2 = int(v["L"]), int(v["D"]), 1
            blob = struct.pack("<f", float(v["base"]))
        elif kind_str == "hn_head_only":
            kind_id = KIND_HN_HEAD_ONLY
            d0, d1, d2 = int(v["orig_shape"][0]), int(v["orig_shape"][1]), 1
            r = int(v["r"])
            blob = _serialize_int8_factor(v["A_q"]) + _serialize_int8_factor(v["B_q"])
        elif kind_str == "blat":
            kind_id = KIND_PACKED_BLAT
            sh = v["shape"]
            d0 = int(sh[0])
            d1 = int(sh[1]) if len(sh) >= 2 else 1
            d2 = int(sh[2]) if len(sh) >= 3 else 1
            bs, pad = int(v["bs"]), int(v["pad"])
            scheme, packed = pack_bubbles_64(v["Q"])
            st = np.ascontiguousarray(v["step"], dtype=np.float16).tobytes()
            if len(st) % 16:
                st += b"\x00" * (16 - len(st) % 16)
            blob = st + packed
        elif kind_str == "hn_split":
            kind_id = KIND_PACKED_HN_SPLIT
            d0, d1, d2 = int(v["orig_shape"][0]), int(v["orig_shape"][1]), 1
            r = int(v["r"])
            tail = v["tail"]
            bs, pad = int(tail["bs"]), int(tail["pad"])
            scheme, packed = pack_bubbles_64(tail["Q"])
            part = bytearray(_serialize_int8_factor(v["A_q"]))
            if len(part) % 16:
                part.extend(b"\x00" * (16 - len(part) % 16))
            part.extend(_serialize_int8_factor(v["B_q"]))
            if len(part) % 16:
                part.extend(b"\x00" * (16 - len(part) % 16))
            part.extend(np.ascontiguousarray(tail["step"], dtype=np.float16).tobytes())
            if len(part) % 16:
                part.extend(b"\x00" * (16 - len(part) % 16))
            part.extend(packed)
            blob = bytes(part)
        else:
            raise ValueError(f"Unsupported tensor kind: {kind_str}")

        data_buf.extend(blob)
        name_bytes = k.encode("ascii")
        assert len(name_bytes) < 64
        entry = struct.pack(
            "<64s8I2Q16x",
            name_bytes + b"\x00" * (64 - len(name_bytes)),
            kind_id, d0, d1, d2, r, bs, scheme, pad, off, len(blob),
        )
        dir_entries.append(entry)

    _align64(data_buf)
    mel_offset = data_start + len(data_buf)
    data_buf.extend(mel_filters.tobytes())

    _align64(data_buf)
    vocab_offset = data_start + len(data_buf)
    data_buf.extend(vocab_blob)

    header = struct.pack(
        "<4s10I2Q4x",
        b"GLNC", 1, n_tensors, 51865, 80, 1500, 384, 6, 4, 448, 4,
        mel_offset, vocab_offset,
    )
    out_buf = bytearray(header)
    for e in dir_entries:
        out_buf.extend(e)
    out_buf.extend(b"\x00" * (data_start - len(out_buf)))
    out_buf.extend(data_buf)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out_buf))
    weights_mb = (mel_offset - data_start) / 1e6
    print(
        f"Exported {out_path} | total={len(out_buf)/1e6:.2f} MB "
        f"(weights={weights_mb:.2f} MB, mel+vocab={(len(out_buf)-mel_offset)/1e6:.2f} MB)",
        flush=True,
    )


def weight_errors(sd_ref: dict, sd_rec: dict) -> dict:
    groups = {"all_2d": [0.0, 0.0], "token_emb": [0.0, 0.0], "pos_emb": [0.0, 0.0], "attn": [0.0, 0.0], "mlp": [0.0, 0.0]}
    for k, w0 in sd_ref.items():
        if w0.ndim < 2:
            continue
        w1 = sd_rec[k]
        diff2 = float(np.sum((w0 - w1) ** 2))
        ref2 = float(np.sum(w0 ** 2))
        groups["all_2d"][0] += diff2
        groups["all_2d"][1] += ref2
        g = (
            "token_emb" if "token_embedding" in k
            else "pos_emb" if "positional_embedding" in k
            else "attn" if (".attn." in k or ".cross_attn." in k)
            else "mlp" if ".mlp." in k
            else None
        )
        if g:
            groups[g][0] += diff2
            groups[g][1] += ref2
    return {g: math.sqrt(v[0] / max(v[1], 1e-12)) for g, v in groups.items()}


DEFAULT_OUT_NAMES = {
    "universal-hq": "GLN_Universal_HQ.glnc",
    "calibrated-13mb": "Calib_GLN_13MB.glnc",
    "calibrated-11mb": "Calib_GLN_11MB.glnc",
    "q4-baseline": "Baseline_Uncalib_Q4.glnc",
    "fp16": "FP16_Original.glnc",
}


def main():
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Compress OpenAI Whisper-tiny into `.glnc` format.")
    ap.add_argument(
        "--mode",
        default="universal-hq",
        choices=list(DEFAULT_OUT_NAMES.keys()),
        help="Compression preset (default: universal-hq, data-free)",
    )
    ap.add_argument("--model", type=Path, default=repo_root / "models" / "tiny.pt")
    ap.add_argument("--assets", type=Path, default=DEFAULT_ASSETS_DIR)
    ap.add_argument("--out", type=Path, default=None, help="Output .glnc path")
    ap.add_argument("--calib-dir", type=Path, default=None, help="Directory of 16 kHz mono WAV files for calibrated modes")
    ap.add_argument("--calib-lang", default="en", choices=sorted(LANG_TOKENS.keys()))
    ap.add_argument("--calib-clips", type=int, default=16)
    args = ap.parse_args()

    out_path = args.out or (repo_root / "models" / DEFAULT_OUT_NAMES[args.mode])
    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    _, sd_ref = load_state_dict(args.model)

    if args.mode == "universal-hq":
        payload, sd_rec = build_universal_hq(sd_ref)
    elif args.mode == "q4-baseline":
        payload = {
            k: ({"kind": "fp16", "data": W.astype(np.float16)} if W.ndim == 1 else quantize_bubble_lattice(W, qmax=7, block_size=64))
            for k, W in sd_ref.items()
        }
        sd_rec = {k: decode_entry(v) for k, v in payload.items()}
    elif args.mode == "fp16":
        payload = {k: {"kind": "fp16", "data": W.astype(np.float16)} for k, W in sd_ref.items()}
        sd_rec = {k: W.astype(np.float16).astype(np.float32) for k, W in sd_ref.items()}
    elif args.mode in ("calibrated-13mb", "calibrated-11mb"):
        if args.calib_dir is None:
            raise SystemExit(f"Mode '{args.mode}' requires --calib-dir pointing to 16 kHz mono WAV calibration clips.")
        cal_data = collect_calibration_data(sd_ref, args.calib_dir, args.assets, args.calib_lang, max_clips=args.calib_clips)
        cfg = (
            {"r_emb": 24, "q_emb": 1, "r_mlp": 20, "q_mlp": 3, "r_attn": 20, "q_attn": 5, "iters": 3}
            if args.mode == "calibrated-13mb"
            else {"r_emb": 20, "q_emb": 1, "r_mlp": 16, "q_mlp": 2, "r_attn": 16, "q_attn": 3, "iters": 3}
        )
        payload, sd_rec = build_calibrated_gln(sd_ref, cal_data, cfg)
    else:
        raise ValueError(args.mode)

    werr = weight_errors(sd_ref, sd_rec)
    print(
        f"Mode={args.mode} built in {time.time() - t0:.1f}s | "
        f"RelFroErr 2D={werr['all_2d']:.4f} "
        f"(emb={werr['token_emb']:.4f}, pos={werr['pos_emb']:.4f}, attn={werr['attn']:.4f}, mlp={werr['mlp']:.4f})",
        flush=True,
    )
    export_glnc(payload, out_path, args.assets)


if __name__ == "__main__":
    main()
