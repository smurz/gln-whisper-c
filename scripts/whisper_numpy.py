"""
Pure-NumPy bit-faithful Whisper-tiny inference engine (encoder + greedy decoder).
Zero PyTorch dependency — loads FP16 tensors directly from OpenAI `tiny.pt` zip archive.
"""
import argparse
import base64
import io
import os
import pickle
import time
import wave
import zipfile
from pathlib import Path
import numpy as np

DEFAULT_ASSETS_DIR = Path(
    os.environ.get("GLN_WHISPER_ASSETS", str(Path(__file__).resolve().parent.parent / "assets"))
)

# Whisper special tokens (multilingual v1 / tiny)
SOT = 50258
LANG_EN = 50259
LANG_RU = 50263
TRANSCRIBE = 50359
NO_TIMESTAMPS = 50363
EOT = 50257

LANG_TOKENS = {
    "en": 50259,
    "zh": 50260,
    "de": 50261,
    "es": 50262,
    "ru": 50263,
    "ko": 50264,
    "fr": 50265,
    "ja": 50266,
    "pt": 50267,
    "tr": 50268,
    "pl": 50269,
    "it": 50274,
    "uk": 50280,
}


class FakeStorage:
    def __init__(self, dtype, key, size):
        self.dtype, self.key, self.size = dtype, key, size


class TorchUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return FakeStorage(pid[1], pid[2], pid[4])

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda st, off, sz, strd, rg, hk: (st, off, sz, strd)
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "collections" and name == "OrderedDict":
            return dict
        return super().find_class(module, name)


DTYPE_MAP = {
    "HalfStorage": np.float16,
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
}


def load_state_dict(path: str | Path):
    """Load OpenAI Whisper `.pt` zip checkpoint into float32 NumPy tensors without PyTorch."""
    tensors = {}
    with zipfile.ZipFile(str(path)) as z:
        pkl_name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        prefix = pkl_name[: -len("data.pkl")]
        ckpt = TorchUnpickler(io.BytesIO(z.read(pkl_name))).load()
        dims = ckpt["dims"]
        sd = ckpt["model_state_dict"]
        for k, (st, off, sz, strd) in sd.items():
            raw = z.read(f"{prefix}data/{st.key}")
            dt = DTYPE_MAP[st.dtype]
            arr = np.frombuffer(raw, dtype=dt)
            itemsize = np.dtype(dt).itemsize
            byte_strides = tuple(s * itemsize for s in strd)
            view = np.lib.stride_tricks.as_strided(
                arr[off:], shape=sz, strides=byte_strides
            )
            tensors[k] = np.array(view, dtype=np.float32)
    return dims, tensors


def load_vocab(assets_dir: Path | str = DEFAULT_ASSETS_DIR):
    assets_dir = Path(assets_dir)
    id_to_bytes = {}
    with (assets_dir / "multilingual.tiktoken").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, idx = line.split()
            id_to_bytes[int(idx)] = base64.b64decode(b64)
    return id_to_bytes


def decode_tokens(ids, id_to_bytes):
    buf = bytearray()
    for tid in ids:
        if tid in id_to_bytes:
            buf.extend(id_to_bytes[tid])
    return buf.decode("utf-8", errors="replace").strip()


def load_wav_16k(path: str | Path) -> np.ndarray:
    """Load 16 kHz mono 16-bit PCM WAV and pad/trim to Whisper's 30 s (480,000 samples) window."""
    with wave.open(str(path), "rb") as w:
        if not (w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 16000):
            raise ValueError(
                f"Expected 16 kHz mono 16-bit PCM WAV, got "
                f"{w.getframerate()} Hz, {w.getnchannels()} ch, {w.getsampwidth()*8}-bit"
            )
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    target = 480000
    if len(audio) >= target:
        return audio[:target]
    out = np.zeros(target, dtype=np.float32)
    out[: len(audio)] = audio
    return out


def log_mel_spectrogram(audio: np.ndarray, assets_dir: Path | str = DEFAULT_ASSETS_DIR) -> np.ndarray:
    """Exact OpenAI Whisper log-mel spectrogram (80, 3000)."""
    assets_dir = Path(assets_dir)
    n_fft = 400
    hop = 160
    padded = np.pad(audio, n_fft // 2, mode="reflect")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    n_frames = 1 + (len(padded) - n_fft) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, n_fft), strides=strides
    )
    stft = np.fft.rfft(frames * window, axis=1)
    magnitudes = (np.abs(stft[:-1]) ** 2).T.astype(np.float32)

    filters = np.load(assets_dir / "mel_filters.npz")["mel_80"].astype(np.float32)
    mel_spec = filters @ magnitudes
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    z = x * 0.7071067811865476
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_z = sign * (1.0 - poly * np.exp(-az * az))
    return 0.5 * x * (1.0 + erf_z)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def conv1d_k3(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, padding: int = 1) -> np.ndarray:
    xp = np.pad(x, ((0, 0), (padding, padding)), mode="constant")
    L_out = (x.shape[1] + 2 * padding - 3) // stride + 1
    cols = np.concatenate(
        [
            xp[:, 0 : L_out * stride : stride],
            xp[:, 1 : 1 + L_out * stride : stride],
            xp[:, 2 : 2 + L_out * stride : stride],
        ],
        axis=0,
    )
    w_mat = np.concatenate([w[:, :, 0], w[:, :, 1], w[:, :, 2]], axis=1)
    return w_mat @ cols + b[:, None]


def multihead_attn_cached(x, xa, sd, prefix, n_head=6, causal=False, kv_cache=None):
    T, D = x.shape
    dh = D // n_head
    scale = dh ** -0.25

    q = x @ sd[f"{prefix}.query.weight"].T + sd[f"{prefix}.query.bias"]
    qh = q.reshape(T, n_head, dh).transpose(1, 0, 2) * scale

    if kv_cache is not None and prefix in kv_cache:
        kh, vh = kv_cache[prefix]
        S = vh.shape[1]
    else:
        src = x if xa is None else xa
        k = src @ sd[f"{prefix}.key.weight"].T
        v = src @ sd[f"{prefix}.value.weight"].T + sd[f"{prefix}.value.bias"]
        S = src.shape[0]
        kh = k.reshape(S, n_head, dh).transpose(1, 2, 0) * scale
        vh = v.reshape(S, n_head, dh).transpose(1, 0, 2)
        if kv_cache is not None and xa is not None:
            kv_cache[prefix] = (kh, vh)

    qk = np.matmul(qh, kh)
    if causal:
        mask = np.triu(np.full((T, S), -1e9, dtype=np.float32), k=1)
        qk = qk + mask[None, :, :]
    w = softmax(qk, axis=-1)
    wv = np.matmul(w, vh)
    out = wv.transpose(1, 0, 2).reshape(T, D)
    return out @ sd[f"{prefix}.out.weight"].T + sd[f"{prefix}.out.bias"]


def residual_block(x, xa, sd, prefix, n_head=6, causal=False, has_cross=False, kv_cache=None):
    h = layer_norm(x, sd[f"{prefix}.attn_ln.weight"], sd[f"{prefix}.attn_ln.bias"])
    x = x + multihead_attn_cached(h, None, sd, f"{prefix}.attn", n_head=n_head, causal=causal, kv_cache=None)
    if has_cross:
        h = layer_norm(x, sd[f"{prefix}.cross_attn_ln.weight"], sd[f"{prefix}.cross_attn_ln.bias"])
        x = x + multihead_attn_cached(h, xa, sd, f"{prefix}.cross_attn", n_head=n_head, causal=False, kv_cache=kv_cache)
    h = layer_norm(x, sd[f"{prefix}.mlp_ln.weight"], sd[f"{prefix}.mlp_ln.bias"])
    h = gelu(h @ sd[f"{prefix}.mlp.0.weight"].T + sd[f"{prefix}.mlp.0.bias"])
    h = h @ sd[f"{prefix}.mlp.2.weight"].T + sd[f"{prefix}.mlp.2.bias"]
    return x + h


def encode(mel: np.ndarray, sd: dict, n_layer: int = 4, n_head: int = 6) -> np.ndarray:
    x = gelu(conv1d_k3(mel, sd["encoder.conv1.weight"], sd["encoder.conv1.bias"], stride=1, padding=1))
    x = gelu(conv1d_k3(x, sd["encoder.conv2.weight"], sd["encoder.conv2.bias"], stride=2, padding=1))
    x = x.T
    x = x + sd["encoder.positional_embedding"]
    for i in range(n_layer):
        x = residual_block(x, None, sd, f"encoder.blocks.{i}", n_head=n_head, causal=False, has_cross=False)
    return layer_norm(x, sd["encoder.ln_post.weight"], sd["encoder.ln_post.bias"])


def decode_logits(tokens: list[int], audio_feat: np.ndarray, sd: dict, n_layer: int = 4, n_head: int = 6, kv_cache=None, last_only: bool = True) -> np.ndarray:
    T = len(tokens)
    x = sd["decoder.token_embedding.weight"][tokens] + sd["decoder.positional_embedding"][:T]
    for i in range(n_layer):
        x = residual_block(x, audio_feat, sd, f"decoder.blocks.{i}", n_head=n_head, causal=True, has_cross=True, kv_cache=kv_cache)
    x = layer_norm(x, sd["decoder.ln.weight"], sd["decoder.ln.bias"])
    if last_only:
        return x[-1:] @ sd["decoder.token_embedding.weight"].T
    return x @ sd["decoder.token_embedding.weight"].T


def greedy_transcribe(
    wav_path: str | Path,
    sd: dict,
    vocab: dict,
    lang_token: int = LANG_EN,
    max_new: int = 64,
    mel_override=None,
    assets_dir: Path | str = DEFAULT_ASSETS_DIR,
):
    mel = mel_override if mel_override is not None else log_mel_spectrogram(load_wav_16k(wav_path), assets_dir=assets_dir)
    feat = encode(mel, sd)
    tokens = [SOT, lang_token, TRANSCRIBE, NO_TIMESTAMPS]
    gen = []
    first_logits = None
    kv_cache = {}
    for _ in range(max_new):
        logits = decode_logits(tokens, feat, sd, kv_cache=kv_cache)[-1]
        if first_logits is None:
            first_logits = logits
        nxt = int(np.argmax(logits))
        if nxt == EOT:
            break
        tokens.append(nxt)
        gen.append(nxt)
    return decode_tokens(gen, vocab), gen, feat, first_logits


def main():
    ap = argparse.ArgumentParser(description="Pure-NumPy Whisper-tiny reference transcription.")
    ap.add_argument("model", type=Path, help="Path to OpenAI Whisper tiny.pt")
    ap.add_argument("wav", type=Path, help="Path to 16 kHz mono 16-bit PCM WAV file")
    ap.add_argument("--lang", default="en", choices=sorted(LANG_TOKENS.keys()))
    ap.add_argument("--assets", type=Path, default=DEFAULT_ASSETS_DIR)
    args = ap.parse_args()

    t0 = time.time()
    _, sd = load_state_dict(args.model)
    vocab = load_vocab(args.assets)
    txt, gen, _, _ = greedy_transcribe(args.wav, sd, vocab, lang_token=LANG_TOKENS[args.lang], assets_dir=args.assets)
    print(f"[{time.time() - t0:.2f}s] ({len(gen)} tokens) {txt}")


if __name__ == "__main__":
    main()
