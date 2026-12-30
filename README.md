# gln-whisper-c

**Harder-Narasimhan steep-head + packed bubble-64 lattice compression for OpenAI Whisper-tiny, paired with a standalone zero-dependency pure-C AVX2/FMA/F16C runtime.**

Compress OpenAI Whisper-tiny (37.76M parameters, 75.52 MB FP16 / 151 MB FP32) into self-contained `.glnc` binaries (**22.14 MB completely data-free**, or **14.28–15.95 MB calibrated**) and run full 30-second-window transcription on CPU in **~230–340 ms** from a **~257 KB** standalone C executable — no PyTorch, no ONNX, no external DLLs.

---

## Highlights

- **Data-free `GLN_Universal_HQ` (22.14 MB `.glnc`, 21.53 MB resident RAM — 3.51× vs FP16, 7.01× vs FP32):** built with **zero calibration data** (preserves all Whisper languages and live microphone acoustics). On an 87-clip strict holdout benchmark, it reaches **84.0% Top-1 token agreement** with FP16 (`0.9745` encoder cosine, `0.159` KL, `100%` clean `<EOT>`) — compared to **57.1% Top-1 / 70.4% CER** for a matched-size uncalibrated 4-bit baseline (20.73 MB), cutting CER by **3.5× overall** and **8.0× on unseen voices** (`6.3%` vs `50.2%`).
- **Calibrated `Calib_GLN_13MB` (15.95 MB, 4.94× vs FP16) & `Calib_GLN_11MB` (14.28 MB, 5.58× vs FP16):** activation-weighted Harder-Narasimhan steep heads + upper-triangular Cholesky GPTQ + closed-form sequential ridge drift compensation (zero backpropagation).
- **Zero-decompression pure-C AVX2 runtime ([gln_whisper.c](gln_whisper.c)):** unpacks `TRIT5` (1.625 bpp), `QUINT3` (2.75 bpp), `BIT3` (3 bpp), `BIT4` (4 bpp), and `BIT5` (5 bpp) 64-element bubbles directly inside AVX2/FMA GEMM kernels without ever expanding compressed weights to FP32. Includes built-in 16 kHz WAV loading, STFT log-mel spectrogram, BPE decoder, persistent `--serve` IPC mode, and a local browser microphone UI.
- **Pure-NumPy compressor ([scripts/compress_gln.py](scripts/compress_gln.py)):** reads OpenAI `tiny.pt` directly with standard Python + NumPy (no PyTorch installation needed).

---

## Quick Start (Prebuilt Windows Binary & Models)

Download `gln_whisper.exe` and `GLN_Universal_HQ.glnc` (recommended for live microphone and multilingual speech) from [**GitHub Releases (`v0.1.0`)**](https://github.com/smurz/gln-whisper-c/releases/tag/v0.1.0).

### 1. Command-line transcription

```bash
# Input must be a 16 kHz, 16-bit PCM mono WAV file
gln_whisper.exe GLN_Universal_HQ.glnc sample.wav --lang en
gln_whisper.exe GLN_Universal_HQ.glnc sample_ru.wav --lang ru --threads 16
```

Supported `--lang` codes: `en`, `ru`, `de`, `es`, `fr`, `it`, `pt`, `pl`, `tr`, `uk`, `zh`, `ja`, `ko` (or any numeric Whisper language token ID `50259..50357`).

### 2. Local Browser UI (Microphone + Drag-and-Drop WAV/MP3/OGG)

Place your downloaded `.glnc` file(s) inside `./models/` (or alongside `gln_whisper.exe`), then run:

```bash
python web/web_app.py
```

Open `http://127.0.0.1:8765` in your browser. Audio from your microphone or dropped MP3/OGG/M4A/WAV files is resampled to 16 kHz mono WAV in the browser and sent to persistent warm `gln_whisper --serve` worker processes.

---

## Benchmark Results (87-Clip Strict Holdout)

Evaluated on 87 strictly held-out test clips (`split == "test"`, 445 reference tokens across `ru_Irina` n=29, `en_David` n=29, and unseen voice `en_Zira` n=29; zero overlap with the 16 calibration clips used for `Calib_GLN_*`). Timing measured on an Intel Core i9-13900H (16 threads, Windows MSVC `/O2 /arch:AVX2 /fp:fast`) over the full 30-second Whisper encoder window.

| Model | `.glnc` Disk / Resident RAM | Calib Data | 2D Rel. Weight Err | Encoder Cosine | Mean KL | Top-1 vs FP16 | CER vs FP16 | NormExact / Exact | Clean `<EOT>` | Pure-C Avg / p50 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FP16_Original` | 76.12 / 75.52 MB *(151 MB FP32)* | — | 0.0000 | 1.0000 | 0.000 | 100.0% | 0.0% | 100% / 100% | 100.0% | 221.3 / 216.8 ms |
| `Baseline_Uncalib_Q4` *(4-bit blk64)* | 20.73 / 20.13 MB | None | 0.0627 | 0.7838 | 0.823 | 57.1% | 70.4% | 21.8% / 4.6% | 97.7% | 217.5 / 216.3 ms |
| `Calib_GLN_11MB` *(5.58× vs FP16)* | 14.28 / 13.52 MB | 16 clips | 0.0740 | 0.9326 | 0.784 | 62.5% | 43.2% | 26.4% / — | 98.9% | 235.6 / 228.1 ms |
| `Calib_GLN_13MB` *(4.94× vs FP16)* | 15.95 / 15.28 MB | 16 clips | 0.0581 | 0.9570 | 0.431 | 72.1% | 35.0% | 29.9% / — | 96.6% | 253.8 / 238.4 ms |
| **`GLN_Universal_HQ` *(3.51× vs FP16)*** | **22.14 / 21.53 MB** | **None** | **0.0214** | **0.9745** | **0.159** | **84.0%** | **20.4%** | **59.8% / 46.0%** | **100.0%** | **324.0 / 341.7 ms** |

### Subgroup Breakdown: Data-Free `GLN_Universal_HQ` vs Data-Free 4-bit Baseline

| Subgroup (n = 29 each) | Model | Encoder Cosine | Mean KL | Top-1 vs FP16 | CER vs FP16 | NormExact / Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `en_Zira` *(unseen voice)* | `Baseline_Uncalib_Q4` (20.73 MB) | 0.7834 | 0.713 | 66.7% | 50.2% | 27.6% / 3.4% |
| `en_Zira` *(unseen voice)* | **`GLN_Universal_HQ` (22.14 MB)** | **0.9756** | **0.119** | **89.1%** | **6.3%** | **75.9% / 58.6%** |
| `en_David` | `Baseline_Uncalib_Q4` (20.73 MB) | 0.7798 | 0.720 | 64.1% | 59.6% | 24.1% / 6.9% |
| `en_David` | **`GLN_Universal_HQ` (22.14 MB)** | **0.9743** | **0.156** | **84.4%** | **10.6%** | **69.0% / 51.7%** |
| `ru_Irina` | `Baseline_Uncalib_Q4` (20.73 MB) | 0.7882 | 0.990 | 45.7% | 93.2% | 13.8% / 3.4% |
| `ru_Irina` | **`GLN_Universal_HQ` (22.14 MB)** | **0.9735** | **0.195** | **80.3%** | **38.2%** | **34.5% / 27.6%** |

Raw JSON evaluation outputs are stored in [`benchmarks/`](benchmarks/).

---

## Method & Mathematical Inspiration

The decomposition pipeline was inspired by studying the Lean 4 constructions in [`constantterm/gln`](https://github.com/constantterm/gln) (`GaussianModel/Foundations`) and probing how far those structural ideas carry on real trained Whisper-tiny weights. *(This is an independent empirical ML compression project and makes no claim regarding the formal verification status of `constantterm/gln`.)*

Probing `tiny.pt` revealed four clear structural regimes:

1. **Analytic Positional Flow (`Theta/Defs.lean`):**
   - `encoder.positional_embedding` (`1500 × 384`, 1.15 MB FP16) matches the closed-form sinusoidal formula to relative error `1.65e-4` → replaced with **16 bytes** (`L, D, base`) and synthesized on the fly in C.
   - `decoder.positional_embedding` (`448 × 384`, learned) has effective rank `6.9` (`r90 = 11`, `r99 = 36`) → compressed to a rank-32/48 `int8` low-rank flow (`~27–40 KB`).
2. **Harder-Narasimhan Steep-Head / Flat-Tail Split (`Slopes/HarderNarasimhanSteps.lean`):**
   - `decoder.token_embedding.weight` (`51865 × 384`, **52.7% of all model parameters**) has an extreme spectral spike (`erank = 2.9`, `r90 = 18/384`) over an almost flat tail (`r99 = 297/384`).
   - Decomposing every 2D weight matrix as $W \approx A B + Q_{\text{bubble}}$ via 3 alternating iterations — peeling off an `int8` steep low-rank head $AB$ (`r = 24..32`) and quantizing the whitened/flat residual $Q_{\text{bubble}}$ — cuts quantization error on 1.6–3 bit tails by **3.4–3.5×**.
3. **Local Bubble-64 Lattice Scaling (`Line.bubble` / `BohrTransference.lean`):**
   - Whisper encoder attention projections contain `15–20σ` weight outliers that cause global per-row quantization to collapse (`EncCos = 0.28`).
   - Restricting MSE-optimal integer lattice scales to 64-element local bubbles restores per-layer `EncCos > 0.994` without clipping outliers.
4. **Empirical Incompressibility Boundary (`PlanarCrossing/Defs.lean` `Seed.Claim`):**
   - Pure low-rank factorization (`Baseline_SVD_Only`) collapses completely (`Top-1 = 0%`).
   - A 4-leg Kronecker crossing cut `(6,64) × (6,64)` outperformed standard SVD by `+36%` on `encoder.blocks.0.attn.out.weight`, whereas MLP layers behave like incompressible crossing tensors that genuinely require packed lattice residuals.

---

## `.glnc` Container Format

Each `.glnc` file is a single 64-byte-aligned binary containing:
- 64-byte header (`GLNC` magic, version, Whisper dimensions, offsets to mel filters and vocabulary)
- 128-byte tensor directory entries (`KIND_FP16_RAW`, `KIND_SINUSOID`, `KIND_HN_HEAD_ONLY`, `KIND_PACKED_BLAT`, `KIND_PACKED_HN_SPLIT`)
- **Per-64-element-bubble byte-aligned packed residuals** (zero cross-bubble bit shifting in SIMD kernels):
  - `SCH_TRIT5` (`qmax <= 1`): 13 bytes / 64 weights (`1.625 bpp`, 5 base-3 trits per byte via 256-entry LUT)
  - `SCH_QUINT3` (`qmax <= 2`): 22 bytes / 64 weights (`2.750 bpp`, 3 base-5 quints per byte via 125-entry LUT)
  - `SCH_BIT3` (`qmax <= 3`): 24 bytes / 64 weights (`3.000 bpp`)
  - `SCH_BIT4` (`qmax <= 7`): 32 bytes / 64 weights (`4.000 bpp`)
  - `SCH_BIT5` (`qmax <= 15`): 40 bytes / 64 weights (`5.000 bpp`)
- Embedded `80 × 201` OpenAI Mel filterbank + 51,865-token multilingual BPE byte table (~0.60 MB total).

---

## Build from Source & Reproduce Compression

### Compile the Pure-C AVX2 Runtime

**Windows (MSVC):**
```bat
build.bat
```

**Linux / macOS (x86-64 with AVX2 + FMA + F16C):**
```bash
make
```

### Reproduce `.glnc` Models from OpenAI `tiny.pt` (Pure NumPy, No PyTorch)

```bash
pip install numpy

# 1. Download official OpenAI Whisper tiny.pt, mel_filters.npz, multilingual.tiktoken (SHA-256 verified)
python scripts/download_assets.py

# 2. Build the data-free GLN_Universal_HQ.glnc (22.14 MB, takes ~20-40s on CPU)
python scripts/compress_gln.py --mode universal-hq

# Optional: build uncalibrated 4-bit baseline or lossless FP16 .glnc for speed/accuracy comparisons
python scripts/compress_gln.py --mode q4-baseline
python scripts/compress_gln.py --mode fp16

# Optional: build calibrated 5x / 5.5x models using your own folder of 16 kHz mono WAV files
python scripts/compress_gln.py --mode calibrated-13mb --calib-dir /path/to/16k_wavs --calib-lang en
python scripts/compress_gln.py --mode calibrated-11mb --calib-dir /path/to/16k_wavs --calib-lang en
```

---

## Caveats & Limitations

- **Use `GLN_Universal_HQ.glnc` for general speech:** `Calib_GLN_13MB.glnc` and `Calib_GLN_11MB.glnc` were calibrated on 16 narrow-domain TTS utterances (Russian + English). While shrinkage damping preserves multilingual reach, data-free `GLN_Universal_HQ.glnc` is significantly more robust on live microphones, background noise, and diverse accents.
- **CPU ISA requirement:** `gln_whisper.c` currently requires an x86-64 CPU with **AVX2, FMA, and F16C** (Intel Haswell 2013+ / AMD Excavator 2015+). ARM NEON and scalar fallbacks are not yet implemented.
- **Decoding scope:** Single 30-second Whisper window with greedy decoding (no beam search or timestamp segmentation yet; default `--max-tokens 128`, up to 216).
- **WAV input format (CLI):** The C CLI expects 16 kHz, 16-bit PCM mono WAV files. The browser Web UI (`web/web_app.py`) handles resampling any microphone recording or audio format automatically.

---

## Repository Layout

```text
gln-whisper-c/
├── gln_whisper.c              # Standalone pure-C AVX2/FMA/F16C runtime + mel + BPE + thread pool
├── build.bat                  # Windows MSVC build script
├── Makefile                   # Linux/macOS GCC/Clang build
├── scripts/
│   ├── download_assets.py     # SHA-256 verified downloader for OpenAI Whisper tiny.pt & assets
│   ├── whisper_numpy.py       # Zero-PyTorch pure-NumPy Whisper-tiny reference implementation
│   └── compress_gln.py        # Unified GLN compressor & .glnc binary exporter
├── web/
│   ├── web_app.py             # Local HTTP server managing persistent warm `--serve` workers
│   └── index.html             # Browser microphone & audio-upload comparison UI
├── benchmarks/                # Raw JSON evaluation logs from 87-clip strict holdout runs
├── LICENSE                    # MIT License
└── NOTICE                     # Third-party attribution (OpenAI Whisper & constantterm/gln)
```

---

## License & Attribution

Code in this repository is licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party attributions to OpenAI Whisper (MIT) and mathematical inspiration from [`constantterm/gln`](https://github.com/constantterm/gln).
