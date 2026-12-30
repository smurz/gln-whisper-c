"""
Local Web UI server for the GLN Whisper-tiny Pure-C AVX2 engine.

Keeps persistent warm `gln_whisper --serve` worker processes per `.glnc` model
(lazy-loaded on first use, ~14-22 MB resident RAM) for ~220-340 ms live
microphone & audio file transcription directly in your browser.
"""
import argparse
import atexit
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

PREFERRED_ORDER = [
    "GLN_Universal_HQ",
    "Calib_GLN_13MB",
    "Calib_GLN_11MB",
    "Baseline_Uncalib_Q4",
    "FP16_Original",
]

VALID_LANGS = {"auto", "en", "ru", "de", "es", "fr", "zh", "ja", "ko", "pt", "tr", "pl", "it", "uk"}


class WarmCWorker:
    """Manages one persistent `gln_whisper <model.glnc> --serve` process."""

    def __init__(self, exe_path: Path, model_path: Path, model_name: str, threads: int):
        self.exe_path = exe_path
        self.model_path = model_path
        self.model_name = model_name
        self.threads = threads
        self.lock = threading.Lock()
        self.proc = None

    def _ensure_started(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        if not self.exe_path.exists():
            raise RuntimeError(f"Engine binary not found: {self.exe_path}")
        if not self.model_path.exists():
            raise RuntimeError(f"Model file not found: {self.model_path}")
        self.proc = subprocess.Popen(
            [str(self.exe_path), str(self.model_path), "--serve", "--threads", str(self.threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            err = self.proc.stderr.read()
            raise RuntimeError(f"Worker {self.model_name} failed: {ready} | {err}")

    def transcribe(self, wav_path: str, lang: str) -> dict:
        lang = lang if lang in VALID_LANGS else "auto"
        with self.lock:
            self._ensure_started()
            self.proc.stdin.write(f"{lang} {wav_path}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            if not line:
                self.proc = None
                raise RuntimeError(f"Worker {self.model_name} exited unexpectedly")
            res = json.loads(line)
            res["model"] = self.model_name
            return res

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass


def discover_models(models_dir: Path, repo_root: Path) -> list[dict]:
    found: dict[str, Path] = {}
    search_dirs = [models_dir]
    if models_dir.resolve() != repo_root.resolve():
        search_dirs.append(repo_root)
    for d in search_dirs:
        if d.exists():
            for p in sorted(d.glob("*.glnc")):
                found.setdefault(p.stem, p)

    ordered_names = [m for m in PREFERRED_ORDER if m in found] + sorted(
        m for m in found if m not in PREFERRED_ORDER
    )
    return [
        {
            "id": name,
            "file": found[name].name,
            "path": found[name],
            "size_mb": round(found[name].stat().st_size / 1e6, 2),
        }
        for name in ordered_names
    ]


def load_clips(speech_dir: Path | None) -> list[dict]:
    if speech_dir is None or not speech_dir.exists():
        return []
    manifest = speech_dir / "manifest.jsonl"
    if manifest.exists():
        rows = [
            json.loads(line)
            for line in manifest.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        test_rows = [r for r in rows if r.get("split", "test") == "test"]
        return test_rows[:24]
    return [
        {"wav": p.name, "text": p.stem, "lang": "en", "voice": "wav", "rate": 0}
        for p in sorted(speech_dir.glob("*.wav"))[:24]
    ]


def make_handler(html_path: Path, speech_dir: Path | None, models_meta: list[dict], workers: dict[str, WarmCWorker]):
    public_models = [{"id": m["id"], "file": m["file"], "size_mb": m["size_mb"]} for m in models_meta]
    clips_cache = load_clips(speech_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[web] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, obj, code=200):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                raw = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if p == "/api/models":
                self._send_json(public_models)
                return
            if p == "/api/clips":
                self._send_json(clips_cache)
                return
            if p.startswith("/api/audio/") and speech_dir is not None:
                name = Path(unquote(p[len("/api/audio/") :])).name
                wav_file = speech_dir / name
                if not wav_file.exists() or wav_file.suffix.lower() != ".wav":
                    self._send_json({"error": "not found"}, 404)
                    return
                raw = wav_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            parsed = urlparse(self.path)
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b""

            if parsed.path == "/api/transcribe":
                try:
                    if speech_dir is None:
                        self._send_json({"error": "No --speech-dir configured"}, 400)
                        return
                    req = json.loads(body.decode("utf-8"))
                    wav_name = Path(req["wav"]).name
                    wav_file = speech_dir / wav_name
                    if not wav_file.exists():
                        self._send_json({"error": f"WAV not found: {wav_name}"}, 404)
                        return
                    lang = req.get("lang", "auto")
                    models = [m for m in req.get("models", []) if m in workers]
                    if not models and public_models:
                        models = [public_models[0]["id"]]
                    results = [workers[m].transcribe(str(wav_file), lang) for m in models]
                    self._send_json({"results": results})
                except Exception as e:
                    self._send_json({"error": str(e)}, 500)
                return

            if parsed.path == "/api/transcribe_upload":
                try:
                    qs = parse_qs(parsed.query)
                    lang = qs.get("lang", ["auto"])[0]
                    models_raw = qs.get("models", [""])[0].split(",")
                    models = [m for m in models_raw if m in workers]
                    if not models and public_models:
                        models = [public_models[0]["id"]]
                    if not models:
                        self._send_json({"error": "No .glnc models found in --models-dir"}, 400)
                        return
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        tf.write(body)
                        tmp_path = Path(tf.name)
                    try:
                        results = [workers[m].transcribe(str(tmp_path), lang) for m in models]
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    self._send_json({"results": results})
                except Exception as e:
                    self._send_json({"error": str(e)}, 500)
                return

            self._send_json({"error": "not found"}, 404)

    return Handler


def detect_default_exe(repo_root: Path) -> Path:
    """Auto-discover local or prebuilt release binary for the current OS & CPU."""
    sys_name = sys.platform
    mach = platform.machine().lower()
    is_arm = ("arm" in mach) or ("aarch64" in mach)

    if sys_name == "win32":
        candidates = (
            ["gln_whisper.exe", "gln_whisper-windows-arm64.exe", "gln_whisper-portable.exe"]
            if is_arm
            else [
                "gln_whisper.exe",
                "gln_whisper-windows-x86_64-avx2.exe",
                "gln_whisper-windows-x86_64-portable.exe",
                "gln_whisper-portable.exe",
            ]
        )
    elif sys_name == "darwin":
        candidates = (
            ["gln_whisper", "gln_whisper-macos-arm64", "gln_whisper-macos-universal"]
            if is_arm
            else ["gln_whisper", "gln_whisper-macos-x86_64-avx2", "gln_whisper-macos-universal"]
        )
    else:
        if is_arm:
            candidates = ["gln_whisper", "gln_whisper-linux-arm64"]
        elif "riscv" in mach:
            candidates = ["gln_whisper", "gln_whisper-linux-riscv64"]
        else:
            candidates = ["gln_whisper", "gln_whisper-linux-x86_64-avx2", "gln_whisper-linux-x86_64-portable"]

    for name in candidates:
        p = repo_root / name
        if p.exists() and p.is_file():
            return p
    return repo_root / candidates[0]


def main():
    repo_root = Path(__file__).resolve().parent.parent
    default_exe = detect_default_exe(repo_root)

    ap = argparse.ArgumentParser(description="Local Web UI for GLN Whisper-tiny pure-C engine.")
    ap.add_argument("--models-dir", type=Path, default=repo_root / "models", help="Directory containing .glnc model files")
    ap.add_argument("--exe", type=Path, default=default_exe, help="Path to compiled gln_whisper binary")
    ap.add_argument("--speech-dir", type=Path, default=None, help="Optional directory of sample .wav clips")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args()

    print(f"Using engine binary: {args.exe}", flush=True)

    models_meta = discover_models(args.models_dir, repo_root)
    workers = {
        m["id"]: WarmCWorker(args.exe, m["path"], m["id"], threads=args.threads)
        for m in models_meta
    }
    atexit.register(lambda: [w.stop() for w in workers.values()])

    if not models_meta:
        print(
            f"[warn] No .glnc files found in {args.models_dir} or {repo_root}.\n"
            f"       Download prebuilt models from GitHub Releases or run `python scripts/compress_gln.py`.",
            flush=True,
        )
    else:
        print(f"Discovered {len(models_meta)} model(s): {[m['id'] for m in models_meta]}", flush=True)
        # Pre-warm the primary model so the first transcription is instant
        first = models_meta[0]["id"]
        if args.exe.exists():
            print(f"Pre-warming {first} C worker ({args.threads} threads)...", flush=True)
            workers[first]._ensure_started()

    html_path = Path(__file__).resolve().parent / "index.html"
    handler = make_handler(html_path, args.speech_dir, models_meta, workers)
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"GLN Whisper Web UI listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
