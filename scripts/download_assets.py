"""
Download OpenAI Whisper-tiny weights (`tiny.pt`) and tokenizer/mel assets
directly from OpenAI's official release endpoints with SHA-256 verification.
Zero PyTorch or external dependencies required.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ASSETS = [
    (
        "models",
        "tiny.pt",
        "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt",
        "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    ),
    (
        "assets",
        "mel_filters.npz",
        "https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz",
        "7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c",
    ),
    (
        "assets",
        "multilingual.tiktoken",
        "https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken",
        "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path, expected_sha256: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        got = sha256_file(dst)
        if got == expected_sha256:
            print(f"[ok] {dst} already exists (SHA-256 verified)")
            return
        print(f"[warn] {dst} checksum mismatch ({got[:12]}...), re-downloading...")

    print(f"[dl] {url} -> {dst}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100.0, 100.0 * block_num * block_size / total_size)
            mb = min(total_size, block_num * block_size) / 1e6
            tot_mb = total_size / 1e6
            sys.stdout.write(f"\r     {mb:5.1f} / {tot_mb:5.1f} MB ({pct:5.1f}%)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=_progress)
    print()

    got = sha256_file(tmp)
    if got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {dst.name}: expected {expected_sha256}, got {got}"
        )
    tmp.replace(dst)
    print(f"[ok] {dst} verified ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Download Whisper-tiny model and assets.")
    ap.add_argument("--models-dir", type=Path, default=repo_root / "models")
    ap.add_argument("--assets-dir", type=Path, default=repo_root / "assets")
    args = ap.parse_args()

    dirs = {"models": args.models_dir, "assets": args.assets_dir}
    for bucket, name, url, digest in ASSETS:
        download_file(url, dirs[bucket] / name, digest)
    print("\nAll OpenAI Whisper-tiny assets ready.")


if __name__ == "__main__":
    main()
