"""Vocal separation: data/raw/<id>.flac -> data/vocals/<id>.flac (mono 44.1 kHz) with Demucs htdemucs_ft.
Usage: uv run python scripts/separate.py [ID ...] [--start S --dur D]   (excerpt mode writes data/vocals/<id>_<S>.flac)
Accompaniment stem is discarded to save disk. Runs on GPU with 7 s segments so it fits in 8 GB."""
import argparse, shutil, subprocess, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="*")
ap.add_argument("--start", type=float); ap.add_argument("--dur", type=float)
ap.add_argument("--model", default="htdemucs_ft")
a = ap.parse_args()
CHUNK = 600   # seconds per Demucs call (RAM bound)
RAW, OUT = Path("data/raw"), Path("data/vocals"); OUT.mkdir(parents=True, exist_ok=True)
ids = a.ids or [p.stem for p in sorted(RAW.glob("*.flac"))]
for i in ids:
    tag = f"{i}_{int(a.start)}" if a.start is not None else i
    out = OUT / f"{tag}.flac"
    if out.exists():
        print("skip", tag); continue
    with tempfile.TemporaryDirectory(dir="data") as td:
        src = RAW / f"{i}.flac"
        if a.start is not None:
            src2 = Path(td) / f"{tag}.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(a.start), "-t", str(a.dur), "-i", str(src), str(src2)], check=True)
            src = src2
        # Demucs keeps every stem of the whole input in RAM (~10 GB for a 2 h film -> OOM-killed the session once),
        # so long inputs are cut into CHUNK-s pieces, separated one by one and joined back.
        parts = Path(td) / "parts"; parts.mkdir()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(src), "-f", "segment", "-segment_time", str(CHUNK),
                        "-c:a", "pcm_s16le", str(parts / "p%03d.wav")], check=True)
        vocs = []
        for p in sorted(parts.glob("p*.wav")):
            subprocess.run([sys.executable, "-m", "demucs", "-n", a.model, "--two-stems", "vocals", "--segment", "7",
                            "-o", td, "--filename", "{track}_{stem}.{ext}", str(p)], check=True)
            v = next(Path(td).rglob(f"{p.stem}_vocals.wav")); m = parts / f"{p.stem}_v.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(v), "-ac", "1", str(m)], check=True)
            v.unlink(); p.unlink(); vocs.append(m)
        (Path(td) / "list.txt").write_text("".join(f"file '{v}'\n" for v in vocs))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(Path(td) / "list.txt"), str(out)], check=True)
    print("ok", tag)
