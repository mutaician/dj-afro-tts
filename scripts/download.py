"""Download audio only for every row of sources.csv -> data/raw/<id>.flac (mono, 44.1 kHz). Skips files already present."""
import csv, json, subprocess
from pathlib import Path

RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)
for row in csv.DictReader(open("sources.csv")):
    out = RAW / f"{row['id']}.flac"
    if out.exists():
        continue
    tmp = RAW / f"{row['id']}.tmp"
    subprocess.run(["yt-dlp", "--no-update", "-q", "-f", "bestaudio", "-o", f"{tmp}.%(ext)s",
                    "--write-info-json", f"https://www.youtube.com/watch?v={row['id']}"], check=True)
    src = next(p for p in RAW.glob(f"{row['id']}.tmp.*") if not p.name.endswith(".json"))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "44100", str(out)], check=True)
    src.unlink()
    info = json.load(open(f"{tmp}.info.json"))
    Path(f"{tmp}.info.json").unlink()
    json.dump({k: info.get(k) for k in ("id", "title", "channel", "uploader", "upload_date", "duration")},
              open(RAW / f"{row['id']}.json", "w"), indent=1)
    print("ok", row["id"], info.get("duration"), info.get("title"))
