"""Find stretches of damaged source audio (digital dropouts: 20-500 ms of exact silence inside sound) and exclude
every clip that overlaps one.  uv run python scripts/find_damage.py  -> data/clips/excluded.json {clip id: reason}
A stretch = >= 5 dropouts with < 90 s between neighbours, padded 5 s each side. Isolated single dropouts are normal
film silences and are ignored. Checked by ear on r-F8biJW9T0 54:00-59:30 (edges clean, middle glitchy).
Other scripts read excluded.json (make_correct, ft_tdt, later the TTS set)."""
import json
from pathlib import Path
import numpy as np, soundfile as sf

MAN = [json.loads(l) for l in open("data/clips/manifest.jsonl")]
EX = Path("data/clips/excluded.json"); ex = json.loads(EX.read_text()) if EX.exists() else {}
ex = {k: v for k, v in ex.items() if not v.startswith("damaged source")}   # recompute this reason, keep others
for film in sorted({m["film"] for m in MAN}):
    x, sr = sf.read(f"data/raw/{film}.flac", dtype="float32"); x = np.abs(x.mean(1) if x.ndim > 1 else x)
    h = int(0.005 * sr); n = len(x) // h
    q = x[:n * h].reshape(n, h).max(1) < 1e-4
    d = np.diff(np.r_[0, q.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    t = sorted(s * h / sr for s, e in zip(st, en) if 4 <= e - s <= 100)
    groups, cur = [], []
    for v in t:
        if cur and v - cur[-1] > 90: groups.append(cur); cur = []
        cur.append(v)
    if cur: groups.append(cur)
    spans = [(g[0] - 5, g[-1] + 5) for g in groups if len(g) >= 5]
    for a, b in spans:
        hit = [m for m in MAN if m["film"] == film and m["end"] > a and m["start"] < b]
        for m in hit: ex[m["id"]] = f"damaged source audio {a/60:.1f}-{b/60:.1f} min"
        print(f"{film}: damaged {int(a//60)}:{a%60:04.1f}-{int(b//60)}:{b%60:04.1f}  -> {len(hit)} clips, {sum(m['dur'] for m in hit)/60:.1f} min")
EX.write_text(json.dumps(ex, indent=1))
keep = [m for m in MAN if m["id"] not in ex]
print(f"excluded {len(ex)} clips; usable {len(keep)} clips, {sum(m['dur'] for m in keep)/3600:.2f} h")
