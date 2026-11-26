"""Is this film narrated by the real DJ Afro? Compares ECAPA windows of a vocals excerpt to his pilot reference voice.

  uv run python scripts/verify_voice.py data/emb/<tag>.npz ...    (prints share of speech windows that sound like him)
Reference = mean of data/clips/<pilot>/ref.npy for the 3 hand-verified pilot films (they agree at 0.90+).
Real DJ Afro films score 65-84%; rejected look-alikes scored 26-48% (2 of them by ear) -> pass line 60%.
"""
import sys
import numpy as np

PILOTS = ["Wq3dtwr5cwI", "B3e5N13GkSo", "r-F8biJW9T0"]
ref = np.mean([np.load(f"data/clips/{p}/ref.npy") for p in PILOTS], 0); ref /= np.linalg.norm(ref)
for p in sys.argv[1:]:
    E = np.load(p)["emb"]; E = E / np.linalg.norm(E, axis=1, keepdims=True)
    s = E @ ref
    print(f"{p}: windows {len(s)}, like him (sim>0.5) {np.mean(s > 0.5):.0%}, median sim {np.median(s):.2f}")
