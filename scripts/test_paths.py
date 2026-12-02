"""Deterministic check for the ASR companion path settings (no GPU / deps needed).

Run from the repo root:  python3 scripts/test_paths.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DEFAULT = "/home/mutaician/Codes/hf-sts-test/asr-models-test"
USES = [
    "tts_eval.py", "transcribe_all.py", "ft_tdt.py", "asr_hf.py", "asr_nemo.py",
    "asr_round3.sh", "ft_sweep.sh", "speed_test.sh",
]
checks = []


def ck(name, cond):
    checks.append((name, bool(cond)))


def py_root(env=None):
    code = "import sys; sys.path.insert(0, %r); from paths import ASR_ROOT; print(ASR_ROOT)" % str(SCRIPTS)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env).stdout.strip()


ck("Python default keeps original path", py_root() == DEFAULT)
env = {**os.environ, "ASR_MODELS_ROOT": "/tmp/custom-asr-root"}
ck("Python honours ASR_MODELS_ROOT", py_root(env) == "/tmp/custom-asr-root")

def sh_root(env=None):
    cmd = 'source "$1"; printf %s "$ASR_MODELS_ROOT"'
    return subprocess.run(["bash", "-c", cmd, "_", str(SCRIPTS / "paths.sh")],
                          capture_output=True, text=True, env=env).stdout.strip()

ck("Shell default keeps original path", sh_root() == DEFAULT)
env = {**os.environ, "ASR_MODELS_ROOT": "/tmp/custom-asr-root"}
ck("Shell honours ASR_MODELS_ROOT", sh_root(env) == "/tmp/custom-asr-root")

for f in USES:
    text = (SCRIPTS / f).read_text(encoding="utf-8")
    ck(f"{f}: no hard-coded path", DEFAULT not in text)

for f in USES:
    if f.endswith(".py"):
        r = subprocess.run([sys.executable, "-m", "py_compile", str(SCRIPTS / f)],
                           capture_output=True, text=True)
        ck(f"{f}: syntax OK", r.returncode == 0)
    else:
        r = subprocess.run(["bash", "-n", str(SCRIPTS / f)], capture_output=True, text=True)
        ck(f"{f}: syntax OK", r.returncode == 0)

for name, ok in checks:
    print(("PASS" if ok else "FAIL") + "  " + name)
returncode = 0 if all(ok for _, ok in checks) else 1
print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} checks passed")
sys.exit(returncode)
