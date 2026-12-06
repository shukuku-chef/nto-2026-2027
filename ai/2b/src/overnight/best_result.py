"""Keep concurrent evaluation jobs from overwriting a better result."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil


def save_best(report, predictions, validation, *, supersedes=None):
    folder = Path(__file__).resolve().parent
    best = folder / "best-local.json"
    with (folder / ".best-local.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if best.exists():
            previous = json.loads(best.read_text())
            replacing = supersedes is not None and previous.get('stage') == supersedes
            if not replacing and previous['CV'] >= report['CV']:
                return
        report = dict(report, sha256=hashlib.sha256(predictions.read_bytes()).hexdigest())
        for source, name in [(predictions, "best-local.csv"), (validation, "best-local-oof.csv")]:
            tmp = folder / (name + ".tmp")
            shutil.copyfile(source, tmp)
            tmp.replace(folder / name)
        tmp = best.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(best)
