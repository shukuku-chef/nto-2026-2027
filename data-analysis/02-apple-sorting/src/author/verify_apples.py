"""Repeat the frozen apple-model comparison on new fold assignments."""
import json
import tempfile
from pathlib import Path
import solve

if __name__ == "__main__":
    output = solve.OUT
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        solve.OUT = Path(tmp)
        for seed in (27182, 16180):
            solve.SEED = seed
            result = solve.apples()
            rows.append({"seed": seed, "experiments": result["experiments"]})
    (output / "task2_repeat.json").write_text(json.dumps(rows, indent=2))
    print([(r["seed"], [(m["model"], round(m["cold_auc"], 6)) for m in r["experiments"]]) for r in rows])
