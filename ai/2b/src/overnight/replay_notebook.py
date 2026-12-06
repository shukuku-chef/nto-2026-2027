"""Run this local solution notebook with the current Python interpreter."""
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
namespace = {"__name__": "__main__"}
for cell in json.loads(path.read_text())["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), path.name, "exec"), namespace)
