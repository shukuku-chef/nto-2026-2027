"""Preserve a small result in notebook output after cloud runtime storage expires."""
import argparse
import base64
from hashlib import sha256
import inspect
from pathlib import Path
import re


def publish_artifact(path):
    raw = Path(path).read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    size = 768
    name = Path(path).name
    digest = sha256(raw).hexdigest()
    print(f"NTO_ARTIFACT_BEGIN {name} {len(encoded)} {digest}", flush=True)
    for i in range(0, len(encoded), size):
        print(f"NTO_ARTIFACT_ROW {name} {i // size} {encoded[i:i+size]}", flush=True)
    print(f"NTO_ARTIFACT_END {name}", flush=True)


def extract_artifact(transcript, destination):
    name = re.escape(destination.name)
    start = re.search(rf"NTO_ARTIFACT_BEGIN {name} (\d+) ([0-9a-f]{{64}})", transcript)
    if not start or not re.search(rf"NTO_ARTIFACT_END {name}(?![.\w])", transcript):
        raise ValueError(f"Incomplete transcript for {destination.name}")
    rows = re.findall(rf"NTO_ARTIFACT_ROW {name} (\d+) ([A-Za-z0-9+/=]+)", transcript)
    rows = dict((int(i), text) for i, text in rows)
    encoded = "".join(rows[i] for i in range(len(rows)))
    payload = base64.b64decode(encoded, validate=True)
    if len(encoded) != int(start[1]) or sha256(payload).hexdigest() != start[2]:
        raise ValueError(f"Integrity verification failed for {destination.name}")
    destination.write_bytes(payload)


def persisted_cell(source, artifacts):
    function = inspect.getsource(publish_artifact)
    return (source.rstrip() + "\n\nimport base64\n\n" + function
            + f"\nfor artifact in {tuple(artifacts)!r}:\n"
            + "    result = Path('/content') / artifact\n"
            + "    if result.is_file():\n"
            + "        publish_artifact(result)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    extract_artifact(options.transcript.read_text(), options.output)
