"""Verify the exact data snapshots used by independent Colab experiments."""
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys


def main():
    source = Path(sys.argv[1])
    expected = json.loads(source.read_text())
    actual = {}
    for name in expected:
        with Path(name).open("rb") as f:
            actual[name] = file_digest(f,"sha256").hexdigest()
    bad = [name for name in actual if actual[name]!=expected[name]]
    if bad:
        raise ValueError(f"Data snapshot mismatch: {bad}")
    packages = ("numpy","pandas","pyarrow","scikit-learn","scipy","torch","transformers")
    result = {"python":platform.python_version(),"packages":{p:version(p) for p in packages},
              "verified":actual}
    Path("/content/independent-provenance.json").write_text(json.dumps(result,indent=2))
    print("NTO_PROVENANCE",json.dumps(result),flush=True)


if __name__=="__main__":
    main()
