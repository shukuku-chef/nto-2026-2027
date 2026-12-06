#!/bin/bash
set -eu
py=/home/ig/shukuku-lm/.venv/bin/python
mkdir -p deploy/components
"$py" onnx_difference.py pack ../weights/model_qint8_avx512_vnni.onnx ../e5-fp16/model.safetensors deploy/components/e5.onnx.diff
"$py" onnx_difference.py unpack deploy/components/e5.onnx.diff ../e5-fp16/model.safetensors deploy/components/checked.onnx
cmp ../weights/model_qint8_avx512_vnni.onnx deploy/components/checked.onnx
"$py" - <<'PY'
import os,zlib
from pathlib import Path
p=Path('deploy/components/e5.onnx.diff')
print('compressed bytes',len(zlib.compress(p.read_bytes(),6)))
Path('deploy/components/checked.onnx').unlink()
PY
