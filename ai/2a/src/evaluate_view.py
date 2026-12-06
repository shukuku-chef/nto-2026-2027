"""Reconstruct and compare a neural view's calibrated post-level predictions."""
import argparse
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('encoder')
parser.add_argument('--frozen',action='store_true',help='Include the frozen RuBERT features only for a RuBERT-based package.')
parser.add_argument('--baseline',default='bertmix-meta-frozen')
args=parser.parse_args()
name=args.encoder+'-mix'
candidate=name+('-meta-frozen' if args.frozen else '-meta')
steps=[['blend_bert.py','--encoder',args.encoder,'--output',name],['decode.py','--model',name],
       ['meta.py','--encoder',args.encoder,'--tree',name]+(['--frozen'] if args.frozen else []),
       ['compare.py',args.baseline,candidate]]
with (root/(args.encoder+'-evaluation.log')).open('w') as log:
    for step in steps:
        log.write(' '.join(step)+'\n');log.flush()
        subprocess.run([sys.executable,'-u',*step],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
print((root/(args.encoder+'-evaluation.log')).read_text(),end='')
