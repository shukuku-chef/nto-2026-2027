"""Calculate frozen-feature stacking for a separate backbone without importing RuBERT weights."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import tempfile

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('encoder')
p.add_argument('--nli',help='Frozen logits from this same initial backbone')
args=p.parse_args();name=args.encoder
with tempfile.TemporaryDirectory(prefix='frozen-stack-',dir=root) as tmp:
    work=Path(tmp)
    (work/'data').symlink_to(root/'data',target_is_directory=True)
    for s in ['semantic.py','meta.py','sibling.py','edits.py','relation.py']:
        shutil.copy2(root/s,work/s)
    for s in ['relation-scores.npz',name+'-probs.npz',name+'-mix-tree-probs.npz']:
        (work/s).symlink_to(root/s)
    (work/'nli.npy').symlink_to(root/(args.nli or name+'-nli.npy'))
    subprocess.run([sys.executable,'semantic.py'],cwd=work,check=True)
    subprocess.run([sys.executable,'meta.py','--encoder',name,'--tree',name+'-mix','--frozen'],cwd=work,check=True)
    for suffix in ['.csv','-probs.npz']:
        s=name+'-mix-meta-frozen'+suffix
        shutil.copy2(work/s,root/s)
