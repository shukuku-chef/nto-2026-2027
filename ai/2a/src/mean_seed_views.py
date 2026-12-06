"""Average two independently fitted verifiers in their shared output class order."""
from pathlib import Path
import argparse
import numpy as np

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('first',type=Path)
p.add_argument('second',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
with np.load(a.first) as x,np.load(a.second) as z:
    values={}
    for k,n in [('train',6118),('test',2634)]:
        left,right=x[k],z[k]
        assert left.shape==right.shape==(n,3)
        for matrix in [left,right]:
            assert np.isfinite(matrix).all() and matrix.min()>=0 and np.allclose(matrix.sum(1),1,atol=.002)
        values[k]=(left+right)/2
np.savez(a.output,**values)
