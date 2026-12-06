"""Evaluate each finished verifier once on the same held-out posts."""
from pathlib import Path
from time import sleep, monotonic
import os
import subprocess
import sys
import numpy as np

root = Path(__file__).resolve().parent
work = root / 'compact-run'
queue = {
    'modern-tta': root/'strict-tta/modern-tta-probs.npz',
    'modern-seed-3542': root/'modern-seed-3542-probs.npz',
    'factorized': root/'paraphrase-candidate/factorized-probs.npz',
    'modern-paraphrase': root/'paraphrase-candidate/modern-paraphrase-probs.npz',
}
env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2',
           MKL_NUM_THREADS='2', PYTHONHASHSEED='42', PYTHONUNBUFFERED='1')
def evaluate(name, path, log):
    with np.load(path) as scores:
        for key, count in [('train',6118),('test',2634)]:
            a = scores[key]
            assert a.shape == (count,3) and np.isfinite(a).all()
            assert np.all(a>=0) and np.allclose(a.sum(1),1,atol=0.002)
    target = work / (name+'-probs.npz')
    if not target.exists():
        target.symlink_to(path)
    if target.resolve() != path.resolve():
        raise RuntimeError(f'Unexpected source for {target}')
    def run(*args):
        subprocess.run([sys.executable,*args], cwd=work, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    mix = name+'-mix'
    run('blend_bert.py','--encoder',name,'--output',mix)
    run('decode.py','--model',mix)
    run('backbone_frozen.py',name,'--nli','modern-nli.npy')
    if name == 'modern-paraphrase':
        # T5 is needed for training this model. Omit compact RuBERT to meet the size limit.
        branches = ['modern-mix-meta-frozen','consistent-mix-meta-frozen',mix+'-meta-frozen']
        encoders = ['modern','consistent',name]
    else:
        branches = ['compact-cf-modern',mix+'-meta-frozen','compact-align-modern','consistent-mix-meta-frozen']
        encoders = ['bert-cf',name,'align','consistent']
    run('proper_blend.py',*branches,'--output',name+'-fit')
    run('post_crf.py','--baseline',name+'-fit','--encoders',*encoders,'--output',name+'-final')
    run('compare.py','consistent-four-crf',name+'-final')
    run('compare.py','compact-modern-dual',name+'-final')
    run('../../validate.py','2a',name+'-final.csv')

if len(sys.argv)>1:
    if len(sys.argv)!=3:
        raise SystemExit('Expected candidate name and raw probabilities path')
    queue={sys.argv[1]: Path(sys.argv[2]).resolve(strict=True)}
until = monotonic()+4*3600
while queue and monotonic() < until:
    for name, path in list(queue.items()):
        if not path.is_file():
            continue
        with (work/(name+'-evaluation.log')).open('w', buffering=1) as log:
            try:
                evaluate(name, path, log)
            except Exception as exc:
                print('FAILED',repr(exc), file=log)
                print(name,repr(exc),flush=True)
            else:
                print('finished',name,flush=True)
        del queue[name]
    if queue:
        sleep(15)
