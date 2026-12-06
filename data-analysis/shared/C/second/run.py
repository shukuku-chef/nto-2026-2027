from pathlib import Path
import os,subprocess,sys
D=Path(__file__).resolve().parent
env=os.environ.copy()
env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(D/'tmp'))
(D/'tmp').mkdir(exist_ok=True)
def run(*args):
    subprocess.run([sys.executable,*args],cwd=D,env=env,check=True)
if __name__=='__main__':
    run('experiment.py','random')
    run('experiment.py','future')
    run('anchor.py')
    run('assess.py')
    run('report.py')
