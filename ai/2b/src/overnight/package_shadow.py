from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile,json
import numpy as np
root=Path(__file__).resolve().parent
base=root.parent
with TemporaryDirectory(dir=root/'kaggle/shadow-input') as tmp:
    path=Path(tmp)
    vec=np.load(base/'e5-vectors.npy',mmap_mode='r')
    train=np.lib.format.open_memmap(path/'archive-vectors.npy','w+',shape=(len(vec)-400,vec.shape[1]),dtype='f')
    train[:800]=vec[:800]
    train[800:]=vec[1200:]
    del train
    np.save(path/'late-docs.npy',np.load(base/'retrieval-candidates.npz')['idx'][:800])
    np.save(path/'late-on-train.npy',np.load(base/'late-features.npy')[:800])
    (path/'shadow-recipe.json').write_text(json.dumps({'outer_fold':0,'seed':42,'training_rows':800}))
    with zipfile.ZipFile(root/'kaggle/shadow-input/shadow.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in path.iterdir():z.write(p,p.name)
        for p in (base/'e5-fp16').iterdir():z.write(p,'e5-fp16/'+p.name)
        for directory,names in [(base,'hybrid arithmetic late_rank evidence_mix gpu_index cross dense_tune'),(root,'compare fewshot choice_reader choose_rank quantities grounded_numbers clauses timeline support select_answers number_words')]:
            for n in names.split():z.write(directory/(n+'.py'),'code/'+n+'.py')
