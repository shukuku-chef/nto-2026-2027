"""Answer a new questions CSV with the independently validated archive reader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def encode_questions(texts, weights):
    import onnxruntime as ort
    import sentencepiece as sp
    processor = sp.SentencePieceProcessor(model_file=str(weights/'sentencepiece.bpe.model'))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(weights/'model_qint8_avx512_vnni.onnx'), opts, providers=['CPUExecutionProvider'])
    seq = processor.encode([('query: '+s)[:1700] for s in texts], num_threads=2)
    tokens = [[0]+[v+1 if v else 3 for v in x[:126]]+[2] for x in seq]
    vectors = np.empty((len(tokens),384),dtype='f')
    order = np.argsort([len(x) for x in tokens],kind='stable')
    for start in range(0,len(order),32):
        ix = order[start:start+32]
        ids = np.ones((len(ix),max(len(tokens[i]) for i in ix)),dtype='int64')
        for k,i in enumerate(ix): ids[k,:len(tokens[i])] = tokens[i]
        mask = (ids!=1).astype('int64')
        batch = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        states = model.run(None,{p.name:batch[p.name] for p in model.get_inputs()})[0]
        v = (states*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        vectors[ix] = v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-12)
    return vectors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('questions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path, default=root/'data')
    parser.add_argument('--encoder', type=Path, default=root.parent/'weights')
    parser.add_argument('--gguf', type=Path, default=root/'gguf'/'Qwen3.5-4B-UD-IQ2_M.gguf')
    parser.add_argument('--server', default='llama-server')
    parser.add_argument('--socket', help='Use an already running local llama.cpp server.')
    parser.add_argument('--local-index', action='store_true', help='Reuse this workspace’s verified train and corpus vectors.')
    args = parser.parse_args()
    args.output = args.output.resolve()
    data = args.data.resolve()
    questions = pd.read_csv(args.questions, dtype=str, keep_default_na=False)
    required = ['qid','question','asked_at','answer_format','unit','options']
    questions = questions[required]
    if not questions.qid.is_unique or questions.qid.eq('').any():
        raise ValueError('Each question needs a unique nonempty qid.')
    # Use internal IDs to keep arbitrary caller-supplied IDs separate from the training IDs.
    caller_ids = questions.qid.tolist()
    train_ids = set(pd.read_csv(data/'train.csv', usecols=['qid'], dtype=str).qid)
    prefix = 'new-'
    while any(id.startswith(prefix) for id in train_ids):
        prefix += 'q-'
    questions['qid'] = [prefix + str(i) for i in range(len(questions))]
    corpus_dates = pd.read_parquet(data/'corpus.parquet', columns=['date'])
    too_early = pd.to_datetime(questions.asked_at) < pd.Timestamp(corpus_dates.date.min())
    result = pd.DataFrame({'qid':questions.qid, 'answer':'no_info', 'evidence':''}).set_index('qid')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix='.nto2b-',dir=args.output.parent) as tmp:
        base = Path(tmp)
        stage = base/'reader'
        inputs = base/'data'
        inputs.mkdir()
        stage.mkdir()
        (stage/'data').symlink_to(inputs)
        for name in ['train.csv','train_groups.csv','corpus.parquet','score.py','submission.py']:
            (inputs/name).symlink_to(data/name)
        for name in ['timeline','matched_retrieval','quantities','number_words','compare','strict','reader4','local_gguf','strict_score']:
            shutil.copyfile(root/(name+'.py'), stage/(name+'.py'))
        remaining = questions.loc[~too_early]
        remaining.to_csv(inputs/'test.csv',index=False)
        def run(script,*args):
            subprocess.run([sys.executable,str(script),*args],cwd=stage,env=env,check=True)
        if len(remaining):
            (base/'weights').symlink_to(args.encoder.resolve())
            if args.local_index:
                manifest=json.loads((root/'index-cache.json').read_text())
                for path,key in [(data/'train.csv','train'),(data/'corpus.parquet','corpus'),
                                 (args.encoder/'model_qint8_avx512_vnni.onnx','encoder'),
                                 (args.encoder/'sentencepiece.bpe.model','tokenizer'),(root.parent/'e5-vectors.npy','vectors')]:
                    if digest(path)!=manifest[key]:
                        raise ValueError(f'Index mismatch for {path.name}')
                original=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
                n=len(train_ids)
                vectors=np.lib.format.open_memmap(base/'e5-vectors.npy','w+',dtype='f',shape=(n+len(remaining)+len(corpus_dates),original.shape[1]))
                vectors[:n]=original[:n]
                vectors[n:n+len(remaining)]=encode_questions(remaining.question.tolist(),args.encoder)
                vectors[n+len(remaining):]=original[-len(corpus_dates):]
                del vectors
            else:
                shutil.copyfile(root.parent/'dense.py',base/'dense.py')
                run(base/'dense.py','tokenize','--threads','2')
                run(base/'dense.py','encode','--threads','2')
            run(stage/'timeline.py','--features-only')
            run(stage/'strict.py','--test-only')
            server=None
            socket_dir=None if args.socket else tempfile.TemporaryDirectory(prefix='nto2b-sock-')
            sock=args.socket or str(Path(socket_dir.name)/'llama.sock')
            try:
                if not args.socket:
                    server=subprocess.Popen([args.server,'-m',str(args.gguf.resolve()),'--host',sock,'--offline',
                         '--no-webui','--cache-ram','0','--ctx-checkpoints','0','--no-cache-idle-slots',
                         '--no-cache-prompt','-ngl','99','-np','2','-c','12288','-t','2','-b','256',
                         '-ub','128','-fa','on','--reasoning-budget','96'],env=env)
                    for _ in range(180):
                        if server.poll() is not None:raise RuntimeError('llama-server stopped during startup')
                        if subprocess.run(['curl','-sf','--unix-socket',sock,'http://localhost/health'],
                                          stdout=subprocess.DEVNULL).returncode==0:break
                        time.sleep(1)
                    else:raise TimeoutError('llama-server failed to start')
                run(stage/'reader4.py','--socket',sock,'--mode','strict','--test-only')
                run(stage/'strict_score.py','--test-only')
            finally:
                if server is not None:
                    server.terminate()
                    server.wait()
                if socket_dir is not None:
                    socket_dir.cleanup()
            pred=pd.read_csv(stage/'strict-end-to-end.csv',dtype=str,keep_default_na=False).set_index('qid')
            assert len(pred)==len(remaining) and pred.index.equals(pd.Index(remaining.qid))
            result.loc[pred.index,['answer','evidence']]=pred[['answer','evidence']]
        result.index=pd.Index(caller_ids,name='qid')
        path=base/'prediction.csv'
        result.to_csv(path)
        run(inputs/'submission.py', str(path),'--questions',str(args.questions.resolve()),'--corpus',str(data/'corpus.parquet'))
        args.output.parent.mkdir(exist_ok=True,parents=True)
        path.replace(args.output)

if __name__=='__main__':
    main()
