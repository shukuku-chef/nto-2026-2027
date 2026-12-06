"""Reproduce the trained 2B ensemble on a new question file using the unpacked bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument('questions',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--data',required=True,type=Path)
parser.add_argument('--server',default=shutil.which('llama-server'),help='Path to llama-server for a native 4B bundle.')
parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--rank-docs',action='store_true',help='Use pairwise ranking of the supporting posts.')
parser.add_argument('--view-evidence',action='store_true',help='Rank evidence from all requested readings.')
parser.add_argument('--metric-weights',action='store_true',help='Weight evidence training by the official item payoff.')
parser.add_argument('--language',action='store_true',help='Add a text classifier for status and answer options.')
parser.add_argument('--judge',action='store_true',help='Use the trained multiple-choice reader.')
parser.add_argument('--expressions',action='store_true',help='Rank individual arithmetic explanations as another answer source.')
parser.add_argument('--reading',default=0,type=int,choices=(0,1,2),help='Select a single ordering of the source posts.')
parser.add_argument('--views',default=0,type=int,choices=(0,1,2),help='Combine the original reading with additional orderings.')
args=parser.parse_args()
if args.views and (not args.rank_docs or args.reading):parser.error('--views requires --rank-docs and --reading 0')
if args.metric_weights and not args.view_evidence:parser.error('--metric-weights requires --view-evidence')
if args.view_evidence and not args.views:parser.error('--view-evidence requires --views')
bundle=args.bundle.resolve()
compact=(bundle/'restricted').is_dir()
native=compact or (bundle/'native').is_dir()
official=args.data.resolve()
target=args.output.resolve()
target.parent.mkdir(parents=True,exist_ok=True)
q=pd.read_csv(args.questions,dtype=str,keep_default_na=False)
q=q[['qid','question','asked_at','answer_format','unit','options']].copy()
if not q.qid.is_unique or q.qid.eq('').any():raise ValueError('qid must be unique and nonempty')
original=q.qid.tolist()
train=pd.read_csv(official/'train.csv',dtype=str,keep_default_na=False).set_index('qid')
prefix='inference-'
while train.index.str.startswith(prefix).any():prefix+='q-'
q.qid=[prefix+str(k) for k in range(len(q))]
dates=pd.read_parquet(official/'corpus.parquet',columns=['date'])
active=q[pd.to_datetime(q.asked_at)>=pd.Timestamp(dates.date.min())]
result=q[['qid']].assign(answer='no_info',evidence='').set_index('qid')
env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
         TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='42')
with tempfile.TemporaryDirectory(prefix='.nto-ensemble-',dir=target.parent) as tmp:
    work=Path(tmp)
    base=work/'reference/2b'
    gpu=work/'reference/cloud-kaggle/2b'
    stage=base/'overnight'
    colab=base/'colab'
    data=base/'data'
    for d in (stage,gpu,colab,data):d.mkdir(parents=True,exist_ok=True)
    for n in ('train.csv','train_groups.csv','corpus.parquet','score.py','submission.py'):
        (data/n).symlink_to(official/n)
    active.to_csv(data/'test.csv',index=False)
    active[['qid']].assign(answer='skip',evidence='').to_csv(data/'sample_submission.csv',index=False)
    (stage/'data').symlink_to(data)
    (gpu/'data').symlink_to(data)
    for d,n in [(base,'base'),(gpu,'base'),(stage,'overnight')]:
        for p in (bundle/'code'/n).glob('*.py'):shutil.copyfile(p,d/p.name)
    saved=bundle/'training'
    def restore():
        for p in saved.rglob('*-oof.csv'):shutil.copyfile(p,work/p.relative_to(saved))
    def run(folder,name,*args):
        print(name,flush=True)
        subprocess.run([sys.executable,'-u',str(folder/(name+'.py')),*map(str,args)],cwd=folder,env=env,check=True)
    if len(active):
        restore()
        if not native:
            for p in (stage,gpu,base):
                (p/'qwen-nf4').symlink_to(bundle/'qwen-nf4')
        encoder=bundle/'e5-fp16'
        if compact:
            encoder=work/'encoder'
            encoder.mkdir()
            for f in (bundle/'e5-fp16').iterdir():(encoder/f.name).symlink_to(f)
            run(stage,'sparse_encoder','unpack',bundle/'models/e5-sparse.safetensors',encoder/'model.safetensors')
        for p in (gpu,base):(p/'e5-fp16').symlink_to(encoder)
        (base/'weights').mkdir()
        (base/'weights/sentencepiece.bpe.model').symlink_to(bundle/'models/sentencepiece.bpe.model')
        run(stage,'onnx_difference','unpack',bundle/'models/e5.onnx.diff',encoder/'model.safetensors',
            base/'weights/model_qint8_avx512_vnni.onnx')
        if compact:
            run(stage,'sparse_encoder','onnx-unk',bundle/'models/e5-sparse.safetensors',base/'weights/model_qint8_avx512_vnni.onnx')
        run(gpu,'gpu_index')
        run(gpu,'hybrid')
        shutil.copyfile(gpu/'hybrid.csv',colab/'hybrid.csv')
        restore()
        retriever=bundle/'models/retriever'
        if native:
            if compact and (retriever/'dense-query-epoch3.safetensors.npz').exists():
                for epoch in (3,5,7):
                    filename=f'dense-query-epoch{epoch}.safetensors'
                    run(stage,'checkpoint_difference','unpack',retriever/(filename+'.npz'),encoder/'model.safetensors',gpu/filename)
            else:run(gpu,'dense_tune','--save-final-queries')
            (gpu/'dense-tuned-ranker.joblib').symlink_to(retriever/'dense-tuned-ranker.joblib')
            retriever=gpu
        run(stage,'dense_inference',gpu,retriever)
        shutil.copyfile(gpu/'dense.csv',gpu/'dense-tuned.csv')
        if native:
            run(stage,'checkpoint_difference','unpack',bundle/'models/cross-tuned.safetensors.npz',
                encoder/'model.safetensors',gpu/'cross-tuned.safetensors')
        else:(gpu/'cross-tuned.safetensors').symlink_to(bundle/'models/cross-tuned.safetensors')
        run(gpu,'cross','--inference')
        run(base,'dense','tokenize','--threads','2')
        run(base,'dense','encode','--threads','2')
        run(base,'hybrid')
        run(base,'late_features')
        run(base,'late_rank')
        restore()
        run(base,'arithmetic','--save-candidates','12')
        restore()
        run(base,'evidence_mix','--base',colab/'hybrid.csv','--new',gpu/'dense-tuned.csv',
            '--answers',base/'arithmetic.csv','--output',base/'arithmetic-dense.csv')
        restore()
        for name,extra in [('timeline',[]),('clauses',[]),('quantities',[]),('grounded_numbers',[]),
                           ('grounded_numbers',['--rich']),('program_rank',[])]:
            run(stage,name,*extra)
            restore()
        for n in ('grounded-ranks.json','witness-ranks.json'):
            fresh=json.loads((stage/n).read_text())
            fresh.update(json.loads((bundle/'training-json'/n).read_text()))
            (stage/n).write_text(json.dumps(fresh))
        run(stage,'support','grounded','grounded-support')
        restore()
        if compact:
            views=list(range(args.views+1)) if args.views else [args.reading]
            readers=['restricted4'+(f'-v{v}' if v else '') for v in views]
            if args.views and not (bundle/'training-confidence'/(readers[-1]+'.json')).exists():
                raise ValueError('This archive has no training features for the requested number of readings.')
            if 0 in views or 2 in views:run(stage,'restricted_answers',bundle,0)
            if args.rank_docs or 2 in views:
                run(stage,'proof_pairs')
                if (bundle/'models/proof-epoch-2.safetensors.npz').exists():
                    for epoch in (2,3):
                        fname=f'proof-epoch-{epoch}.safetensors'
                        run(stage,'checkpoint_difference','unpack',bundle/'models'/(fname+'.npz'),encoder/'model.safetensors',stage/fname)
                    run(stage,'proof_reader','--inference')
                else:run(stage,'proof_reader','--fit-final')
            if 2 in views:
                run(stage,'four_stack','--pairwise','restricted-first','restricted4')
                run(stage,'support','restricted-first','restricted-rank','--reader-evidence','restricted4','--rank-docs')
            if 1 in views:run(stage,'explanations')
            for v in views:
                if v:run(stage,'restricted_answers',bundle,v)
            if args.rank_docs:
                run(stage,'four_stack','--pairwise',*(['--confidence'] if args.views else []),'restricted-pair',*readers)
                run(stage,'support','restricted-pair','answers','--reader-evidence',readers[0],'--rank-docs',
                    *(['--metric-weights'] if args.metric_weights else []),
                    *(['--supporting-views',*readers[1:]] if args.view_evidence else []))
            else:shutil.copyfile(stage/(readers[0]+'.csv'),stage/'answers.csv')
        elif native:
            if not args.server:raise ValueError('Specify --server /path/to/llama-server')
            run(stage,'native_answers',bundle/'native/model.gguf',bundle/'native/adapter.gguf','--server',args.server)
        else:
            run(stage,'proof_pairs')
            for epoch in (2,3):
                n=f'proof-epoch-{epoch}.safetensors'
                (stage/n).symlink_to(bundle/'models'/n)
            run(stage,'proof_reader','--inference')
            for s in ('-oof.csv','.csv'):
                (stage/('hybrid'+s)).symlink_to(colab/('hybrid'+s))
                (stage/('dense'+s)).symlink_to(gpu/('dense-tuned'+s))
            (stage/'arithmetic-candidates.json').symlink_to(base/'arithmetic-candidates.json')
            for n in ('hybrid-choices.jsonl','fewshot.jsonl'):
                shutil.copyfile(bundle/'training-json'/n,stage/n)
            run(stage,'choice_reader','--batch','3')
            run(stage,'choose_rank','--retrieval-dir',stage,'--scores',stage/'hybrid-choices.jsonl')
            run(stage,'fewshot')
            (stage/'dense-adapter-4').symlink_to(bundle/'models/dense-adapter-4')
            shutil.copyfile(base/'adapt.py',stage/'adapt.py')
            run(stage,'adapt','--fold','4','--retrieval','dense')
            shutil.copyfile(stage/'dense-adapt-4.csv',stage/'adapt.csv')
            restore()
            readers=['option-reader','fewshot','adapt']
            if args.expressions:
                run(stage,'passage_index')
                run(stage,'expression_rank')
                restore()
                readers.append('expression')
            if args.judge:
                candidates=stage/'answer-candidates.json'
                if (bundle/'witness-reader.json').exists():
                    run(stage,'explanations')
                    run(stage,'make_witness_inputs',candidates)
                else:
                    run(stage,'make_judge_inputs',candidates)
                env.update(NTO_JUDGE_ROOT=str(stage),NTO_JUDGE_CANDIDATES=str(candidates))
                run(stage,'train_judge','4',bundle/'models/judge-adapter')
                shutil.copyfile(stage/'judge-fold-4.csv',stage/'judge.csv')
                readers.append('judge')
            if args.language:
                run(stage,'archive_language')
                readers.append('language')
            run(stage,'four_stack','--pairwise','choice',*readers)
            run(stage,'support','choice','answers','--reader-evidence','adapt',*(['--rank-docs'] if args.rank_docs else []))
        pred=pd.read_csv(stage/'answers.csv',dtype=str,keep_default_na=False).set_index('qid')
        assert pred.index.equals(pd.Index(active.qid))
        result.loc[pred.index]=pred
    result.index=pd.Index(original,name='qid')
    out=work/'answers.csv'
    result.to_csv(out)
    run(data,'submission',out,'--questions',args.questions.resolve(),'--corpus',official/'corpus.parquet')
    out.replace(target)
