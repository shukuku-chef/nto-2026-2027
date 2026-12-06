"""Check a pinned, larger Qwen checkpoint on a small unlabeled holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import DecimalException
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from calculate import compute
from submission import valid_answer

RELEASE = 'b12738'
ASSETS = {
    'llama-b12738-bin-ubuntu-cuda-12.8-x64.tar.gz':
        'be91b6573aba9d0efe70886857a4b3080b89aca0ff3f9cf17888cbba3004223d',
    'cudart-llama-b12738-bin-ubuntu-cuda-12.8-x64.tar.gz':
        '73173d702e750ff912e184a47e918e8a77dd2576e312571b07574c4c583450d4',
}
REVISION = 'bc014a17be43adabd7066b7a86075ff935c6a4e2'
MODELS = {
    'q4': ('Qwen3.5-35B-A3B-Q4_K_M.gguf','3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375'),
    'q3': ('Qwen3.5-35B-A3B-Q3_K_M.gguf','5607c8fcc8b04ada7d1a1152b9a5b6c1e67e6768232c16f6b03d9719d5ab1b2d'),
}


def retrieve(url, path, digest):
    if not path.exists():
        temporary=path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fLsS','--retry','3','--retry-delay','3',
                        '--connect-timeout','20','-C','-','-o',str(temporary),url],check=True)
        temporary.replace(path)
    with path.open('rb') as f:
        got = hashlib.file_digest(f,'sha256').hexdigest()
    if got != digest:
        raise ValueError(f'Unexpected SHA-256 for {path.name}: {got}')
    print('Verified',path.name,'bytes',path.stat().st_size,flush=True)
    return path


def prepare(work,quantization):
    work.mkdir(parents=True,exist_ok=True)
    files = [(f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}',work/name,digest)
             for name,digest in ASSETS.items()]
    name,checksum=MODELS[quantization]
    model_path=work/name
    files.append((f'https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/{REVISION}/{name}',
                  model_path,checksum))
    with ThreadPoolExecutor(max_workers=3) as pool:
        retrieved = list(pool.map(lambda f:retrieve(*f),files))
    folder=work/'release'
    folder.mkdir(exist_ok=True)
    for path in retrieved[:2]:
        with tarfile.open(path) as tar:
            tar.extractall(folder,filter='data')
    binary=next(folder.rglob('llama-server'))
    libraries={str(p.parent) for p in folder.rglob('*.so*') if p.is_file()}
    return model_path,binary,':'.join(sorted(libraries))


def prompt(row,request_programs=False):
    system = (
        'Работаешь с архивом городских новостей. Ответь на дату вопроса только по этим публикациям. '
        'Проверь, относятся ли найденные посты к одному и тому же событию. '
        'Отличай дату публикации, дату события и объявленный срок. '
        'Посчитай разницу или выбери операнды. Готовый ответ должен быть одной строкой. '
        'Формат: ответ | номера подтверждающих постов через пробел. '
        'Число давай в запрошенной единице, а дату в формате ГГГГ-ММ-ДД. '
        'Для срока можно вместо числа написать days(A,B), months(A,B) или years(A,B). '
        'A и B могут быть датой ГГГГ-ММ-ДД или @номер для даты самого поста. '
        'Например, days(@2,@7) | 2 7. Также доступны sum(A,B), diff(A,B), ratio(A,B), increase(A,B). '
        'Если сведений нет, пиши no_info |. Если подходящее событие только обещано, пиши promised | номера.'
    )
    if request_programs and row['format']=='number':
        system+=' При вычислении выведи выражение с операндами, которые присутствуют в цитатах.'
    sources=[f"[{i}] {p['date']}. {p['text']}" for i,p in enumerate(row['posts'],1)]
    user='\n'.join([f"{row['date']}. {row['question']}",f"Единица: {row['unit']}",*sources])
    return [{'role':'system','content':system},{'role':'user','content':user}]


def decode(text,row):
    posts=row['posts']
    dates=[d['date'] for d in posts]
    for line in reversed(text.splitlines()):
        raw,bar,rest=line.strip().strip('`*').partition('|')
        if not bar:
            continue
        expr=re.sub(r'^ответ\s*[:=]\s*','',raw.strip(),flags=re.I).strip('`* ').lower()
        try:
            a,program=compute(expr.replace('−','-'),dates)
        except (ValueError,DecimalException):
            continue
        a=a.replace(',','.')
        if not valid_answer(a,row['format']):
            continue
        proof=[str(posts[int(p)-1]['id']) for p in re.findall(r'(?<!\d)\d{1,2}(?!\d)',rest)
               if 1<=int(p)<=len(posts)]
        if a=='no_info':
            proof=[]
        return [a,' '.join(list(dict.fromkeys(proof))[:5]),program]


def resumed_rows(output, rows):
    if not output.exists():
        return []
    saved=[]
    boundary=0
    with output.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                break
            rec=json.loads(line)
            if len(saved)>=len(rows) or rec['qid']!=rows[len(saved)]['qid']:
                raise ValueError('Saved predictions do not match the ordered pilot prefix')
            saved.append(rec)
            boundary+=len(line)
    if output.stat().st_size!=boundary:
        with output.open('r+b') as f:
            f.truncate(boundary)
    return saved


@contextmanager
def serve(command, env, log, uri):
    with log.open('a') as stream:
        server=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
    try:
        started=time.monotonic()
        while True:
            if server.poll() is not None or time.monotonic()-started>600:
                raise RuntimeError(log.read_text(errors='replace')[-2500:])
            try:
                with urlopen(uri+'/health',timeout=3) as response:
                    if json.load(response).get('status')=='ok':
                        break
            except (URLError,TimeoutError):
                time.sleep(3)
        print('Model serving locally',round(time.monotonic()-started),'seconds',flush=True)
        yield
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def solve(args):
    raw=args.input.read_bytes()
    rows=json.loads(raw)
    if args.limit is not None:
        rows=rows[:args.limit]
    assert all('target' not in r and 'weight' not in r for r in rows)
    manifest=args.output.with_suffix(args.output.suffix+'.config.json')
    config={'input_sha256':hashlib.sha256(raw).hexdigest(),'release':RELEASE,'revision':REVISION,
            'quantization':args.quantization,'budget':args.budget,'fit_margin':args.fit_margin,
            'request_programs':args.request_programs,'limit':args.limit}
    if args.load_without_mmap:
        config['load_mode']='none'
    if args.restart_every:
        config['restart_every']=args.restart_every
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError('This output belongs to a different pilot configuration')
    if args.resume and args.output.exists() and not manifest.exists():
        settings=(args.quantization,args.budget,args.fit_margin,args.request_programs,
                  args.limit,args.load_without_mmap,args.restart_every)
        if settings!=('q4',384,1664,False,None,False,0):
            raise ValueError('Legacy results may only be resumed with the original pilot settings')
    previous=resumed_rows(args.output,rows) if args.resume else []
    if len(previous)==len(rows):
        print('Pilot already complete',len(rows),flush=True)
        return
    if previous:
        print('Resuming from',len(previous),'saved rows',flush=True)
    temporary=manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(config,indent=2))
    temporary.replace(manifest)
    model, binary, libraries=prepare(args.work,args.quantization)
    uri='http://127.0.0.1:18742'
    command=[str(binary),'-m',str(model),'--host','127.0.0.1','--port','18742',
             '--ctx-size','4096','--threads','2','--batch-size','256','--ubatch-size','128',
             '--parallel','1','--fit','on','--fit-target',str(args.fit_margin),
             '--reasoning-format','deepseek','--reasoning-budget',str(args.budget),
             '--reasoning-budget-message','Перейди к короткому окончательному ответу в заданном формате.',
             '--no-webui']
    if args.load_without_mmap:
        command.extend(['--load-mode','none'])
    env=dict(os.environ,LD_LIBRARY_PATH=libraries+':'+os.environ.get('LD_LIBRARY_PATH',''),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    log=args.work/f'{args.output.stem}-server.log'
    started=time.monotonic()
    valid=sum(r['result'] is not None for r in previous)
    step=args.restart_every or len(rows)
    with args.output.open('a' if args.resume else 'x') as stream:
        for start in range(len(previous),len(rows),step):
            with serve(command,env,log,uri):
                for i,row in enumerate(rows[start:start+step],start+1):
                    requested=time.monotonic()
                    packet={'messages':prompt(row,args.request_programs),'temperature':0.0,'seed':1469,
                            'max_tokens':args.budget+100,'stream':False}
                    request=Request(uri+'/v1/chat/completions',
                                    data=json.dumps(packet,ensure_ascii=False).encode(),
                                    headers={'Content-Type':'application/json'})
                    with urlopen(request,timeout=args.timeout) as response:
                        answer=json.load(response)
                    choice=answer['choices'][0]
                    text=choice['message'].get('content') or ''
                    result=decode(text,row)
                    valid+=result is not None
                    record={'qid':row['qid'],'text':text,'result':result,'finish':choice.get('finish_reason'),
                            'tokens':answer.get('usage',{}).get('completion_tokens'),
                            'seconds':round(time.monotonic()-requested,2)}
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                    stream.flush()
                    print('Predicted',i,'/',len(rows),'valid',valid,'seconds',
                          round(time.monotonic()-started),flush=True)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--budget',type=int,default=384)
    parser.add_argument('--timeout',type=int,default=420)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--quantization',choices=tuple(MODELS),default='q4')
    parser.add_argument('--fit-margin',type=int,default=1664)
    parser.add_argument('--load-without-mmap',action='store_true',help='Load the CPU weights into memory before serving')
    parser.add_argument('--request-programs',action='store_true')
    parser.add_argument('--restart-every',type=int,default=0,help='Reload the server after this many saved rows')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.limit is not None and args.limit<1:
        parser.error('--limit must be positive')
    if args.restart_every<0:
        parser.error('--restart-every must be nonnegative')
    lock=args.output.with_suffix(args.output.suffix+'.lock')
    args.work.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as guard,(args.work/'.server.lock').open('a') as server_guard:
        for handle in (guard,server_guard):
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.output.exists() and not args.resume:
            parser.error('output already exists, use --resume or a new path')
        solve(args)


if __name__ == '__main__':
    run()
