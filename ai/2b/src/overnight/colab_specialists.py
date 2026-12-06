"""Fetch private Kaggle artifacts directly into Colab and run the specialists there."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlparse
from zipfile import ZipFile

import requests


def download(item,root):
    target=(root/item['path']).resolve()
    if not target.is_relative_to(root):
        raise ValueError('Asset path is outside the experiment directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.stat().st_size==item['bytes']:
        with target.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']:
                print('Already verified',item['path'],flush=True)
                return
    partial=target.with_suffix(target.suffix+'.part')
    source=urlparse(item['url'])
    if source.scheme!='https' or source.hostname not in ('www.kaggleusercontent.com','storage.googleapis.com'):
        raise ValueError('Unexpected artifact host')
    try:
        with requests.get(item['url'],stream=True,timeout=(20,180)) as response:
            if response.status_code!=200:
                raise RuntimeError(f"Artifact request failed for {item['path']}: HTTP {response.status_code}")
            sha=hashlib.sha256()
            with partial.open('wb') as f:
                for block in response.iter_content(chunk_size=4*1024*1024):
                    f.write(block)
                    sha.update(block)
    except requests.RequestException:
        raise RuntimeError(f"Network error while downloading {item['path']}") from None
    if sha.hexdigest()!=item['sha256'] or partial.stat().st_size!=item['bytes']:
        raise ValueError(f"Checksum mismatch for {item['path']}")
    partial.replace(target)
    print('Downloaded and verified',item['path'],item['bytes'],flush=True)


def teacher_running():
    signature=b'/content/nto2b-moe-teach48/pilot.py'
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        try:
            fields=(process/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        if signature in fields:
            return True
    return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--teacher',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    for item in json.loads(args.manifest.read_text()):
        download(item,root)
    args.manifest.unlink()
    if teacher_running():
        print('Waiting for the 35B teacher to release the Colab GPU',flush=True)
    while teacher_running():
        time.sleep(20)

    stage=root/'reference/2b/overnight'
    bundle=root/'model-bundle'
    with ZipFile(root/'2b-portable-final.zip') as archive:
        for name in archive.namelist():
            if name.startswith('restricted/'):
                archive.extract(name,bundle)
    compact=stage/'nf4-compact'
    compact.mkdir(exist_ok=True)
    restricted=bundle/'restricted'
    for name in ('tokenizer','vocabulary.json'):
        destination=compact/name
        if not destination.exists():
            destination.symlink_to(restricted/name)
    model=restricted/'model'
    if not (compact/'runtime-model').exists():
        (compact/'runtime-model').symlink_to(model)
    sys.path.insert(0,str(stage))
    from compact_embedding import unpack
    from cloud_specialists import run_tasks
    embedding=model/'part-1-0000.safetensors'
    if not embedding.exists():
        unpack(restricted/'embedding.npz',embedding)
    data=stage/'data'
    adapters=stage/'kaggle/four-output'
    print('Starting specialist training on Colab',flush=True)
    run_tasks(stage,data,adapters,root/'results',teacher_path=args.teacher)


if __name__=='__main__':
    main()
