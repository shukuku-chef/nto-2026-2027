"""Start the teacher batch after the existing Colab pilot releases the GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def alive(path, signature):
    try:
        return signature in (path/'cmdline').read_bytes().split(b'\0')
    except ProcessLookupError:
        return False
    except FileNotFoundError:
        return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-pid',type=int,required=True)
    parser.add_argument('--prior-program',required=True)
    parser.add_argument('--prior-input',type=Path,required=True)
    parser.add_argument('--prior-result',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    active=Path(f'/proc/{args.wait_pid}')
    print('Waiting for Colab pilot',args.wait_pid,flush=True)
    while alive(active,args.prior_program.encode()):
        time.sleep(20)
    expected=[row['qid'] for row in json.loads(args.prior_input.read_text())]
    received=[json.loads(line)['qid'] for line in args.prior_result.read_text().splitlines()]
    if received!=expected:
        raise RuntimeError(f'Original pilot stopped after {len(received)} of {len(expected)} questions')
    print('Starting teacher on verified training inputs',flush=True)
    subprocess.run([sys.executable,'-u',str(folder/'pilot.py'),
        '--input',str(folder/'held.json'),'--work',str(args.work),'--output',str(args.output),
        '--resume','--timeout','900','--request-programs','--restart-every','8'],check=True)


if __name__=='__main__':
    main()
