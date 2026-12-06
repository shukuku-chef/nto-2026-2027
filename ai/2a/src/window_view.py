"""Encode a two-sentence evidence window centered on the detail separating sibling claims."""
from difflib import SequenceMatcher
import re
import finetune as ft
from transfer_edits import spans

def evidence_window(frame,tok):
    inputs={}
    for doc,g in frame.groupby('text',sort=False):
        parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',doc) if s.strip()] or [doc]
        descriptions={i:[v[0] for v in spans(c)] for i,c in g.claim.items()}
        windows=[' '.join(parts[j:j+2]) for j in range(len(parts))]
        contexts=[ft.stem(w) for w in windows]
        for i,claim in g.claim.items():
            a=descriptions[i]
            b=max((v for j,v in descriptions.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            match=SequenceMatcher(None,a,b,autojunk=False)
            same=[];own=[];peer=[]
            if match.ratio()>=.46:
                for tag,l,h,u,v in match.get_opcodes():
                    if tag=='equal':same.extend(a[l:h])
                    else:own.extend(a[l:h]);peer.extend(b[u:v])
            anchors=ft.stem(' '.join(same) if same else claim)
            focus=ft.stem(' '.join(own+peer))
            chosen=max(range(len(windows)),key=lambda j:(len(anchors&contexts[j])+.65*len(focus&contexts[j]))/(8+len(contexts[j]))**.30)
            clue=(' Варианты детали: '+' '.join(own)+' / '+' '.join(peer)+'.') if own or peer else ''
            inputs[i]=(ft.norm(windows[chosen]),ft.norm(claim+clue))
    rows=[inputs[i] for i in frame.index]
    x=tok([a for a,b in rows],[b for a,b in rows],truncation=True,max_length=240)
    return [{k:v[i] for k,v in x.items() if k!='token_type_ids'} for i in range(len(rows))]
