from pathlib import Path
import json
import zipfile
root=Path(__file__).resolve().parent
base=root.parent
ref=base.parent
gpu=ref/'cloud-kaggle/2b'
dest=root/'kaggle/portable-input'
(dest/'dataset-metadata.json').write_text(json.dumps({'id':'shukuku/nto-private-archive-evaluation','title':'NTO private archive evaluation','licenses':[{'name':'other'}]}))
with zipfile.ZipFile(dest/'evaluation.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    def add(f):z.write(f,str(f.relative_to(ref.parent)))
    for n in ('adapt4_data','restricted_reader','vocabulary','compare','collect_restricted','four_stack','support','value_features','evidence_rank'):
        add(root/(n+'.py'))
    for folder,names in [(root,'grounded witness program quantities proof-reader grounded-support timeline clauses'),(gpu,'dense-tuned cross'),(base/'colab','hybrid'),(base,'late')]:
        for n in names.split():
            for suf in ('-oof.csv','.csv'):add(folder/(n+suf))
    for n in ('grounded-ranks.json','witness-ranks.json','four-catalogue.json','arithmetic-hints.json'):add(root/n)
    add(base/'e5-vectors.npy')
    for s in ('config.json','chat_template.jinja','tokenizer_config.json','tokenizer.json'):
        add(root/'nf4-compact/tokenizer'/s)
    add(root/'nf4-compact/model/config.json')
    z.writestr('portable-evaluation.json',json.dumps({'seed':42,'vocabulary':26132}))
