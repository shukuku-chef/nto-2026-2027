from pathlib import Path
import json
import zipfile
root=Path(__file__).resolve().parent
base=root.parent
ref=base.parent
cloud=ref/'cloud-kaggle/2b'
dest=root/'kaggle/portable-deploy'
(dest/'dataset-metadata.json').write_text(json.dumps({'id':'shukuku/nto-private-archive-reproduction','title':'NTO private archive reproduction','licenses':[{'name':'other'}]}))
core='gpu_index hybrid cross dense dense_tune arithmetic evidence_mix late_features late_rank'
pipeline='onnx_difference checkpoint_difference dense_inference timeline clauses quantities grounded_numbers number_words program_rank compare support adapt4_data compact_embedding sparse_encoder vocabulary restricted_reader restricted_answers four_stack value_features evidence_rank proof_pairs proof_reader explanations package_restricted package_readings predict_full'
with zipfile.ZipFile(dest/'production.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    def add(p):z.write(p,str(p.relative_to(ref.parent)))
    for folder,scripts in [(base,core),(root,pipeline)]:
        for n in scripts.split():add(folder/(n+'.py'))
    for p in (base/'e5-fp16').iterdir():
        if p.name!='model.safetensors':add(p)
    for p in [base/'weights/sentencepiece.bpe.model',cloud/'dense-tuned-ranker.joblib',root/'runtime.json',
              root/'nf4-compact/e5-sparse.safetensors',root/'nf4-compact/source.json',root/'nf4-compact/model/model.safetensors.index.json',
              *list((root/'deploy/components').glob('*'))]:add(p)
    for folder,names in [(base,'hybrid arithmetic arithmetic-dense late'),(base/'colab','hybrid'),(cloud,'hybrid dense-tuned cross'),
                         (root,'grounded grounded-support witness program quantities timeline clauses proof-reader')]:
        for n in names.split():add(folder/(n+'-oof.csv'))
    z.writestr('portable-production.json',json.dumps({'seed':42,'limit':2000000000}))
