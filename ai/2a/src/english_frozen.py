"""Evaluate the packaged fact verifier on English translations before fine-tuning."""
import numpy as np
from sklearn.metrics import f1_score
from english_verify import encode,translated,original,initialize,infer,ft,root,y,n
ft.seed(2042)
_,plain=encode(translated,original.text,russian=original)
net=initialize()
raw=infer(net,plain,raw=True)
if not np.isfinite(raw).all():raise ValueError('Nonfinite English verifier')
np.save(root/'english-nli.npy',raw)
print('English frozen grouped rows',len(raw),'train macro-F1',100*f1_score(y,raw[:n].argmax(1),average='macro'),flush=True)
