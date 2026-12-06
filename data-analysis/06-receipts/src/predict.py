"""Predict receipt types using the saved mixture."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

m=np.load(Path(__file__).with_name('model.npz'),allow_pickle=False)
receipts=pd.read_csv(sys.argv[1])
vocab=m['vocabulary'].tolist()
x=CountVectorizer(vocabulary=vocab,dtype=np.float64).transform(receipts['items'])
p=m['mapping'][(x@m['theta']+m['prior']).argmax(1)]
pd.DataFrame({'receipt_id':receipts.receipt_id,'customer_type':p}).to_csv(sys.argv[2],index=False)
