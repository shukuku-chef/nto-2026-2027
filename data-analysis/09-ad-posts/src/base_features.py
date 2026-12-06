import re
import numpy as np
def clean(value):
    s=str(value).lower().replace('ё','е')
    return s[:1800]+' '+s[-900:] if len(s)>2800 else s

def features(df):
    s=df.text.fillna('').str.lower()
    patterns=[r'https?://',r't\.me/',r'скидк|промокод|акци[яию]|распродаж',r'купить|заказать|заказывай|приобрет',r'подписывай|подпишись|переходите|переходи|по ссылке',r'оформить|бесплатн|регистриру|записывай|успей',r'рубл|руб\b|₽|цена|стоимость',r'\d+%',r'инн|ооо|рекламодатель|erid|партнерск',r'адрес|телефон|доставка',r'!',r'\?',r'@\w+',r'#\w+']
    return np.column_stack([np.log1p(s.str.len()),np.log1p(df.views),np.log1p(df.views/df.channel_subscribers.clip(lower=1))]+[np.log1p(s.str.count(p)) for p in patterns])
