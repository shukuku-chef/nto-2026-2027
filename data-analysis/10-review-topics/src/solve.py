from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs, finish
import re
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

train,test,sample=inputs(10)
# Тематические основы описывают шесть классов из официального topics.csv.
roots=[
'вкус блюд кухн напит ед[ауые] куша поес пицц суши ролл бургер мяс шашлык рыб стейк суп салат десерт кофе чай завтрак обед ужин готов повар порци меню свеж холодн горяч пересол суховат сочн коктейл пив торт хлеб сыр начинк выпеч хинкал хачапур',
'персонал обслуж официант сотрудник вежлив приветлив хам груб администратор менеджер бармен барист внимател гостеприим кассир девушка парень управляющ встретил обслужил дружелюб доброжелатель обращен улыб',
'цен[ауыое] ценник дорог дешев стоим бюджет денег деньг прайс переплат доступн приемлем адекватн соотношен скидк рубл руб\b недешев ценам ценах',
'атмосфер интерьер уют расположе дизайн веранд террас зал помещен обстановк музык тих шумн красив комфорт чистот грязн туалет диван столик вид[ауыо]? декор тесно парковк просторно света центр локаци',
'жда ожида долг[оаи] длительн очеред задерж минут полчас часа часов быстр[оы] медлен опозд своеврем вовремя принесли несли неслись ожидани',
'рекоменд совету понравил отлично супер класс лучш восторг вернем вернус замечательн посетит приходите хорош прекрасно великолепн'
]
patterns=[re.compile(r'\b(?:'+'|'.join(r.split())+r')',re.I) for r in roots]
def numbers(df):
    rows=[]
    for text,rating in zip(df.text.fillna(''),df.rating):
        s=str(text).lower().replace('ё','е')
        groups=[s,s[:100],s[-100:]]
        counts=[np.log1p(len(p.findall(section))) for section in groups for p in patterns]
        rows.append(counts+[np.log1p(len(s)),rating])
    return np.asarray(rows)
def models(a,b):
    ta=a.text.fillna('').str.lower().str.replace('ё','е')
    tb=b.text.fillna('').str.lower().str.replace('ё','е')
    def tf(ta,tb,**kw):
        vec=TfidfVectorizer(min_df=2,sublinear_tf=True,dtype=np.float32,**kw)
        return vec.fit_transform(ta),vec.transform(tb)
    w,wv=tf(ta,tb,ngram_range=(1,2))
    def pred(x,v):
        return LinearSVC(C=.85,dual=True,random_state=48).fit(x,a.topic).predict(v)
    base=pred(w,wv)
    char,cv=tf(ta,tb,analyzer='char_wb',ngram_range=(3,5),max_features=100000)
    def prefixes(s):
        return s.map(lambda row:' '.join(t[:5] for t in re.findall(r'\w+',row)))
    stem,sv=tf(prefixes(ta),prefixes(tb),ngram_range=(1,2))
    scaler=StandardScaler()
    f=csr_matrix(scaler.fit_transform(numbers(a))*.16)
    fv=csr_matrix(scaler.transform(numbers(b))*.16)
    rich=pred(hstack([w,char,stem,f]),hstack([wv,cv,sv,fv]))
    return base,rich

scores={'word TF-IDF':[],'character, prefix and topic features':[]}
group=train.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
for tr,va in StratifiedGroupKFold(4,shuffle=True,random_state=27).split(train,train.topic,group):
    for name,p in zip(scores,models(train.iloc[tr],train.iloc[va])):
        scores[name].append(accuracy_score(train.topic.iloc[va],p))
name=max(scores,key=lambda k:np.mean(scores[k]))
pred=models(train,test)[list(scores).index(name)]
finish(10,sample,test,pred,'Accuracy',scores,name,'4 стратифицированных групповых фолда по нормализованному тексту, seed 27. Словари TF-IDF и масштабирование обучаются внутри каждого фолда. Тематические признаки заданы по названиям классов.')
