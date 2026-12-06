from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import inputs,finish
from topics_features import roots
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import accuracy_score


extra=[
'перекус закуск съест съел съела ели ел[аи]? сыт начин начинк пересуш слад солен остры соус пельмен лапш паст[ауые] тесто салат борщ котлет гарнир сковород макарон карто пище приправ шаур шаверм бургер колбас сосиск бутерброд сырник протух несвеж аппетит ассортимент выбор разнообраз выпек пекар блины блинчик булоч хлебуш выпеч торт пирог пирож круассан пончик ватруш сливоч крем ягод морожен молоч шоколад лимонад сок[аи]? кокте вино вин[аоу] барбекю говядин свинин куриц курин цыплен индейк кревет миди морепроду суш[и] сет[ауы]? запеч лосос семг тунц гриль прожарк заправк шашлыч люля хинкал чебурек чахохбил грузин итальян азиат японск фирмен кулинар повар кондитер',
'груб скандал ругал кричал накрич нагрубил недовольн игнор обслужив работник работниц продав продавщ офицы офицант офици операто касс[аиуе] команд поведен отношени клиент гостям посетител принимают помог помогл подсказ посовет объясн рассказал общен обращались реагир извин попросил отказал отказал ответил ответил нахам сотрудниц хозяйк хозяин бронир брон[ьи] оплат обслужил медлительн профессионал добр[аоыя] улыбчив отзывчив ненавязчив внимани учтив вышкол любезн гостеприим приветств встреча внимательн вежл грубост невежл квалифиц',
'переплат обман обсчит обсчет рассчет дорогосто недорог дороговат дороже дешевле дорож дешевиз средний\s+чек счет[ау]? счёт[ау]? чаев залог налич карт[аоуы] скидоч стоил стоит стоят заплатил платиш платит платеж прайс цен[а-я]* демократич завышен приемлем кошелек кошель карман заоблач доступн дороговизн эконом переплачив неоправдан порци[яи]\s+за тыся[чщ] сотен рублей ₽',
'диван стул кресл столы столов местечк помещени территори дизайн стил соврем подсветк освещен светло темно гряз уборн чистеньк уборк салфетк санузел тесно духот душно громк громых шумноват танцпол танц развлек детям детск ребенк площадк аниматор праздник банкет свадьб юбилей корпоратив караоке кальян атмосферн интерьерн оформлен декорац уютн приятн[а-я]*\s+мест встреч[аи]\s+с район транспорт близко далек веранд террас балкон панорам окна ремонт отделк обстанов располож удобн[а-я]*\s+мест парков',
'час[ау]? полтора полтор пол\s*час полч[а-я]* пятнадцать сорок опозд задержк дожда долго жду ждем ждём ждал ждат ждать ждут ожида очередност торопил скорость медлен оператив быстро долг[а-я]* достав[а-я]*\s+через своевремен часик моментальн долгое долгоигра времени ждать подожд',
'отзыв впечатлен понрав устраива разочар оценк звезд звёзд посетил зайдем зайду вернулись вернусь обязател придем приду постоянн впервые общее нормаль обычно средн рекоменд советую спасибо молодцы лучшие прекрасно понравилось окей отвратительн восторг здорово замечательн восхитительн превосход отличное хорошее уровень доволен остались'
]
# Отдельные тематические счётчики для соответствий исходному и расширенному словарю.
groups=[]
for vocab in [roots,extra]:
    groups.append([re.compile(r'\b(?:'+'|'.join(k.split())+r')',re.I) for k in vocab])
def dense(df):
    data=[]
    for text,rating in zip(df.text.fillna(''),df.rating):
        s=str(text).lower().replace('ё','е').replace('\\n','. ')
        section=re.split(r'\b(?:но|однако|особенно|единственное|зато)\b',s)[-1]
        clauses=[c.strip() for c in re.split(r'[.!?;]+',s) if c.strip()] or [s]
        row=[rating,np.log1p(len(s)),np.log1p(len(clauses))]
        for dictionary in groups:
            for pat in dictionary:
                counts=np.array([len(pat.findall(c)) for c in clauses])
                matches=list(pat.finditer(s))
                row.extend([np.log1p(len(matches)),np.log1p(counts.max()),np.log1p(sum(counts>0)),
                            np.log1p(len(pat.findall(section))),np.log1p(len(pat.findall(s[:110]))),
                            np.log1p(len(pat.findall(s[-110:]))),
                            (matches[0].start()+1)/(len(s)+1) if matches else -.5,
                            (matches[-1].end()+1)/(len(s)+1) if matches else -.5])
        data.append(row)
    return np.asarray(data)

def prefixes(s):
    return s.map(lambda row:' '.join(t[:5] for t in re.findall(r'\w+',row)))
def phrases(s):
    def split(row):
        text=row.replace('\\n','. ')
        sentences=[p for p in re.split(r'[.!?;]',text) if p.strip()] or [text]
        extra=re.split(r'\b(?:но|однако|зато|особенно)\b',text)
        return ' '.join(([sentences[0],sentences[-1]]+extra[1:]))
    return s.map(split)

def predict(a,b,return_state=False):
    ta=a.text.fillna('').str.lower().str.replace('ё','е')
    tb=b.text.fillna('').str.lower().str.replace('ё','е')
    matrices=[]
    vectorizers=[]
    def add(ta,tb,weight=1.,**kw):
        vec=TfidfVectorizer(min_df=2,sublinear_tf=True,dtype='float32',**kw)
        matrices.append((vec.fit_transform(ta)*weight,vec.transform(tb)*weight))
        vectorizers.append((vec,weight))
    add(ta,tb,ngram_range=(1,2));add(ta,tb,analyzer='char_wb',ngram_range=(3,5),max_features=100000)
    add(prefixes(ta),prefixes(tb),ngram_range=(1,2));add(prefixes(phrases(ta)),prefixes(phrases(tb)),.7,ngram_range=(1,2))
    scaler=StandardScaler()
    matrices.append((csr_matrix(scaler.fit_transform(dense(a))*.085),csr_matrix(scaler.transform(dense(b))*.085)))
    x,v=(hstack(z,format='csr') for z in zip(*matrices))
    y=a.topic.to_numpy()
    model=LogisticRegression(C=3,max_iter=600)
    prob=model.fit(x,y).predict_proba(v)
    svm=LinearSVC(C=.45,dual=True,random_state=27).fit(x,y)
    sv=svm.decision_function(v)
    if return_state:
        return dict(vectorizers=vectorizers,scaler=scaler,linear=model,svm=svm)
    return [prob.argmax(1),(.65*np.log(prob+1e-12)+.35*sv*3).argmax(1)]

if __name__=='__main__':
    train,test,sample=inputs(10)
    import json
    audits={}
    plans=[('group',StratifiedGroupKFold(4,shuffle=True,random_state=27).split(train,train.topic,train.text.str.lower().str.replace(r'\W+','',regex=True))),
           ('history',StratifiedKFold(5,shuffle=True,random_state=31415).split(train,train.topic))]
    for key,folds in plans:
        scores={'expanded logistic':[],'expanded blend':[]}
        for tr,va in folds:
            for name,pred in zip(scores,predict(train.iloc[tr],train.iloc[va])):
                scores[name].append(accuracy_score(train.topic.iloc[va],pred))
            print(key,scores,flush=True)
        audits[key]=scores
    p=Path(__file__).resolve().parent
    (p/'lexical_audit.json').write_text(json.dumps(audits,indent=2))
    scores={'v1':[.694,.669,.685,.695],**audits['group']}
    name=max(scores,key=lambda k:np.mean(scores[k]))
    if name!='v1' and sum(i>j for i,j in zip(scores[name],scores['v1']))>=3 and np.mean(audits['history'][name])>.682:
        values=predict(train,test)[list(audits['group']).index(name)]
        finish(10,sample,test,values,'Accuracy',scores,name,'Четыре групповых фолда v1. Отдельная проверка на пяти фолдах seed 31415 в lexical_audit.json.',version='v2')
