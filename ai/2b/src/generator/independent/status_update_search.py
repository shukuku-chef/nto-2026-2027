"""Find concrete updates to a planned event before the question date."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/status-update-search")
CUES = {
    "promised": r"планиру\w*|запланир\w*|состоится|пройдет|откроет\w*|назначен\w*|намеч\w*|ожидается|предстоит",
    "done": r"состоял(?:ся|ась|ось|ись)|прош(?:ел|ла|ло|ли)|открыл(?:ся|ась|ось|ись)|открыли|заверш(?:или|ился|илась|ено)|ввели\s+в\s+эксплуатацию|запустили|заработал\w*",
    "postponed": r"перенос(?:ится|ят|е|ом)?|перенес(?:ли|ен\w*)|сдвин(?:ули|ут\w*)|отлож(?:или|ен\w*)|назначили\s+новую\s+дату|на\s+неопределенный\s+срок",
    "cancelled": r"отмен(?:или|ен\w*|яется|ят)|не\s+состоится|не\s+пройдет|не\s+будет\s+проводиться|проводиться\s+не\s+будет|отказались\s+от\s+проведения",
}
PATTERNS = {k:re.compile(rf"\b(?:{v})\b") for k,v in CUES.items()}
STOP=set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года день дни дней месяц месяцев лет время после перед прошло полных момент сообщении сообщение публикации новость статус состояние состоянию текущий события событие выяснить известно".split())
TOKEN=re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE=re.compile(r";|,\s*(?:а|однако|но|тогда\s+как|вместо\s+этого)\s+")
YEAR=re.compile(r"(?<!\d)20\d\d(?!\d)")
NEGATIVE=re.compile(r"(?:\bне|\bнет|\bвряд\s+ли)\s+(?:\w+\s+){0,2}$")
UNCERTAIN=re.compile(r"\b(?:может|могут|возможно|планируют|обсуждают|предложили|не\s+исключено|в\s+случае|если)\b")
REVERSION=re.compile(r"\b(?:все\s+же|снова|возобнов\w*|вместо\s+прежн\w*|нов(?:ую|ая)\s+дат\w*)\b")
ASK_AT=re.compile(r"по\s+состоянию\s+на|каков\w*\s+был\w*\s+на|какой\s+был\w*\s+статус\s+на")
TICKET_QUERY=re.compile(r"билет|сольн|концерт|выступлен|спектакл|представлен")
TICKET_TRANSFER=re.compile(r"\b(?:билет\w*|абонемент\w*)[^.!?;\n]{0,88}"
                           r"(?P<validity>\b(?:остают\w*\s+действительн\w*|сохраня\w*\s+силу|будут\s+действовать|действительн\w*))"
                           r"[^.!?;\n]{0,56}(?:нов\w+\s+дат\w*|друг\w+\s+дат\w*|перенес\w*|перенос\w*)")
CONDITIONAL_TRANSFER=re.compile(r"\b(?:в\s+случае|при\s+возможн\w*|если|могут|могли\s+бы|предположительно)\b")
AFTER_SEASON=re.compile(r"\bпосле\s+(осенн|летн|зимн|весенн)\w*\s+(?:срыв|отмен|перенос)\w*")
SEASON_START={"осенн":(9,1),"летн":(6,1),"зимн":(12,1),"весенн":(3,1)}
CURRENT_YEAR=re.compile(r"\b(?:нынешн|этим|текущ)\w*\s+(?:лет|год|весн|осен|зим)\w*")
CITY_DESCRIPTION=re.compile(r"\b(?:в|из|для)\s+город\w*\s+([а-я]{5,})\b")
LOCAL_NAME=re.compile(r"\b(?:[Вв]|[Ии]з|[Пп]од)\s+([А-ЯЁ][а-яё]{4,})\b")
FESTIVAL_TERMS={"гулян","фести","ярмар"}
CHECK_COMPLETION=re.compile(r"\b(?:уже|наконец|реально|фактически)\b")
ACTIVITIES=(
    (r"тепло|отоплен",r"\bтепло\s+(?:уже\s+)?(?:поступил[оа]|подан[оа])\b|\bподали\s+тепло\b",
     "тепло отопление многоквартирный квартир жилой"),
    (r"покатал|поездил|проехал|рейсы",r"\b(?:совершил[аои]?\s+\d+\s+рейс\w*|перев[ео]з\w*\s+(?:\w+\s+){0,4}(?:пассажир\w*|человек))\b",
     "поезд тяга туристический маршрут"),
    (r"начал\w*\s+(?:\w+\s+){0,3}(?:занят|учеб)|(?:занят|учеб)\w*\s+уже\s+начал",
     r"\bначал\w*\s+(?:адаптационн\w*\s+дн\w*|занят\w*|учеб\w*)\b|\bпринял\w*\s+(?:первых\s+)?ученик\w*\b",
     "корпус школа занятия ученики"),
    (r"получ\w*|выплат",r"\b(?:теперь|уже)\s+(?:могут|можно)\s+получить\b|\bначал\w*\s+прием\s+заявлен\w*\b",
     "выплата заявление студентка получатель"),
    (r"достро|додела|довел\w*\s+до\s+конца|закончил\w*|завершил\w*",
     r"\b(?:строительств\w*|работы|благоустройств\w*|ремонт\w*)\s+(?:полностью\s+)?"
     r"(?:законч|заверш)(?:или|ил[аио]?|ен[ыоа]?)\b"
     r"|\b(?:достроили|доделали|завершили\s+(?:строительство|работы|ремонт))\b",
     "работы стройка территория ремонт"),
    (r"потуш|ликвидир",r"\bпожар\w*\s+(?:полностью\s+)?ликвидирован[оыа]?\b|\bпожар\w*\s+потуш(?:или|ен[оыа]?)\b",
     "горение пожар отходы свалка мусор полигон"),
)


@dataclass(frozen=True)
class Witness:
    state: str
    pid: int
    published: date
    strength: float
    names: frozenset
    reversion: bool


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def words(text):
    return [w[:5] for w in TOKEN.findall(text) if w not in STOP]


def unique(values):
    return list(dict.fromkeys(values))


def rank(values,eligible,count):
    if len(eligible)>count:
        ix=np.argpartition(-values[eligible],count-1)[:count]
        eligible=eligible[ix]
    return eligible[np.lexsort((eligible,-values[eligible]))]


def assertion(label,clause,hit,published,asked,date_mentions):
    lead=clause[max(0,hit.start()-53):hit.start()]
    if NEGATIVE.search(lead):
        return False
    if label!="promised" and UNCERTAIN.search(lead):
        return False
    if label=="done":
        near=clause[max(0,hit.start()-45):hit.end()+60]
        dates=[d for d,_,kind in date_mentions(near,published) if kind in (1,2)]
        if dates and all(d>asked for d in dates):
            return False
    return True


def witnesses(ids,posts,published,asked,query,idf,quality,date_mentions,check_assertion,
              adjacent=False,event_context=None):
    result=defaultdict(list)
    denominator=max(1.,sum(idf.get(w,1.) for w in query))
    for i in ids:
        post=posts.iloc[i]
        text=post.text.lower().replace("ё","е")
        sentences=[p for p in SENTENCES.split(text) if p.strip()]
        for i_line,line in enumerate(sentences):
            context=set()
            if adjacent:
                before=sentences[i_line-1][-155:] if i_line else ""
                after=sentences[i_line+1][:140] if i_line+1<len(sentences) else ""
                context=set(words(before+" "+after))
            for clause in CLAUSE.split(line):
                subject=frozenset(words(clause))
                anchors=subject&query
                direct=sum(idf.get(w,1.) for w in anchors)/denominator
                neighbor=sum(idf.get(w,1.) for w in context&query)/denominator
                cover=max(direct,.51*neighbor)
                if event_context is not None:
                    places=(context|subject)&event_context
                    if not places or not subject.intersection(FESTIVAL_TERMS):
                        continue
                    shared=sum(idf.get(w,1.) for w in places-subject)/denominator
                    cover=max(cover,direct+.85*shared)
                if cover<.12:
                    continue
                if "_" in clause and len(clause)>500:
                    continue
                for label,pat in PATTERNS.items():
                    hits=list(pat.finditer(clause))
                    if not hits:
                        continue
                    if check_assertion and not any(assertion(label,clause,h,published[i],asked,date_mentions) for h in hits):
                        continue
                    strength=.66*cover+.34*quality[i]
                    result[label].append(Witness(label,int(post.post_id),published[i],float(strength),
                                                 subject.union(context&query),bool(REVERSION.search(clause))))
    return {state:sorted(rows,key=lambda w:(-w.strength,-w.published.toordinal(),w.pid)) for state,rows in result.items()}


def proposals(query,rows,asked,base,require_link):
    concrete=[]
    anchor=rows.get("promised",[])[:10]
    for state,entries in rows.items():
        if state=="promised":
            continue
        for w in entries[:12]:
            links=[]
            for earlier in anchor:
                if earlier.pid==w.pid or earlier.published>w.published:
                    continue
                same=len(w.names&earlier.names&query)/max(len(query),1)
                if same<.15:
                    continue
                links.append((same+.25*earlier.strength,earlier))
            link,earlier=max(links,key=lambda x:x[0],default=(0.,None))
            if require_link and earlier is None:
                continue
            age=(asked-w.published).days
            strength=w.strength+.15*min(link,1.)+.05*np.exp(-age/70)
            strength+=.03*w.reversion-.05*(state=="done" and age>300)
            support=[w.pid]
            if earlier:
                support.append(earlier.pid)
            support=unique([*support,*base["evidence"]])[:5]
            concrete.append((float(strength),state,support))
    by_state={}
    for row in sorted(concrete,key=lambda x:-x[0]):
        by_state.setdefault(row[1],row)
    return list(by_state.values())


def requested_day(question,asked,dates):
    boundary=ASK_AT.search(question)
    if not boundary:
        return asked
    for day,position,kind in dates(question,asked):
        if kind==1 and boundary.end()<=position<=boundary.end()+7 and YEAR.search(question[position:position+33]):
            return min(day,asked)
    return asked


def disruption_start(question,limit):
    match=AFTER_SEASON.search(question)
    if not match:
        return None
    month,day=SEASON_START[match[1]]
    year=limit.year-int((month,day)>(limit.month,limit.day))
    return date(year,month,day)


def city_aliases(question,ids,posts):
    match=CITY_DESCRIPTION.search(question)
    if not match:
        return []
    descriptor=match[1][:5]
    votes=Counter()
    for i in ids:
        text=posts.text.iloc[i]
        relevant=[hit.start() for hit in re.finditer(rf"\b{re.escape(descriptor)}",text.lower())]
        matches=[hit[1][:5].lower() for hit in LOCAL_NAME.finditer(text)
                 if any(abs(hit.start()-start)<170 for start in relevant)]
        votes.update(set(matches))
    return sorted(votes,key=lambda word:(-votes[word],word))[:3]


def ticket_proposals(ids,posts,published,limit,names,idf,scores,base,by_id,places=()):
    result=[]
    weights=lambda tokens:sum(idf.get(word,1.) for word in tokens)
    denominator=max(1.,weights(names))
    for i in ids:
        post=posts.iloc[i]
        assert published[i]<=limit
        text=post.text.lower().replace("ё","е")
        for hit in TICKET_TRANSFER.finditer(text):
            lead=text[hit.start():hit.start("validity")]
            if NEGATIVE.search(lead) or CONDITIONAL_TRANSFER.search(hit[0]):
                continue
            context=set(words(text[max(0,hit.start()-180):hit.end()+160]))
            location=bool(places and set(places).intersection(words(text)))
            overlap=weights(context&names)/denominator+.15*location
            if overlap<.10:
                continue
            strength=.55*overlap+.28*scores[i]+.17
            evidence=[p for p in base["evidence"] if by_id[p]<=limit]
            result.append((float(strength),"postponed",unique([int(post.post_id),*evidence])[:5]))
    return sorted(result,key=lambda r:-r[0])[:1]


def outcome_proposals(question,ids,posts,published,asked,idf,quality,date_mentions):
    if not CHECK_COMPLETION.search(question):
        return []
    activity=next(((re.compile(source),set(words(domain))) for target,source,domain in ACTIVITIES
                   if re.search(target,question)),None)
    if not activity:
        return []
    cue,domain=activity
    names=set(words(question))-domain
    denominator=max(1.,sum(idf.get(w,1.) for w in sorted(names)))
    proposals=[]
    for i in ids:
        if (asked-published[i]).days>150:
            continue
        text=posts.text.iloc[i].lower().replace("ё","е")
        sentences=[s for s in SENTENCES.split(text) if s.strip()]
        for j,sentence in enumerate(sentences):
            context=set(words(" ".join(sentences[max(0,j-1):j+2])))
            anchor=names&context
            if not anchor or not domain.intersection(context):
                continue
            for hit in cue.finditer(sentence):
                if assertion("done",sentence,hit,published[i],asked,date_mentions):
                    shared=sum(idf.get(w,1.) for w in sorted(anchor))/denominator
                    strength=.24+.50*shared+.26*quality[i]
                    proposals.append((float(strength),"done",[int(posts.post_id.iloc[i])]))
    return sorted(proposals,key=lambda x:(-x[0],x[2][0]))[:1]


def run(use_bridge=False,adjacent=False,ticket_dates=False,dated_descriptors=False,
        joined_context=False,predicate_outcomes=False):
    global OUT
    assert not adjacent or use_bridge
    if use_bridge:
        OUT=OUT.with_name("status-update-adjacent" if adjacent else "status-update-bridge")
    if ticket_dates:
        OUT=OUT.with_name("status-ticket-dates")
    if dated_descriptors:
        assert ticket_dates
        OUT=OUT.with_name("status-dated-descriptors")
    if joined_context:
        assert dated_descriptors
        OUT=OUT.with_name("status-geographic-context")
    if predicate_outcomes:
        OUT=OUT.with_name("status-asserted-outcomes")
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    archived=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
    retrieval=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    assert sha256(retrieval.read_bytes()).hexdigest()==json.loads(retrieval.with_name("metrics.json").read_text())["sha256"]
    ranks=json.loads(retrieval.read_text())
    geo_ranks={}
    if dated_descriptors:
        geo=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="descriptor-geographic")
        raw=geo.read_bytes()
        assert sha256(raw).hexdigest()==json.loads(geo.with_name("metrics.json").read_text())["ranks_sha256"]
        geo_ranks=json.loads(raw)
    old_ranks=json.loads((story/"independent-story-ranks.json").read_text())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("quantities.py")).parent),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from quantities import dates
    from split_by_ids import reader_folds

    train,test=[read(data/f"{p}.csv") for p in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    prior={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"])
    published=[date.fromisoformat(str(d)[:10]) for d in posts.date]
    days=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    positions={int(pid):i for i,pid in enumerate(posts.post_id)}
    by_id={int(pid):d for pid,d in zip(posts.post_id,published,strict=True)}
    dense=np.load(archived,mmap_mode="r")
    assert len(dense)==len(posts)+len(q) and posts.post_id.is_unique
    text=posts.text.str.lower().str.replace("ё","е",regex=False)
    eligible={label:np.flatnonzero(text.str.contains(pat).to_numpy()) for label,pat in PATTERNS.items()}
    if ticket_dates:
        ticket_docs=np.flatnonzero(text.str.contains(TICKET_TRANSFER).to_numpy())
    vec=TfidfVectorizer(analyzer=words,min_df=2,sublinear_tf=True,dtype=np.float32)
    sparse=vec.fit_transform(text)
    idf=dict(zip(vec.get_feature_names_out(),vec.idf_,strict=True))
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")])}
    old_score={k:score.score_item(item,prior[k]) for k,item in gold.items()}

    profiles={}
    rankings={}
    cutoffs=set()
    for i,row in enumerate(q.itertuples()):
        if row.answer_format!="status":
            continue
        k=row.Index
        asked=date.fromisoformat(row.asked_at)
        question=row.question.lower().replace("ё","е")
        names=frozenset(words(question))
        lexical=(sparse@vec.transform([question]).T).toarray().ravel()
        semantic=dense[len(q):]@dense[i]
        scores=.61*lexical+.39*(semantic-semantic.min())/max(.01,semantic.max()-semantic.min())
        score_year=set(YEAR.findall(question))
        if len(score_year)==1:
            year=int(next(iter(score_year)))
            dates_from_year=(days.astype("datetime64[Y]").astype(int)+1970)==year
            scores=scores+.035*dates_from_year
        masked=days<=np.datetime64(asked)
        pool=unique([*prior[k]["evidence"],*old_ranks[k]["raw"][:13],*ranks[k]["dense"][:13]])
        current_ids=set(pool)
        current=[positions[pid] for pid in pool]
        targeted=unique([*current,*(j for name in PATTERNS for j in rank(scores,eligible[name][masked[eligible[name]]],10))])
        assert masked[targeted].all()
        baseline_rows=witnesses(current,posts,published,asked,names,idf,scores,dates,False)
        augmented_rows=witnesses(targeted,posts,published,asked,names,idf,scores,dates,False)
        checked_rows=witnesses(targeted,posts,published,asked,names,idf,scores,dates,True)
        profiles[k]={
            "retrieved":proposals(names,baseline_rows,asked,prior[k],False),
            "targeted":proposals(names,augmented_rows,asked,prior[k],False),
            "assertion":proposals(names,checked_rows,asked,prior[k],False),
            "transition":proposals(names,checked_rows,asked,prior[k],True),
        }
        if ticket_dates:
            limit=requested_day(question,asked,dates)
            if limit<asked:
                cutoffs.add(k)
            for name,cutoff in (("ticket_at_query",asked),("ticket_at_reference",limit)):
                profiles[k][name]=[]
                if not TICKET_QUERY.search(question):
                    continue
                available=ticket_docs[days[ticket_docs]<=np.datetime64(cutoff)]
                eligible_sources=unique([*[j for j in targeted if published[j]<=cutoff],*rank(scores,available,15)])
                profiles[k][name]=ticket_proposals(eligible_sources,posts,published,cutoff,names,idf,scores,prior[k],by_id)
        retrieved={"retrieved":pool,"targeted":list(map(int,posts.post_id.iloc[targeted]))}
        if predicate_outcomes:
            limit=requested_day(question,asked,dates)
            for name,ids in (("outcome_retrieved",current),("outcome_targeted",targeted)):
                ids=[j for j in ids if published[j]<=limit]
                profiles[k][name]=outcome_proposals(question,ids,posts,published,limit,idf,scores,dates)
                retrieved[name]=list(map(int,posts.post_id.iloc[ids]))
        if dated_descriptors:
            profiles[k]["ticket_in_season"]=[]
            start=disruption_start(question,limit)
            if start and TICKET_QUERY.search(question):
                available=ticket_docs[(days[ticket_docs]>=np.datetime64(start))&
                                      (days[ticket_docs]<=np.datetime64(limit))]
                places=city_aliases(question,[j for j in targeted if published[j]<=limit],posts)
                localized=scores.copy()
                if places:
                    for j in available:
                        if set(places).intersection(words(text.iloc[j])):
                            localized[j]+=.20
                ids=rank(localized,available,15)
                profiles[k]["ticket_in_season"]=ticket_proposals(
                    ids,posts,published,limit,names,idf,localized,prior[k],by_id,places
                )
            historical_prior=dict(evidence=[p for p in prior[k]["evidence"] if by_id[p]<=limit])
            geo_modes=[("geographic_target","target"),("geographic_bridge","bridge"),
                       ("geographic_context","bridge")]
            if joined_context:
                geo_modes.extend((("geographic_joined_target","target"),("geographic_joined_bridge","bridge")))
            for name,mode in geo_modes:
                retrieved[name]=[]
                profiles[k][name]=[]
                if not geo_ranks[k]["eligible"]:
                    continue
                ids=[positions[pid] for pid in geo_ranks[k][mode]]
                ids=[j for j in ids if published[j]<=limit]
                if CURRENT_YEAR.search(question):
                    ids=[j for j in ids if published[j].year==limit.year]
                subject,event_context=names,None
                if name not in ("geographic_target","geographic_bridge"):
                    if not names.intersection(FESTIVAL_TERMS):
                        continue
                    a,b=geo_ranks[k]["target_range"]
                    descriptor=set(words(question[:a]+question[b:]))
                    ids=[j for j in ids if descriptor.intersection(words(text.iloc[j]))]
                    subject=names|FESTIVAL_TERMS
                    if name.startswith("geographic_joined"):
                        event_context=descriptor
                retrieved[name]=list(map(int,posts.post_id.iloc[ids]))
                matches=witnesses(ids,posts,published,limit,subject,idf,scores,dates,True,
                                  adjacent=True,event_context=event_context)
                profiles[k][name]=proposals(subject,matches,limit,historical_prior,False)
            for name in ("ticket_in_season",*(m for m,_ in geo_modes)):
                assert all(by_id[p]<=limit for _,_,refs in profiles[k][name] for p in refs)
        if use_bridge:
            bridge=targeted
            seeds=[]
            for witness in checked_rows.get("promised",[]):
                if witness.pid not in current_ids and witness.strength<.55:
                    continue
                context=[w for w in witness.names-names if w in idf and not w.isdigit()]
                if len(context)<2 or any(witness.pid==old.pid for old, _ in seeds):
                    continue
                terms=sorted(context,key=lambda w:(-idf[w],w))[:5]
                seeds.append((witness," ".join(terms)))
                if len(seeds)>=3:
                    break
            if seeds:
                traces=(sparse@vec.transform([phrase for _,phrase in seeds]).T).toarray()
                addition=[]
                for j,(seed,_) in enumerate(seeds):
                    timely=masked&(days>=np.datetime64(seed.published))
                    merged=scores+.49*traces[:,j]
                    for label in ("done","cancelled","postponed"):
                        possible=eligible[label]
                        possible=possible[timely[possible]&(traces[possible,j]>.04)]
                        addition.extend(rank(merged,possible,8))
                bridge=unique([*targeted,*addition])
            assert masked[bridge].all()
            bridges=witnesses(bridge,posts,published,asked,names,idf,scores,dates,True)
            profiles[k]["bridged"]=proposals(names,bridges,asked,prior[k],False)
            profiles[k]["bridged_pair"]=proposals(names,bridges,asked,prior[k],True)
            retrieved["bridged"]=list(map(int,posts.post_id.iloc[bridge]))
            if adjacent:
                local=witnesses(bridge,posts,published,asked,names,idf,scores,dates,True,adjacent=True)
                profiles[k]["adjacent"]=proposals(names,local,asked,prior[k],False)
                profiles[k]["adjacent_pair"]=proposals(names,local,asked,prior[k],True)
        rankings[k]=retrieved
    print("NTO_STATUS_SEARCH_READY",len(profiles),flush=True)

    arm_names=list(next(iter(profiles.values())))
    primary=("assertion","transition","bridged","bridged_pair") if use_bridge else ("assertion","transition")
    if adjacent:
        primary+=("adjacent","adjacent_pair")
    if ticket_dates:
        primary+=("ticket_at_query","ticket_at_reference")
    if dated_descriptors:
        primary+=("ticket_in_season","geographic_target","geographic_bridge","geographic_context")
    if joined_context:
        primary+=("geographic_joined_target","geographic_joined_bridge")
    if predicate_outcomes:
        primary+=("outcome_retrieved","outcome_targeted")
    gates=[(method,confidence,gap) for method in primary
           for confidence in (.34,.45,.56,.67,.78) for gap in (.018,.04,.075)]
    arms={mode:base.copy() for mode in (*arm_names,"guarded")}

    def pick(k,method,threshold=0.,gap=0.):
        if method.startswith("ticket_"):
            if prior[k]["answer"]=="postponed":
                return None
        elif prior[k]["answer"]!="promised":
            return None
        options=profiles[k][method]
        if not options:
            return None
        strength,label,refs=options[0]
        runner=options[1][0] if len(options)>1 else 0.
        if strength<threshold or strength-runner<gap:
            return None
        return dict(answer=label,evidence=refs)

    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    selected=[]
    for fit,held in folds:
        keys=train.index[fit].intersection(profiles)
        results=[]
        for _,valid in GroupKFold(3).split(keys,groups=groups.loc[keys]):
            gains=Counter()
            for k in keys[valid]:
                for gate in gates:
                    pred=pick(k,*gate)
                    if pred:
                        g=gold[k]
                        gains[gate]+=g["_w"]*(score.score_item(g,pred)["s"]-old_score[k]["s"])
            results.append(gains)
        usable=[g for g in gates if min(r[g] for r in results)>=0 and sum(r[g]>0 for r in results)>=2]
        gate=max(usable,key=lambda x:sum(r[x] for r in results)) if usable else None
        selected.append(gate)
        for k in q.index[held].intersection(profiles):
            for method,frame in arms.items():
                pred=pick(k,*gate) if method=="guarded" and gate else pick(k,method) if method!="guarded" else None
                if pred:
                    frame.loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))

    comparisons={}
    keys=train.index.intersection(profiles)
    eligible_keys=[k for k in keys if prior[k]["answer"]=="promised" and gold[k]["answer"] in ("done","cancelled","postponed")]
    for method in arm_names:
        correct={k for k in eligible_keys if any(a==gold[k]["answer"] for _,a,_ in profiles[k][method])}
        backed={k for k in correct if any(a==gold[k]["answer"] and refs and refs[0] in gold[k]["_G"]
                                           for _,a,refs in profiles[k][method])}
        comparisons[method]={"incorrect_promised":len(eligible_keys),"has_correct_state":len(correct),"has_correct_state_and_evidence":len(backed)}
    retrieval={method:sum(bool(set(rankings[k][method])&set(gold[k]["_G"])) for k in eligible_keys)
               for method in rankings[next(iter(rankings))]}
    report={"baseline":score.total(old_score.values()),"coverage":comparisons,"evidence_retrieval":retrieval,
            "gates":selected,"arms":{}}
    if ticket_dates:
        report["historical_cutoffs"]={part:sum(k in subset.index for k in cutoffs)
                                       for part,subset in (("train",train),("test",test))}
    for mode,frame in arms.items():
        results={}
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert all(by_id[int(p)]<=date.fromisoformat(subset.at[k,"asked_at"]) for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(positions))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            results[part]=dict(changes=int(out.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        scored={k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()}
        changes=defaultdict(lambda:np.zeros(2))
        for k,a in old_score.items():
            changes[groups[k]]+=a["w"]*np.array([scored[k]["s"]-a["s"],1.])
        blocks=np.array(list(changes.values()))
        resampled=blocks[np.random.default_rng(42).integers(len(blocks),size=(1200,len(blocks)))].sum(1)
        report["arms"][mode]=dict(S=score.total(scored.values()),status=score.total([scored[k] for k in keys]),
              CI=np.quantile(100*resampled[:,0]/resampled[:,1],[.025,.975]).tolist(),files=results)
    payload=json.dumps(profiles,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(payload)
    report["candidates_sha256"]=sha256(payload).hexdigest()
    payload=json.dumps(rankings,sort_keys=True).encode()
    (OUT/"rankings.json").write_bytes(payload)
    report["rankings_sha256"]=sha256(payload).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_STATUS_SEARCH_RESULT",json.dumps(report["coverage"]),{m:v["S"] for m,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
