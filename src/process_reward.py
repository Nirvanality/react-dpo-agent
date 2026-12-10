"""Learned probability of a useful next retrieval action. No reference labels at inference."""
import math
import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from .passage_policy import document, evidence, parse, ranking, support_titles

STOPWORDS=set("a an the of on for to in and or by is are was were be it this that with from who what when how which both did does have had film movie name".split())


def words(s):
    return [w for w in re.findall(r"[^\W_]+",s.casefold()) if w not in STOPWORDS]


def overlaps(title, text, frequencies, n):
    a,b=words(title),words(text)
    sa,sb=set(a),set(b)
    idf=lambda w:1+math.log((n+1)/(1+frequencies[w]))
    numerator=sum(idf(t) for t in sa&sb)
    grams=set(zip(a,a[1:]))
    return [float(bool(title) and title.casefold() in text.casefold()),len(sa&sb)/max(1,len(sa)),
            numerator/max(1.,sum(idf(t) for t in sa)),len(sa&sb)/max(1,len(sa|sb)),
            len(grams&set(zip(b,b[1:])))/max(1,len(grams))]


def features(item,opened):
    titles=[t for t,_ in item["docs"]]
    df=Counter(w for t in titles for w in set(words(t)))
    text=" ".join(item["docs"][i][1][:1400] for i in opened)
    q=item["question"]
    local=[]
    for i,t in enumerate(titles):
        primary=re.split(r"\s*\(",t,maxsplit=1)[0]
        qmatch=overlaps(primary,q,df,len(titles))
        link=overlaps(primary,text,df,len(titles)) if text else [0.]*5
        local.append([*qmatch,*link, float(i in opened),len(words(t))/8,
                      float(t.casefold() in q.casefold()),float(bool(text) and t.casefold() in text.casefold())])
    fresh=[x for i,x in enumerate(local) if i not in opened]
    ranked=sorted([max(x[2],x[7]) for x in fresh],reverse=True)+[0.,0.]
    old=[local[i][2] for i in opened]
    shared=[len(opened)/4, len(titles)/10, ranked[0],ranked[1],sum(old)/max(1,len(old)),
            float(any(v[0] for v in fresh)),float(any(v[5] for v in fresh)),float(q.lstrip().lower().startswith(("are ","were ","did ","do ","is ","was ")))]
    # Last row corresponds to STOP. Every other row uses only the title of the candidate.
    return np.asarray([[0.,*v,*shared] for v in local]+[[1.,*([0.]*14),*shared]],dtype=np.float32)


def labelled_states(row):
    item=document(row)
    gold=support_titles(row)
    rank=ranking(item)
    good=[i for i in rank if item["docs"][i][0] in gold]
    bad=[i for i in rank if item["docs"][i][0] not in gold]
    if len(good)!=2 or len(bad)<2:
        return []
    a,b=good
    c,d=bad[:2]
    return [[],[a],[b],[a,b],[c],[a,c],[c,d],[c,b,a]]


def labels(item,opened,gold):
    return [int(i not in opened and t in gold) for i,(t,_) in enumerate(item["docs"])]+[
            int(gold<={item["docs"][i][0] for i in opened})]


def fit_network(x,y,weights,seed=42):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x=np.asarray(x,dtype=np.float32)
    mean=x.mean(0)
    scale=x.std(0).clip(.05)
    inputs=torch.from_numpy((x-mean)/scale)
    targets=torch.tensor(y,dtype=torch.float32)
    weight=torch.tensor(weights,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(inputs.shape[1],24),nn.Tanh(),nn.Linear(24,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.015)
    for _ in range(180):
        logits=model(inputs).flatten()
        loss=nn.functional.binary_cross_entropy_with_logits(logits,targets,weight=weight,reduction="sum")/weight.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    def values(x):
        return x.detach().numpy().tolist()
    return dict(mean=mean.tolist(),scale=scale.tolist(),w1=values(model[0].weight),b1=values(model[0].bias),
                w2=values(model[2].weight[0]),b2=values(model[2].bias)[0])


class ProcessReward:
    def __init__(self,parameters):
        self.p={k:np.asarray(v) for k,v in parameters.items()}

    def predict(self,x):
        p=self.p
        z=(np.asarray(x)-p["mean"])/p["scale"]
        logits=np.tanh(z@p["w1"].T+p["b1"])@p["w2"]+p["b2"]
        return 1/(1+np.exp(-np.clip(logits,-40,40)))

    def scores(self,item,opened):
        return self.predict(features(item,opened)).tolist()


def action_slot(reply,n):
    kind,index=parse(reply,n)
    return index if kind=="open" else (n if kind=="stop" else None)


def choose(scores,opened,proposal,bonus):
    n=len(scores)-1
    proposed=action_slot(proposal,n)
    available=[i for i in range(n+1) if i not in opened]
    k=max(available,key=lambda i:scores[i]+(bonus if proposed==i else 0.))
    return "STOP" if k==n else f"OPEN {k+1}"

