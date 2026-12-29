"""Evaluate identical Kimi intents with frozen planners. No simulator predicates or actions from old policies."""
from functools import lru_cache
import torch
from abstract import Interface, categorical
from learn import loadpi
from perception import load as perception,wt,tensor,decode
from samples import kin
from director import decide
from scene import *
@lru_cache(maxsize=12)
def models(tag,pi,level=None):
 if pi:
  net,q,M,without=loadpi(pi)
  assert tag==q
 else:net=None;M=32;without=False
 return *perception(tag),Interface(tag,M=M,level=level),net,without
def state(e):
 return torch.as_tensor(np.asarray(e.ee[-1])[None,:],dtype=torch.float32)
def hand(e,rel):
 e.observe_w()
 x=rel(wt([e.wrist[-1]]),torch.from_numpy(kin(e.ee,e.t)[None]))[0].sigmoid().numpy()
 return x.tolist()
@torch.no_grad()
def observe(e,mm,rel):
 img=e.scan()
 probs=hand(e,rel)
 heat,z=mm(tensor(img[None]))
 loc=decode(heat,0)[0];conf=z[0].sigmoid().numpy()
 return loc,conf,probs
def identify(e,probs):
 # Kimi grounds the referent once from the original text. The relation detector queries that referent.
 empty,stamp=decide(e.r.lang)
 if not empty or empty['object'] not in VOC[:-1]:return None,stamp
 name=empty['object']
 return decide(e.r.lang,name if probs[0]>=.5 and probs[0]>=probs[1] else None,name if probs[1]>=.5 and probs[1]>probs[0] else None)
def estimated(loc,conf,item):
 # Six merchandise instances + basket in this benchmark. Presence is inferred, no scene metadata.
 p=loc.copy()
 ix=np.argsort(-conf[:10])
 keep={item,*[a for a in ix if a!=item][:5]}
 for i in range(10):
  if i not in keep:p[i]=np.nan
 return assemble(p,item)
def evaluate(api,net,without,s,o,k,e,gen):
 x=torch.tensor(s[None]);o=torch.tensor([o]);k=torch.tensor([int(k)]);ee=state(e);b=torch.tensor([e.limit-e.t],dtype=torch.float32)
 a=api.actions(x,o,k,ee,b,gen,without)
 g,h,v,dead,q,c,probs=a
 if dead.item():return ('STOP',None,None,{})
 if net is not None:
  logits,value=net(g,h,v)
  act=int(categorical(logits,gen).item())
  aux=dict(choice=act,value=float(value.item()),p=probs[0].tolist(),valid=int(v.sum()),max_c=float(h[0,:api.M,-1][v[0,:api.M]].max()) if v[0,:api.M].any() else None)
  if act<api.M:
   return ('MOVE',q[0,act].numpy(),None,aux)
  return ('CALL',None,10*(act-api.M+1),aux)
 # Diagnostic only. Optimize a single open-loop call (including the zero-move option).
 cp=torch.cat([h[0,:api.M,8:14],probs],0)
 costs=torch.cat([c[0,:api.M],c.new_zeros(1)])[:,None]+api.T[None]
 valid=torch.cat([v[0,:api.M],torch.ones(1,dtype=torch.bool)])[:,None]&(costs<=b[0])
 scores=cp.masked_fill(~valid,-torch.inf);j=int(scores.flatten().argmax())
 z,t=divmod(j,6)
 return ('SEARCH',None if z==api.M else q[0,z].numpy(),10*(t+1),dict(choice=z,p=probs[0].tolist(),expected=float(scores[z,t]),valid=int(v.sum())))
@torch.no_grad()
def action(mm,rel,api,net,without,s,obj,k,e,gen):
 return evaluate(api,net,without,s,obj,k,e,gen)
@torch.no_grad()
def cached_hand(e,rel):return hand(e,rel)
def execution(e):
 j=e.j;method=j['method'];pi=j.get('policy','')
 mm,rel,api,net,without=models(j['model'],pi,j.get('level'))
 gen=torch.Generator().manual_seed(j['draw'])
 while not e.stop:
  t0=e.t
  if e.limit-e.t<10:e.reason='insufficient_steps';break
  loc,conf,probs=observe(e,mm,rel)
  intent,stamp=identify(e,probs)
  e.log('ANCHOR',intent=intent,key=stamp,relations=probs,loc=loc.tolist(),conf=conf.tolist())
  if not intent:e.reason='intent_error';break
  if intent['verb']=='STOP':e.reason='stop';break
  name=intent['object']
  if name not in VOC[:-1]:e.reason='invalid_object';break
  o=VOC.index(name);skill=intent['verb']
  if skill not in ('PICK','PLACE_IN'):e.reason='unsupported_intent';break
  k=int(skill=='PLACE_IN')
  s=estimated(loc,conf,o)
  while not e.stop:
   if e.limit-e.t<10:e.reason='insufficient_steps';break
   if method=='kimi':mode,pt,T,extra='CALL',None,10,{}
   else:mode,pt,T,extra=action(mm,rel,api,net,without,s,o,k,e,gen)
   e.log('DECIDE',kind=mode,stage=k,item=name,**extra)
   if mode=='STOP':e.reason='no_legal_action';break
   if pt is not None:
    # Revalidate the collision check in a separate implementation before dispatch.
    if not allowed(e.ee[-1][:3],pt,boxes(s,k)):
     e.reason='geometry_disagreement';break
    reached=e.move(pt,k,60-(e.t-t0))
    if e.stop:break
    if not reached or (e.t-t0)>=60:break
    if k and cached_hand(e,rel)[0]<.5:break
   if T is not None:
    start=e.t
    yield from e.call(name,skill,T)
    e.branch.append(dict(t0=start,end=e.t,stage=k,item=name,requested=T,kimi=stamp))
    break
  if e.t==t0 and not e.stop:raise RuntimeError('zero-cost loop')
@torch.no_grad()
def proposal(e,s,b):
 # Exploratory calibration at a frozen pilot policy's own handoff locations, without reading its outputs as labels.
 j=e.j;mm,rel,api,net,without=models(j['model'],j['policy'])
 gen=torch.Generator().manual_seed(j['draw']+b)
 o=VOC.index(e.getstate())
 t=e.t
 while not e.stop and e.t-t<60:
  obs=observe(e,mm,rel)
  visible=estimated(obs[0],obs[1],o)
  mode,pt,T,extra=evaluate(api,net,without,visible,o,b,e,gen)
  e.log('PROBE',kind=mode,stage=b,**extra)
  if pt is None:
   return None,T
  if not allowed(e.ee[-1][:3],pt,boxes(visible,b)):return None,None
  if not e.move(pt,b,60-(e.t-t)):break
 return None,None
