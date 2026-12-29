"""Build observed snapshots of the translation primitive on training trajectories, including stalls.
Fit/validation labels here are possible because the outer loop runs in the original simulator."""
from scene import *
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,sys
def parse(path):
 r=json.loads(path.read_text());j=r['job'];o=VOC.index(r['target'])
 f=path.with_suffix('.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r['hash']
 with np.load(f) as z:
  flag=z['flags'];x=z['xyz'];e=z['ee']
 held=np.convolve(((x[:,o,2]-x[0,o,2]>.04)&flag[:,1]).astype(int),np.ones(3,dtype=int))[:len(flag)]==3
 moves=[];land=[]
 for event,m in zip((z for z in r['trace'] if z['action']=='MOVE'),r['moves'],strict=True):
  a=m['t0'];b=m['end'];k=int(m['hold']);q=np.array(event['point'],dtype='f')
  assert a==event['t'] and b>a and abs(m['err']-np.linalg.norm(q-e[b,:3]))<1.e-5
  s=assemble(matrix(j['task'],x[a,ids(j['task']),:2]),o)
  if k:s[0,:2]=e[a,:2]
  # No interpolation of unobserved states. An early servo stop at 9 mm is absorbing.
  t=np.arange(10,61,10);st=np.minimum(a+t,b)
  full=(a+t<=b)|(m['err']<.009)
  tau=st-a
  arrived=np.linalg.norm(e[st,:3]-q,axis=1)<.009
  lost=(held[a]&~held[st])&~flag[st,0]
  if full.any():
   moves.append((j['layout'],s,o,k,e[a],q,e[st,:3],tau,full,arrived,lost,int(held[a])))
 for z in r['branches']:
  if z['stage']:continue
  a=z['t0'];b=z['end']
  if held[a]:continue
  for h in range(1,7):
   t=a+10*h
   if t<=b and held[t]:
    offset=e[t].copy();offset[:2]-=x[a,o,:2]
    land.append([o,h,*offset,*x[a,o,:2],*x[a,10,:2]])
 return moves,land
def build(tag):
 src=json.load(open('plans/'+tag+'.json'))
 files=[Path('runs',tag,r['id']+'.json') for r in src]
 assert len(files) and len(files)==len(set(files))
 with ThreadPoolExecutor(12) as ex:items=list(ex.map(parse,files))
 mv=[v for m,l in items for v in m];ld=[v for m,l in items for v in l]
 keys='group sc obj k ee q actual tau observed arrived lost inhand'.split()
 x={k:np.stack(v) for k,v in zip(keys,zip(*mv),strict=True)}
 x['land']=np.array(ld,dtype='f').reshape(-1,14)
 p=Path('samples')/(tag+'_travel.npz')
 with p.with_suffix('.tmp').open('wb') as f:np.savez(f,**x)
 p.with_suffix('.tmp').replace(p)
 print(tag,'moves',len(mv),'landings',len(ld),'observed',x['observed'].sum(0),'arrived',(x['observed']&x['arrived']).sum(0),'lost',(x['observed']&x['lost']).sum(0),flush=True)
def load(tags):
 ds=[]
 for t in tags.split('+'):
  with np.load(Path('samples')/(t+'_travel.npz')) as f:ds.append(dict(f))
 return {n:np.concatenate([d[n] for d in ds]) for n in ds[0]}
if __name__=='__main__':
 for t in sys.argv[1:]:build(t)
