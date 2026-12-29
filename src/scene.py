"""Shared object-centric world. Metres. No task-dependent routes, heights or clocks."""
from director import NAMES
import numpy as np, json,hashlib
from pathlib import Path
VOC=NAMES+['basket']
ASSET=json.load(open('assets.json'))
SIZE=np.array([ASSET['dims'][n][:3] for n in VOC],dtype=np.float32)
DIMS=np.array([ASSET['dims'][n] for n in VOC],dtype=np.float32)
LANG=[v['language'] for v in json.load(open('tasks.json'))]
LAYOUT={int(i):[VOC.index(k) for k in v] for i,v in ASSET['layouts'].items()}
LOW=np.array([-.25,-.33,.018]); HIGH=np.array([.22,.337,.34])
def ids(i):return np.array(LAYOUT[int(i)])
def bounds(i):
 a=ids(i);w=SIZE[a].copy()
 # Use the object footprint stored in the asset catalogue to reject initial intersections only.
 if 370<=i<380:
  k=VOC[a[0]]
  for name,v in ASSET['all_shapes'].items():
   if name.endswith('_'+k+'_1'):w[0]=v
 return w
def sample(i,seed):
 # Independent placements for target and decoys. Index order affects neither region nor pose prior.
 rng=np.random.default_rng(seed)
 s=bounds(i)
 for _ in range(25):
  xy=np.zeros((7,2))
  xy[1]=rng.uniform([-.146,.175],[.146,.287])
  done=[1]
  for k in rng.permutation([0,2,3,4,5,6]):
   c=rng.uniform([-.217,-.279],[.19,.118],(80,2))
   free=(np.abs(c[:,None]-xy[done])>((s[k,:2]+s[done,:2])/2+.031)).any(-1).all(-1)
   if not free.any():break
   xy[k]=c[free.argmax()];done.append(k)
  if len(done)==7:return xy
 raise RuntimeError('packing')
def matrix(i,xy):
 v=np.full((11,2),np.nan,np.float32);v[ids(i)]=xy;return v
def scene_hash(i,xy):
 # Ignore object ordering; quantize to 5 mm.
 return hashlib.sha256(np.rint(np.nan_to_num(matrix(i,xy),nan=3.)*200).astype('<i2').tobytes()).hexdigest()
def assemble(xy,target):
 # canonical form: reference object, container, five most confident distractors
 idx=[target,10]+[k for k in range(10) if k!=target and np.isfinite(xy[k]).all()]
 assert len(idx)==7 and np.isfinite(xy[idx]).all()
 return np.c_[xy[idx],SIZE[idx]].astype(np.float32)
def scene_for(i,target,seed):return assemble(matrix(i,sample(i,seed)),target)
def boxes(s,held):
 # Minkowski sums with two fingers, palm and held object. Basket modelled by its outer box.
 obs=s[int(held):];lo=obs[:,:2]-.5*obs[:,2:4];hi=obs[:,:2]+.5*obs[:,2:4]
 fingers=[([0,-.049,.018],[.012,.011,.03]),([0,.049,.018],[.012,.011,.03]),([0,0,.077],[.031,.092,.041])]
 if held:fingers=[([0,0,.02],[.015,.045,.03]),([0,0,.077],[.031,.092,.041]),([0,0,-.012],s[0,2:]*.5)]
 centers=np.array([r[0] for r in fingers])[:,None,:]
 sizes=np.array([r[1] for r in fingers])[:,None,:]
 bot=np.c_[lo,np.zeros(len(lo))][None]-centers-sizes
 top=np.c_[hi,obs[:,-1]][None]-centers+sizes
 return bot.reshape(-1,3),top.reshape(-1,3)
def allowed(p,q,bs):
 # Slab test including the swept payload. If noisy estimates overlap at the start permit egress.
 lo,hi=bs
 p,q=np.broadcast_arrays(np.asarray(p),np.asarray(q))
 d=q-p
 z=np.where(np.abs(d)<1e-9,1e-9,d)[...,None,:]
 t1=(lo-p[...,None,:])/z;t2=(hi-p[...,None,:])/z
 enters=np.minimum(t1,t2).max(-1);leaves=np.maximum(t1,t2).min(-1)
 blocked=(leaves>0)&(enters<1)&(enters<=leaves)&((enters>=-1e-6)|(leaves>=1))
 return ~blocked.any(-1)&(q>=LOW).all(-1)&(q<=HIGH).all(-1)
def route(p,q,bs,rng):
 # Calibration / search baseline only. Generic probabilistic roadmap; never called by PPO.
 from scipy.sparse.csgraph import dijkstra
 if allowed(p,q,bs):return [q]
 if not allowed(q,q,bs):return []
 nodes=np.stack([p,q,*rng.uniform(LOW,HIGH,(52,3))])
 ok=allowed(nodes[:,None],nodes[None],bs)
 dist=np.linalg.norm(nodes[:,None]-nodes[None],axis=2)*ok
 _,prev=dijkstra(dist,directed=True,indices=0,return_predecessors=True)
 idx=1;path=[]
 while idx>0:
  path.append(nodes[idx]);idx=prev[idx]
 return path[::-1] if idx==0 else []
def intervention(s,held,p,rng,scale):
 # Experimental design, not a deployment policy. Mixed depth strata in admissible workspace.
 bs=boxes(s,held)
 c=np.zeros((128,3));c[:,:2]=s[int(held),:2]+rng.normal(0,scale,(128,2));c[:,2]=rng.uniform(LOW[2],HIGH[2],len(c))
 valid=allowed(c,c,bs)
 # Stratify training interventions by geometric free space; deployment never calls this.
 pool=c[valid]
 if len(pool) and rng.random()<.78:
  pool=pool[np.argsort(pool[:,2])]
  start=int((rng.random()**2)*.48*len(pool))
  pool=pool[start:]
 for v in pool[:4]:
  result=route(p,v,bs,rng)
  if result:return result
 return []
