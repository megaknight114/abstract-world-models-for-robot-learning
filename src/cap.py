"""Capability models trained from original simulator events only."""
from scene import *
import torch
from torch import nn
import torch.nn.functional as F
from samples import loadset
import time,sys
torch.set_num_threads(1)
def array(v,device='cpu'):return torch.as_tensor(v,device=device,dtype=torch.float)
def onehot(x,n):return (torch.arange(n,device=x.device)==x[...,None]).float()
def orientation(ee):
 # Rotation of end axis encoded by its axis-angle vector with consistent sign (principal chart).
 v=ee[:,3:6];return torch.where(v[:,:1]<0,-v,v)-v.new_tensor([3.14,0.,0.])
def features(sc,o,k,ee,level):
 # sc[N,7,5] with source and destination slots that follow semantic arguments
 a=onehot(o,10)
 b=k[:,None].float()
 ref=torch.where(b.bool(),sc[:,1,:2],sc[:,0,:2])
 x=[a,b]
 if level>0:
  v=(ee[:,:2]-ref)/.05
  w=ee[:,2:3];sz=sc[:,0,2:];h=sz[:,2:]
  x.extend([sz/.1,v,v.abs(),v.norm(dim=1,keepdim=True),(w-.15)/.1,(w-h)/.1,(ee[:,6:7]-ee[:,7:8])/.08,orientation(ee)*3])
 if level>1:
  d=sc[:,2:,:2]-ref[:,None,:]
  # Local smooth occupancy moments; invariant to permutation of distractor indices.
  mass=torch.exp(-60*d.square().sum(-1,keepdim=True))
  hist=(mass*torch.cat([d/.10,sc[:,2:,2:]/.10],-1)).sum(1)
  x.extend([hist,mass.sum(1),mass.amax(1),ref/.25])
 return torch.cat(x,1).clamp(-6.,6.)
class C(nn.Module):
 def __init__(self,dim):
  super().__init__()
  self.dim=dim
  self.net=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,12))
 def forward(self,x):
  k=x[:,10:11]
  z=self.net(x)
  # PICK measures a terminal event. PLACE_IN is a cumulative first-hit probability.
  q=1-(1-z[:,6:].sigmoid()).cumprod(-1)
  return torch.where(k.bool(),q,z[:,:6].sigmoid())
class Ensemble(nn.Module):
 def __init__(self,level,n,dim):
  super().__init__();self.level=level;self.mods=nn.ModuleList([C(dim) for _ in range(n)])
 def forward(self,sc,o,k,ee):
  x=features(sc,o,k,ee,self.level)
  return torch.stack([m(x) for m in self.mods],0).mean(0)
def load(path,device='cpu'):
 w=torch.load(path+'.pt',map_location='cpu',weights_only=True)
 m=Ensemble(w['level'],w['n'],w['dim']);m.load_state_dict(w['weights']);return m.to(device).eval().requires_grad_(False)
def data(tag):
 return loadset(tag,'sc ee obj k target group br motion land')
def mask(d,groups):
 return {k:v[np.isin(d['group'],groups)] if k not in ['motion','land'] else v for k,v in d.items()}
def xy(d,level,device):
 a,b,c,h=[torch.as_tensor(d[k],device=device) for k in ['sc','obj','k','ee']]
 x=features(a,b,c,h,level);y=array(d['target'],device)
 return x,y
def score(d,p):
 t=d['target'];out={}
 for key,b in [('all',np.ones(len(t),bool)),('pick',d['k']==0),('place',d['k']==1)]:
  v=(t>=0)&b[:,None]
  if not v.any():continue
  a=p[v];y=t[v]
  bins=[(a>=l/10)&(a<(l+1)/10 if l<9 else a<=1) for l in range(10)]
  out[key]=dict(calls=int(b.sum()),n=len(a),rate=float(y.mean()),mean=float(a.mean()),brier=float(np.mean((y-a)**2)),ece=sum(float(abs(np.sum(y[z]-a[z]))/len(a)) for z in bins))
 # Same horizon selection: compare only fully-observed branches at matched starts, one vote per layout.
 for h in (2,3,5):
  blocks=[]
  for seed in np.unique(d['group']):
   i=np.where((d['group']==seed)&(d['k']==0)&(t[:,h]>=0))[0]
   if len(i)>1:blocks.append([t[i[p[i,h].argmax()],h],t[i,h].mean(),t[i,h].max()])
  if blocks:out['rank_'+str((h+1)*10)]=dict(n=len(blocks),selected_mean_best=np.mean(blocks,0).tolist())
 return out
def fit(d,v,tag,level,device,seed=23,n=3):
 torch.manual_seed(seed)
 x,y=xy(d,level,device);vx,vy=xy(v,level,device)
 m=Ensemble(level,n,x.shape[1]).to(device);iters=[]
 bmask=vy>=0
 for rep,net in enumerate(m.mods):
  opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005)
  best=1.e9
  for step in range(600):
   if step in (330,510):opt.param_groups[0]['lr']*=.25
   b=torch.randint(len(x),(192,),device=device)
   u=net(x[b]);z=y[b];loss=(F.binary_cross_entropy(u,z.clamp_min(0),reduction='none')*(z>=0)).mean()
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   if step%25==24:
    with torch.no_grad():
     err=((net(vx)-vy)**2)[bmask].mean().item()
     if err<best:
      best=err;weights={k:w.clone() for k,w in net.state_dict().items()};beststep=step
  net.load_state_dict(weights);iters.append(beststep)
 m.eval()
 with torch.no_grad():prob=torch.stack([q(vx) for q in m.mods]).mean(0).cpu().numpy()
 res=score(v,prob)
 res['iters']=iters;res['train_entries']=len(x)
 torch.save(dict(n=n,level=level,dim=x.shape[1],weights={k:z.cpu() for k,z in m.state_dict().items()}),tag+'.pt')
 return res
def motion(d,tag):
 m=d['motion'];m=m[m[:,6]<.015]
 x=np.stack([np.ones(len(m)),m[:,3],m[:,3]**2,np.abs(m[:,2]),m[:,4]],1)
 y=m[:,5];w=np.linalg.lstsq(x,y,rcond=1.e-6)[0]
 # Current and hypothetical proprioception match the measured reference frames.
 ref=[]
 for k in (0,1):
  f=d['k']==k
  a=d['ee'][f].copy()
  a[:,3:6]*=np.where(a[:,3:4]<0,-1.,1.)
  ref.append(np.median(a[:,3:],0).tolist())
 state=dict(landing=np.median(d["land"],axis=0)[:3].tolist(),weights=w.tolist(),mae=float(np.mean(abs(x@w-y))),pose=ref,n=len(x))
 Path(tag+'_kin.json').write_text(json.dumps(state,indent=1));return state
if __name__=='__main__':
 device='cuda' if torch.cuda.is_available() else 'cpu';t0=time.time()
 tr,dev,tag=sys.argv[1:4]
 d=data(tr);v=data(dev);assert not set(d['group'])&set(v['group'])
 if len(sys.argv)>4:
  groups=np.unique(d['group'])
  d=mask(d,groups[:int(sys.argv[4])])
 r=dict(train=tr,dev=dev,motion=motion(d,tag))
 for l in (0,1,2):
  r[str(l)]=fit(d,v,tag+'_c'+str(l),l,device)
  print(tag,l,r[str(l)],time.time()-t0,flush=True)
 r['chosen']=min([1,2],key=lambda l:r[str(l)]['all']['brier'])
 Path('reports/'+tag+'_cap.json').write_text(json.dumps(r,indent=2))
