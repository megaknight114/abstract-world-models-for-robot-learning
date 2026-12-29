"""Learning the observed consequences of a collision-checked MOVE.
Independent of the task policy. All labels come from the servo as actually executed."""
import numpy as np,json,sys,time,math,hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import cap,motion_data
torch.set_num_threads(1)
def feats(sc,o,k,ee,q,w):
 p=ee[:,:3];d=q-p;n=d.norm(dim=-1,keepdim=True)
 ref=torch.where(k[:,None].bool(),sc[:,1,:2],sc[:,0,:2])
 off=(q[:,:2]-ref)/.06
 near=sc[:,2:];diff=near[:,:,:2]-q[:,None,:2];mass=torch.exp(-60*diff.square().sum(-1,keepdim=True))
 around=(mass*torch.cat((diff,near[:,:,2:]),-1)).sum(1)
 u=q/ .275;a=p/ .275
 fit=(w[0]+n*w[1]+n.square()*w[2]+d[:,2:].abs()*w[3]+k[:,None]*w[4]).clamp(1,68)
 v=torch.cat((n/.30,d/.30,d/n.clamp_min(.005),u,a,u.square(),a.square(),cap.onehot(o,10),k[:,None].float(),sc[:,0,2:]/.10,off,off.norm(dim=1,keepdim=True),ref/.25,around/.10,mass.sum(1),cap.orientation(ee)*3,(ee[:,6:7]-ee[:,7:8])/.08,fit/35),1)
 return v.clamp(-5,5),fit
class Move(nn.Module):
 def __init__(self,dim):
  super().__init__();self.dim=dim
  self.f=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,6*9))
 def forward(self,x):
  out=self.f(x).view(len(x),6,9)
  # Arriving at the tolerance earlier than the control cap ends the servo. This probability is cumulative.
  prob=1-(-F.softplus(out[...,0])).cumsum(-1).exp()
  return prob,out[...,1],out[...,2:5],out[...,5:8],out[...,8].sigmoid()
def decode(pred,p,q,fit):
 prob,dt,hit,miss,lost=pred
 h=fit.new_tensor([10.,20.,30.,40.,50.,60.])[None]
 fast=torch.minimum(h,fit+dt*5).clamp_min(1)
 target=p[:,None]+(q-p)[:,None]*(h/fit).clamp_max(1)[:,:,None]
 return prob,fast,q[:,None]+.009*hit,target+.04*miss,lost
class Ensemble(nn.Module):
 def __init__(self,dim,n,weights):
  super().__init__();self.mods=nn.ModuleList(Move(dim) for _ in range(n))
  self.register_buffer('cost',torch.tensor(weights,dtype=torch.float))
 def forward(self,sc,o,k,ee,q):
  x,fit=feats(sc,o,k,ee,q,self.cost)
  y=[m(x) for m in self.mods]
  return decode(tuple(torch.stack(z).mean(0) for z in zip(*y)),ee[:,:3],q,fit)
def bce(p,t):return F.binary_cross_entropy(p.clamp(.000001,.999999),t,reduction='none')
def subloss(pred,actual,tau,obs,arr,lost,inhand):
 prob,cost,hit,miss,drop=pred
 goed=torch.where(arr.bool()[...,None],hit,miss)
 s=F.smooth_l1_loss((goed-actual)/.013,torch.zeros_like(actual),reduction='none').sum(-1)
 diff=F.smooth_l1_loss((cost-tau)/3,torch.zeros_like(tau),reduction='none')
 return ((s*.5+bce(prob,arr)+.35*diff*arr+bce(drop,lost)*inhand[:,None])*obs).sum()/obs.sum().clamp_min(1)
def prep(d,w,device):
 def tens(k,typ):return torch.as_tensor(d[k],device=device,dtype=typ)
 a,b,c,e,q=[tens(k,t) for k,t in zip(['sc','obj','k','ee','q'],[torch.float,torch.long,torch.long,torch.float,torch.float])]
 x,fit=feats(a,b,c,e,q,w)
 return [x,e[:,:3],q,fit]+[tens(k,torch.float) for k in 'actual tau observed arrived lost inhand'.split()]
def criterion(m,v):
 x,p,q,fit,*rest=v
 return subloss(decode(m(x),p,q,fit),*rest)
def metric(pred,v):
 prob,fast,hit,miss,lost=pred
 _,p,q,fit,pos,tau,obs,arr,drop,holding=v
 h=prob.new_tensor([10,20,30,40,50,60])[None]
 est=prob*fast+(1-prob)*h
 dest=prob[...,None]*hit+(1-prob[...,None])*miss
 nominal=p[:,None]+(q-p)[:,None]*(h/fit).clamp_max(1)[:,:,None]
 out={}
 for j in range(6):
  good=obs[:,j].bool();c=(good&holding.bool())
  mm=lambda z:float(z[:,j][good].mean())
  out[str(10*j+10)]=dict(n=int(good.sum()),actual=mm(arr),pred=mm(prob),brier=mm((arr-prob).square()),const=float(arr[:,j][good].var(unbiased=False)),base_step_mae=mm((torch.minimum(h,fit)-tau).abs()),step_mae=mm((est-tau).abs()),baseline_mm=mm((nominal-pos).norm(dim=2))*1000,error_mm=mm((dest-pos).norm(dim=2))*1000,drop_n=int(c.sum()),loss_rate=float(drop[:,j][c].mean()) if c.any() else None,loss_prob=float(lost[:,j][c].mean()) if c.any() else None)
 return out
def fit(tr,dev,tag,seed=561,steps=1800,n=2):
 device='cuda' if torch.cuda.is_available() else 'cpu'
 torch.manual_seed(seed);s=time.time();train=motion_data.load(tr);valid=motion_data.load(dev)
 assert not set(train['group'])&set(valid['group'])
 weights=json.load(open(tag+'_kin.json'))['weights']
 w=torch.tensor(weights,device=device,dtype=torch.float)
 u=prep(train,w,device);v=prep(valid,w,device)
 dim=u[0].shape[1];ens=Ensemble(dim,n,weights).to(device)
 iters=[]
 for m in ens.mods:
  opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.002)
  best=1.e8
  for i in range(steps):
   if i in (int(steps*.6),int(steps*.85)):opt.param_groups[0]['lr']*=.32
   ix=torch.randint(len(u[0]),(256,),device=device)
   loss=criterion(m,[z[ix] for z in u])
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
   if (i+1)%50==0 or i==steps-1:
    with torch.no_grad():
     val=float(criterion(m,v))
     if val<best:
      best=val;state={k:z.clone() for k,z in m.state_dict().items()};at=i+1
  m.load_state_dict(state);iters.append(at)
  print('validation',best,'step',at,'wall',round(time.time()-s,2),flush=True)
 with torch.inference_mode():
  pred=ens(*[torch.as_tensor(valid[k],device=device,dtype=t) for k,t in zip('sc obj k ee q'.split(),[torch.float,torch.long,torch.long,torch.float,torch.float])])
  stats=metric(pred,v)
 result=dict(train=tr,dev=dev,train_moves=len(u[0]),validation_moves=len(v[0]),iters=iters,n=n,seed=seed,landings=len(train['land']),metrics=stats)
 for j,z in stats.items():print(j,*(f'{k}={z[k]:.4g}' for k in ('actual','pred','brier','const','base_step_mae','step_mae','baseline_mm','error_mm')))
 out=Path(tag+'_motion.pt')
 torch.save(dict(dim=dim,n=n,weights=weights,state={k:x.cpu() for k,x in ens.state_dict().items()}),out.with_suffix('.tmp'));out.with_suffix('.tmp').replace(out)
 result.update(seconds=time.time()-s,sha=hashlib.sha256(out.read_bytes()).hexdigest())
 Path('reports',tag+'_motion.json').write_text(json.dumps(result,indent=1,allow_nan=False))
def load(tag,device):
 z=torch.load(tag+'_motion.pt',map_location='cpu',weights_only=True)
 m=Ensemble(z['dim'],z['n'],z['weights'])
 m.load_state_dict(z['state'])
 return m.to(device).eval().requires_grad_(False),None
if __name__=='__main__':fit(*sys.argv[1:4])
