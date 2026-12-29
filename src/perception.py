"""Learned inverse scene from calibrated images, and target-conditional sensor model."""
from scene import *
import torch
from torch import nn
import torch.nn.functional as F
from spatial import grid,tensor,decode,targets
from signals import load as base
from samples import loadset
import sys,time
torch.set_num_threads(1)
class Maps(nn.Module):
 def __init__(self):
  super().__init__();self.heat=base('adapt.pt')
  self.presence=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,11))
 def forward(self,x):
  logit=self.heat(x).flatten(2)
  return logit,self.presence(torch.cat([logit.amax(-1),logit.mean(-1)],1))
class Relation(nn.Module):
 def __init__(self):
  super().__init__()
  self.w=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.SiLU(),nn.Conv2d(16,24,3,2,1),nn.SiLU(),nn.Conv2d(24,32,3,2,1),nn.SiLU(),nn.Conv2d(32,32,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(512,32))
  self.p=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,32))
  self.fc=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))
 def forward(self,x,p):
  return self.fc(torch.cat([self.w(x),self.p(p)],1))
def save(name,m):
 torch.save({k:v.cpu() for k,v in m.state_dict().items()},name+'.pt')
def load(tag):
 a,b=Maps(),Relation()
 for m,s in [(a,'map'),(b,'rel')]:
  m.load_state_dict(torch.load(tag+'_'+s+'.pt',weights_only=True,map_location='cpu'));m.eval().requires_grad_(False)
 return a,b
def wt(x):
 return torch.as_tensor(np.asarray(x)).permute(0,3,1,2).float()/128.-1.
def fitmaps(tr,dev,tag,device):
 print('maps',tr,dev,flush=True)
 m=Maps().to(device);track=[]
 def prep(key):
  d=loadset(key,'img loc initial imgname')
  x=tensor(d['img']).to(device);loc=d['loc']
  y=torch.tensor(loc)
  mask=y.isfinite().all(-1)
  # Object under sustained manipulation can be invisible in the rectified table view.
  t=targets(y.nan_to_num(),0)
  return x,t.to(device),mask.float().to(device),loc,d['initial'],d['imgname']
 x,g,p,*_=prep(tr);vx,vg,vp,loc,initial,names=prep(dev)
 print('data',x.shape,vx.shape)
 opt=torch.optim.AdamW([{'params':m.heat.parameters(),'lr':.0007},{'params':m.presence.parameters(),'lr':.003}])
 best=1e10
 for epoch in range(13):
  if epoch in [8,11]:
   for group in opt.param_groups:group['lr']*=.35
  m.train()
  for ix in torch.randperm(len(x),device=device).split(96):
   z,l=m(x[ix])
   loss=-((g[ix]*F.log_softmax(z,-1)).sum(-1)*p[ix]).sum()/p[ix].sum()+.25*F.binary_cross_entropy_with_logits(l,p[ix])
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  m.eval()
  with torch.no_grad():
   rows=[m(u) for u in vx.split(128)]
   z,l=[torch.cat(q).cpu() for q in zip(*rows)]
   err=np.linalg.norm(decode(z,0)-loc,axis=-1)*1000
   e=err[np.arange(len(names)),names];e0=e[initial]
   a=dict(epoch=epoch,object_mae=float(np.nanmean(err[:,:10])),basket_mae=float(np.nanmean(err[:,-1])),initial_median=float(np.nanmedian(e0)),initial_p90=float(np.nanpercentile(e0,90)),initial_failure20=float(np.mean(e0>20)),presence_err=float(((l>0)!=vp.cpu()).float().mean()))
   score=a['initial_p90']+.25*a['object_mae']+a['basket_mae']+50*a['presence_err']
   track.append(a)
   if score<best:best=score;save(tag+'_map',m);bestrow=a
   print('E',a)
 return dict(best=bestrow,track=track,n=len(x),validation=len(vx))
def fitrel(tr,dev,tag,device):
 m=Relation().to(device)
 def prep(key):
  d=loadset(key,'wrist prop hand')
  return wt(d['wrist']).to(device),torch.tensor(d['prop'],device=device),torch.tensor(d['hand'],device=device)
 x,p,y=prep(tr);vx,vp,vy=prep(dev)
 opt=torch.optim.AdamW(m.parameters(),lr=.002);best=1e10;track=[]
 for epoch in range(16):
  if epoch in [10,14]:opt.param_groups[0]['lr']*=.33
  m.train()
  for ix in torch.randperm(len(x),device=device).split(192):
   pred=m(x[ix],p[ix])
   loss=F.binary_cross_entropy_with_logits(pred,y[ix])
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  m.eval()
  with torch.no_grad():
   u=torch.cat([m(f,k) for f,k in zip(vx.split(192),vp.split(192))]).sigmoid()
   brier=((u-vy)**2).mean(0);score=float(brier[:2].sum())
   a=dict(epoch=epoch,brier=brier.tolist(),fn=((u<.5)&(vy>0)).sum(0).tolist(),fp=((u>=.5)&(vy==0)).sum(0).tolist(),positive=vy.sum(0).tolist());track.append(a)
   if score<best:best=score;save(tag+'_rel',m);bestrow=a
   print('rel',a)
 return dict(best=bestrow,track=track,n=len(x),validation=len(vx))
if __name__=='__main__':
 start=time.time();torch.manual_seed(215)
 device='cuda' if torch.cuda.is_available() else 'cpu'
 tr,dev,tag=sys.argv[1:4]
 r=dict(data=tr,dev=dev,rel=fitrel(tr,dev,tag,device),map=fitmaps(tr,dev,tag,device))
 r['seconds']=time.time()-start;Path('reports/'+tag+'_env.json').write_text(json.dumps(r,indent=1))
 print(r['seconds'],r['rel']['best'],r['map']['best'])
