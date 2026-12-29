"""Batched event simulator shared by PPO and deployment. Moves are rescored on continuous samples, not a scripted trajectory."""
import torch,math
from torch import nn
from scene import *
import cap
from director import decide
def f(x,device):return torch.as_tensor(x,dtype=torch.float32,device=device)
def ar(n,device):return torch.arange(n,device=device)
# Analytic sweeps: 3 boxes (2 fingers and palm, or closed fingers, palm, payload).
class Geometry:
 def __init__(self,device):
  self.dev=device
  self.lb=f(LOW,device);self.ub=f(HIGH,device)
  self.off=f([[[0,-.049,.018],[0,.049,.018],[0,0,.077]],[[0,0,.02],[0,0,.077],[0,0,-.012]]],device)
  self.sz=f([[[.012,.011,.03],[.012,.011,.03],[.031,.092,.041]],[[.015,.045,.03],[.031,.092,.041],[0,0,0]]],device)
 def free(self,s,k,p,q):
  center=self.off[k];ext=self.sz[k].clone();ext[:,2]+=k[:,None]*s[:,0,2:]*.5
  bot=torch.cat([s[:,:,:2]-s[:,:,2:4]/2,torch.zeros_like(s[:,:,4:])],-1)
  top=torch.cat([s[:,:,:2]+s[:,:,2:4]/2,s[:,:,4:]],-1)
  a=(bot[:,None]-center[:,:,None]-ext[:,:,None])
  b=(top[:,None]-center[:,:,None]+ext[:,:,None])
  a[:,:,0]=torch.where(k[:,None,None].bool(),a[:,:,0]+3,a[:,:,0])
  b[:,:,0]=torch.where(k[:,None,None].bool(),b[:,:,0]+3,b[:,:,0])
  d=q-p[:,None,:];inv=torch.where(d.abs()<1.e-8,1.e-8,d).reciprocal()
  u=(a.flatten(1,2)-p[:,None,:])[:,None]*inv[:,:,None]
  v=(b.flatten(1,2)-p[:,None,:])[:,None]*inv[:,:,None]
  enters=torch.minimum(u,v).amax(-1);leaves=torch.maximum(u,v).amin(-1)
  bad=(leaves>0)&(enters<1)&(enters<=leaves)&((enters>=-1.e-6)|(leaves>=1))
  return (~bad.any(-1))&(q>=self.lb).all(-1)&(q<=self.ub).all(-1)
class Interface:
 def __init__(self,tag,device='cpu',M=32,level=None):
  self.tag=tag;self.M=M;self.dev=device;self.geo=Geometry(device)
  m=json.loads(Path(tag+'_kin.json').read_text())
  self.postpick=f(m['landing'],device);self.cost=f(m['weights'],device);self.pose=f(m['pose'],device)
  self.level=json.loads(Path('reports/'+tag+'_cap.json').read_text())['chosen'] if level is None else level
  self.call=cap.load(tag+'_c'+str(self.level),device)
  self.T=(ar(6,device)+1)*10
  self.mvindex=ar(M+6,device)[None]<M
  self.steps=f([0]*M+[10,20,30,40,50,60],device)[None]
  self.zero=f([0.,0.,0.],device)
 def propose(self,p,ref,gen):
  # Same isotropic distribution for every category and intent; importance sampling on a continuous domain.
  M=self.M;d=self.dev;N=len(p)
  q=self.geo.lb+(self.geo.ub-self.geo.lb)*torch.rand((N,M,3),device=d,generator=gen)
  m=M*3//4
  u=torch.rand((N,m,1),device=d,generator=gen)
  q[:,:m,:2]=ref[:,None]+torch.randn((N,m,2),device=d,generator=gen)*(.002+.128*u**3)
  return q
 def price(self,p,q,k):
  d=q-p[:,None];n=d.norm(dim=-1);w=self.cost
  return (w[0]+n*w[1]+n.square()*w[2]+d[:,:,2].abs()*w[3]+k[:,None]*w[4]).round().clamp(1,68)
 def actions(self,s,o,k,ee,budget,gen,without=False):
  # Only visible estimates. The tensor rows (B,M+6,F) are scored by a shared function.
  N=len(s);d=self.dev;M=self.M
  ref=torch.where(k[:,None].bool(),s[:,1,:2],s[:,0,:2])
  p=ee[:,:3];q=self.propose(p,ref,gen)
  cost=self.price(p,q,k)
  valid=self.geo.free(s,k,p,q)&(cost<budget[:,None])
  valid=torch.cat([valid,self.T[None]<=budget[:,None]],1)
  # All-masked (budget below a valid action) becomes a terminal no-op in simulation.
  dead=~valid.any(-1);valid[:,0]|=dead
  xy=torch.cat([q,p[:,None]],1)
  ns=M+1
  state=torch.cat([xy,ee[:,None,3:].expand(-1,ns,-1)],-1)
  # Empty hand during MOVE is opened by the low-level servo, as in LIBERO.
  state[:,:M,6:]=torch.where((k==0)[:,None,None],self.pose[0,3:],state[:,:M,6:])
  batch=lambda z:z[:,None].expand(-1,ns,*z.shape[1:]).flatten(0,1)
  cp=self.call(batch(s),batch(o),batch(k),state.flatten(0,1)).reshape(N,ns,6)
  probs=cp[:,-1,:].clone()
  if without:cp=torch.zeros_like(cp)
  c=torch.cat([cost,self.T[None].expand(N,-1)],1)
  geom=(xy[:,:,:2]-ref[:,None])/.08
  r=torch.cat([geom,geom.abs(),xy[:,:,2:]/.15,(xy-p[:,None])/.25],-1).clamp(-5,5)
  cv=torch.cat([r,cp],-1)
  actions=torch.cat([cv[:,:-1],cv[:,-1:].expand(-1,6,-1)],1)
  a=torch.cat([actions,self.mvindex.float().expand(N,-1)[...,None],(c/60)[...,None],(budget[:,None]-c)[...,None]/280,(torch.cat([cp[:,:M].amax(-1),cp[:,-1]],1))[...,None]],-1)
  dist=ref[:,None]-s[:,2:,:2]
  glob=torch.cat([cap.onehot(o,10),k[:,None].float(),s[:,0,2:]/.10,ref/.25,(p[:,:2]-ref)/.3,p[:,2:]/.25,(ee[:,6:7]-ee[:,7:8])/.08,budget[:,None]/280,cp[:,-1],dist.norm(dim=-1).amin(1,keepdim=True)/.20],-1)
  # Add pooled observations, never the selected action or future outcomes.
  return glob,a,valid,dead,q,c,probs
class Actor(nn.Module):
 def __init__(self,g=28,h=18):
  super().__init__()
  self.q=nn.Sequential(nn.Linear(h,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
  self.globalnet=nn.Sequential(nn.Linear(g+64,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
  self.value=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
  self.score=nn.Sequential(nn.Linear(64+96,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
 def forward(self,g,h,v):
  z=self.q(h);pool=z.masked_fill(~v[...,None],-1e8).amax(1)
  u=self.globalnet(torch.cat([g,pool],-1))
  logits=self.score(torch.cat([z,u[:,None].expand(-1,z.shape[1],-1)],-1)).squeeze(-1)
  return logits.masked_fill(~v,-1e8),self.value(u).squeeze(-1)
def categorical(logits,gen):
 u=torch.rand(logits.shape,device=logits.device,generator=gen).clamp_min_(1e-8)
 return (logits-(-u.log()).log()).argmax(-1)
def make_bank(seed,n):
 rng=np.random.default_rng(seed);s=[];obj=[]
 for i in range(n):
  task=int(rng.integers(360,400))
  lang=LANG[task];intent=decide(lang)[0]
  o=VOC.index(intent['object'])
  assert intent['verb']=='PICK' and decide(lang,VOC[o])[0]['verb']=='PLACE_IN'
  sc=scene_for(task,o,seed+i)
  s.append(sc);obj.append(o)
 return np.array(s),np.array(obj)
class Virtual:
 def __init__(self,api,num,seed,bank,without=False):
  self.api=api;self.dev=d=api.dev;self.n=num;self.without=without
  self.g=torch.Generator(device=d).manual_seed(seed)
  self.ii=ar(num,d)
  self.scenes=f(bank[0],d);self.types=torch.as_tensor(bank[1],device=d,dtype=torch.long)
  self.init=f([-.148,0,.261],d)
  self.reset()
 def new(self):
  d=self.dev;g=self.g
  ids_=torch.randint(len(self.scenes),(self.n,),device=d,generator=g)
  s=self.scenes[ids_].clone();o=self.types[ids_]
  # Continuous variations within random layouts; no targets / action sequence demonstrations.
  s[:,:,:2]+=torch.randn((self.n,1,2),device=d,generator=g)*.005
  start=self.init+torch.randn((self.n,3),device=d,generator=g)*.037
  return s,o,torch.zeros_like(o),torch.cat([start,self.api.pose[0].expand(self.n,-1)],1),torch.full_like(o,280,dtype=torch.float)
 def reset(self):self.s,self.o,self.k,self.ee,self.b=self.new()
 def observe(self):
  self.obs=self.api.actions(self.s,self.o,self.k,self.ee,self.b,self.g,self.without)
  return self.obs[:3]
 def step(self,act):
  d=self.dev;g=self.g;N=self.n;api=self.api
  _,_,_,dead,q,c,prob=self.obs;idx=self.ii
  move=(act<api.M)&~dead;call=~move&~dead
  y=prob[idx,(act-api.M).clamp(0,5)]
  success=call&(torch.rand((N,),device=d,generator=g)<y)
  cost=c[idx,act];left=self.b-cost
  win=success&self.k.bool();pickup=success&~self.k.bool()
  end=dead|(call&~pickup)|(left<10)
  dest=q[idx,act.clamp(max=api.M-1)]
  # Kinematic end-point noise fitted separately from grasp success.
  dest=dest+torch.randn((N,3),device=d,generator=g)*.004
  lifted=torch.cat([self.s[:,0,:2],torch.zeros_like(y)[:,None]],1)+api.postpick
  pos=torch.where(pickup[:,None],lifted,dest)
  phase=self.k+pickup.long()
  proprio=api.pose[phase]
  state=torch.cat([pos,proprio],-1)
  # VLA success changes attachment. No simulations of failure dynamics.
  fresh=self.new()
  self.s,self.o,self.k,self.ee,self.b=[torch.where(end.view(N,*([1]*(a.ndim-1))),a,b) for a,b in zip(fresh,(self.s,self.o,phase,state,left))]
  return win.float(),end.float(),torch.stack([move,call,pickup,win,end,dead],1)
