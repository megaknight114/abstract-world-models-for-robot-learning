"""Purely virtual PPO. The only supervised inputs are fixed model checkpoints & calibration summaries."""
import torch,time,sys,json,os,math
from abstract import *
import torch.nn.functional as F
def rollout(env,net,L,x):
 t=[]
 with torch.no_grad():
  for _ in range(L):
   logits,v=net(*x)
   a=categorical(logits,env.g)
   logp=logits.log_softmax(1).gather(1,a[:,None]).flatten()
   r,d,stat=env.step(a)
   t.append([*x,a,logp,v,r,d,stat])
   x=env.observe()
  nv=net(*x)[1];adv=0.;advlist=[]
  for row in t[::-1]:
   v,r,d=row[5:8]
   adv=r+(1-d)*(nv+.95*adv)-v;advlist.append(adv)
   nv=v
  a=torch.cat(advlist[::-1])
  buf=[torch.cat(v) for v in zip(*t)]
  returns=buf[5]+a
  return x,buf,returns,(a-a.mean())/(a.std()+1e-6)
def optimize(net,opt,buf,ret,adv,ent,epochs,size=1024):
 g,h,valid,a,pold,vold=buf[:6];rows=[]
 for _ in range(epochs):
  for j in torch.randperm(len(a),device=a.device).split(size):
   logits,val=net(g[j],h[j],valid[j]);lp=logits.log_softmax(1)
   ll=lp.gather(1,a[j,None]).squeeze(1)
   ratio=(ll-pold[j]).exp()
   pg=-torch.minimum(adv[j]*ratio,adv[j]*ratio.clamp(.8,1.2)).mean()
   vf=(val-ret[j]).square().mean()
   entropy=-(lp.exp()*lp).sum(1).mean()
   loss=pg+.5*vf-ent*entropy
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),.6)
   opt.step()
   rows.append(torch.stack([pg.detach(),vf.detach(),entropy.detach(),(pold[j]-ll.detach()).mean()]))
 return torch.stack(rows).mean(0)
def train(tag,name,n,seed=1204,without=False,bs=512,L=16,M=32):
 torch.manual_seed(seed);d='cuda' if torch.cuda.is_available() else 'cpu';start=time.time()
 torch.set_float32_matmul_precision('high')
 net=Actor().to(d);api=Interface(tag,device=d,M=M)
 nbank=max(512,min(32768,n//32))
 bank=make_bank(39000000+seed*1000,nbank)
 env=Virtual(api,bs,seed,bank,without)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,eps=1.e-5)
 x=env.observe()
 start2=time.time()
 interval=bs*L
 assert n%interval==0
 hist=[];stats=[];p=Path('reports',name+'_ppo.jsonl')
 print('start PPO',name,tag,n,seed,d,nbank,start2-start,flush=True)
 for step in range(interval,n+1,interval):
  if step>524288:opt.param_groups[0]['lr']=.00045
  if step>2097152:opt.param_groups[0]['lr']=.0002
  x,buf,ret,adv=rollout(env,net,L,x)
  z=optimize(net,opt,buf,ret,adv,.007 if step<=262144 else .0025,4)
  stats.append(buf[-1].sum(0))
  if step%(interval*4)==0 or step==n or step==interval:
   move,call,pick,win,finish,dead=torch.stack(stats).sum(0).tolist();stats=[]
   assert torch.isfinite(z).all()
   tm=time.time()
   r=dict(step=step,move=move,call=call,pick=pick,win=win,episodes=finish,dead=dead,sr=win/max(finish,1),opt=z.tolist(),sps=step/(tm-start2),elapsed=tm-start)
   hist.append(r);print(name,r,flush=True)
   with p.open('w' if step==interval else 'a') as f_:print(json.dumps(r),file=f_)
  if step==n or step in [32768,131072,524288,2097152,8388608]:
   file=Path(f'{name}_{step}.pt')
   torch.save(dict(tag=tag,step=step,M=M,seed=seed,without=without,weights={k:v.detach().cpu() for k,v in net.state_dict().items()},opt=opt.state_dict(),rng=torch.get_rng_state(),sim_rng=env.g.get_state(),env=[z.cpu() for z in (env.s,env.o,env.k,env.ee,env.b)],obs=[z.cpu() for z in env.obs]),file.with_suffix('.tmp'))
   file.with_suffix('.tmp').replace(file)
 print('done',name,step,'elapsed',time.time()-start)
def loadpi(name):
 p=torch.load(name+'.pt',map_location='cpu',weights_only=True)
 net=Actor();net.load_state_dict(p['weights'])
 return net.eval().requires_grad_(False),p['tag'],p['M'],p['without']
if __name__=='__main__':
 train(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 1204,'noc' in sys.argv)
