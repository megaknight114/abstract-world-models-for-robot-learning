"""Time-aware PPO variants. Only a virtual state and calibrated frozen dynamics are available.
No trajectory/reward access to LIBERO and no policy code changes during evaluation."""
from learn import *
import argparse,hashlib
class RandomBudget(Virtual):
 def new(self):
  a,b,c,d,left=super().new()
  return a,b,c,d,torch.randint(1,281,(self.n,),device=self.dev,generator=self.g).float()
def timed_rollout(env,net,L,x,discount):
 if discount==1:return rollout(env,net,L,x)
 t=[];gf=[]
 with torch.no_grad():
  for _ in range(L):
   logits,v=net(*x)
   act=categorical(logits,env.g)
   lp=logits.log_softmax(1).gather(1,act[:,None]).flatten()
   duration=env.obs[5][env.ii,act]
   r,d,stat=env.step(act)
   duration=getattr(env,'last_duration',duration)
   factor=torch.exp(duration*math.log(discount))
   t.append([*x,act,lp,v,r,d,stat]);gf.append(factor)
   x=env.observe()
  nv=net(*x)[1];adv=0.;advs=[]
  for row,gamma in zip(t[::-1],gf[::-1]):
   v,r,d=row[5:8]
   adv=gamma*(r+(1-d)*(nv+.95*adv))-v;advs.append(adv);nv=v
  a=torch.cat(advs[::-1]);buf=[torch.cat(v) for v in zip(*t)]
  returns=buf[5]+a
  return x,buf,returns,(a-a.mean())/(a.std()+1e-6)
def hfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(tag,name,n,seed=1204,discount=1.,noc=False,random_budget=False,sim='basic',bank_size=32768,bs=512,L=16,M=32):
 assert sim in ['basic','stochastic','interactive']
 start=time.monotonic();d='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(seed)
 torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 from dynamics import actor
 net=actor(sim).to(d);api=Interface(tag,device=d,M=M)
 bank=make_bank(39000000+seed*1000,bank_size)
 if sim=='basic':env=(RandomBudget if random_budget else Virtual)(api,bs,seed,bank,noc)
 else:
  from dynamics import get_virtual
  env=get_virtual(sim,api,bs,seed,bank,noc)
 opt=torch.optim.AdamW(net.parameters(),lr=.001,eps=1.e-5)
 x=env.observe()
 interval=bs*L;assert n%interval==0
 marks=sorted(set(i for i in [32768,131072,524288,2097152,8388608,n] if i<=n and i%interval==0))
 stats=[];p=Path('reports',name+'_ppo.jsonl')
 args=dict(tag=tag,M=M,seed=seed,discount=discount,without=noc,random_budget=random_budget,sim=sim,bank_size=bank_size,bs=bs,L=L)
 args['dynamics_hash']=[hfile(tag+z) for z in (f'_c{api.level}.pt','_kin.json')]
 if sim!='basic':args['motion_hash']=[hfile(tag+z) for z in ('_motion.pt','_land.json')]
 args['bank_hash']=hashlib.sha256(bank[0].tobytes()+bank[1].tobytes()).hexdigest()
 resumed=elapsed=0
 file=lambda v:Path(f'{name}_{v}.pt')
 for saved in reversed(marks):
  if not file(saved).exists():continue
  w=torch.load(file(saved),weights_only=True,map_location='cpu')
  assert w['args']==args and w['step']==saved
  net.load_state_dict(w['weights']);opt.load_state_dict(w['opt'])
  if d=='cuda':torch.cuda.set_rng_state(w['gpu_rng'])
  torch.set_rng_state(w['rng']);env.g.set_state(w['sim_rng'])
  env.s,env.o,env.k,env.ee,env.b=[z.to(d) for z in w['env']]
  env.obs=tuple(z.to(d) for z in w['obs']);x=env.obs[:3]
  if 'extra' in w:env.restore_extra(w['extra'])
  resumed=saved;elapsed=w['elapsed']
  rows=[l for l in p.read_text().splitlines() if json.loads(l)['step']<=saved]
  assert rows and json.loads(rows[-1])['step']==saved
  p.write_text('\n'.join(rows)+'\n')
  print('resumed',name,resumed,flush=True);break
 start2=time.monotonic()
 print('start PPO',name,n,args,'device',d,'setup',start2-start,flush=True)
 for step in range(resumed+interval,n+1,interval):
  opt.param_groups[0]['lr']=.001 if step<=524288 else .00045 if step<=2097152 else .0002
  x,buf,ret,adv=timed_rollout(env,net,L,x,discount)
  z=optimize(net,opt,buf,ret,adv,.007 if step<=262144 else .0025,4)
  stats.append(buf[-1].sum(0))
  if step%(interval*4)==0 or step in marks or step==interval:
   move,call,pick,win,finish,dead=torch.stack(stats).sum(0).tolist();stats=[]
   assert torch.isfinite(z).all()
   tm=time.monotonic()
   r=dict(step=step,move=move,call=call,pick=pick,win=win,episodes=finish,dead=dead,sr=win/max(finish,1),opt=z.tolist(),sps=(step-resumed)/(tm-start2),elapsed=elapsed+tm-start)
   print(name,r,flush=True)
   with p.open('w' if step==interval else 'a') as f_:print(json.dumps(r),file=f_)
  if step in marks:
   data=dict(args=args,tag=tag,step=step,M=M,seed=seed,without=noc,weights={k:v.detach().cpu() for k,v in net.state_dict().items()},opt=opt.state_dict(),rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if d=='cuda' else None,sim_rng=env.g.get_state(),env=[z.cpu() for z in (env.s,env.o,env.k,env.ee,env.b)],obs=[z.cpu() for z in env.obs],elapsed=r['elapsed'])
   if hasattr(env,'save_extra'):data['extra']=env.save_extra()
   tmp=file(step).with_suffix('.tmp');torch.save(data,tmp);tmp.replace(file(step))
 print('done',name,n,'elapsed',elapsed+time.monotonic()-start,flush=True)
 return resumed
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('tag');p.add_argument('name');p.add_argument('n',type=int)
 p.add_argument('--seed',type=int,default=1204);p.add_argument('--discount',type=float,default=1.)
 p.add_argument('--noc',action='store_true');p.add_argument('--random-budget',action='store_true')
 p.add_argument('--sim',default='basic');p.add_argument('--bank-size',type=int,default=32768)
 run(**vars(p.parse_args()))
