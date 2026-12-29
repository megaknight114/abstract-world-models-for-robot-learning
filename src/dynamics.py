"""Empirical macro transitions for original MOVE or joint waypoint/timeout actions.
Training sees fitted state changes only. The original actuator and camera remain unchanged."""
from abstract import Interface,Virtual,Actor,ar
import motion,landing,torch
def predict(m,s,o,k,ee,q,H):
 # Interpolate the observed-horizon predictions at the remaining re-anchoring window.
 prob,fast,hit,miss,drop=m(s,o,k,ee,q)
 N=len(H);idx=ar(N,s.device);u=(H/10.).clamp(.1,6.)
 lo=u.floor().long().clamp(0,5);a=u-lo
 def interp(z,start):
  w=a.reshape(N,*([1]*(z.ndim-2)))
  z0=torch.cat([start[:,None],z],1)
  return z0[idx,lo]*(1-w)+z0[idx,lo+1]*w
 zero=H.new_zeros(N)
 return interp(prob,zero),torch.minimum(interp(fast,zero),H).clamp_min(1),interp(hit,q),interp(miss,ee[:,:3]),interp(drop,zero)
def attach(api):
 if not hasattr(api,'travel_model'):
  api.travel_model,_=motion.load(api.tag,api.dev)
def pulse_actions(api,s,o,k,ee,budget,gen,without,elapsed):
 g,h,v,dead,q,c,probs=api.actions(s,o,k,ee,budget,gen,without)
 M=api.M;N=len(o);d=api.dev;idx=ar(N,d)
 offers=(torch.randint(6,(N,M),device=d,generator=gen)+1)*10.
 available=torch.minimum(budget,60.-elapsed).clamp_min(1)
 H=torch.minimum(offers,available[:,None])
 expand=lambda x:x[:,None].expand(-1,M,*x.shape[1:]).flatten(0,1)
 sm,om,km,em=[expand(a) for a in (s,o,k,ee)]
 arrival,fast,hit,miss,drop=predict(api.travel_model,sm,om,km,em,q.flatten(0,1),H.flatten())
 dest=arrival[:,None]*hit+(1-arrival[:,None])*miss
 t=arrival*fast+(1-arrival)*H.flatten()
 reach=torch.cat((em[:,:3]*0+dest,em[:,3:]),1)
 reach[:,6:]=torch.where((km==0)[:,None],api.pose[0,3:],reach[:,6:])
 # The value at a commanded waypoint and at the mean expected endpoint are both observable predictions.
 estimate=api.call(sm,om,km,reach).reshape(N,M,6)
 if without:estimate=torch.zeros_like(estimate)
 extra=q.new_zeros((N,M+6,12))
 extra[:,:M,:3]=torch.stack([H/60,arrival.view(N,M),drop.view(N,M)],2)
 extra[:,:M,3:6]=((dest.view(N,M,3)-q)/.08).clamp(-4,4)
 extra[:,:M,6:]=estimate
 c[:,:M]=t.view(N,M).clamp_min(1)
 h[:,:M,15]=c[:,:M]/60
 h[:,:M,16]=(budget[:,None]-c[:,:M])/280
 # Original swept-volume mask remains in force even for an interruptible move.
 g=torch.cat((g,elapsed[:,None]/60),1);h=torch.cat((h,extra),-1)
 return g,h,v,dead,q,c,probs,H
def actor(sim):
 return Actor(29,30) if sim=='interactive' else Actor()
class Calibrated(Virtual):
 def __init__(self,*a,pulse=False):
  super().__init__(*a);self.pulse=pulse
  attach(self.api)
  self.landing=landing.Land(self.api.tag,self.dev)
  self.elapsed=torch.zeros(self.n,device=self.dev)
 def save_extra(self):return self.elapsed.cpu()
 def restore_extra(self,t):self.elapsed=t.to(self.dev)
 def observe(self):
  if not self.pulse:return super().observe()
  self.obs=pulse_actions(self.api,self.s,self.o,self.k,self.ee,self.b,self.g,self.without,self.elapsed)
  return self.obs[:3]
 def step(self,act):
  api=self.api;N=self.n;d=self.dev;g=self.g;idx=self.ii
  _,_,_,dead,q,c,probs,*extra=self.obs
  move=(act<api.M)&~dead;call=~move&~dead;h=(act-api.M).clamp(0,5);j=act.clamp(max=api.M-1)
  y=probs[idx,h]
  success=call&(torch.rand((N,),device=d,generator=g)<y)
  win=success&self.k.bool();pickup=success&~self.k.bool()
  H=extra[0][idx,j] if self.pulse else torch.minimum(self.b,60.-self.elapsed).clamp_min(1.)
  waypoint=q[idx,j]
  arrival,fast,hit,miss,drop=predict(api.travel_model,self.s,self.o,self.k,self.ee,waypoint,H)
  ok=(torch.rand((N,),device=d,generator=g)<arrival)
  lost=move&self.k.bool()&(torch.rand((N,),device=d,generator=g)<drop)
  dur=torch.where(ok,fast.round().clamp_min(1.),H)
  cost=torch.where(move,dur,c[idx,act]);self.last_duration=cost
  left=self.b-cost
  end=dead|(call&~pickup)|(left<10)|lost
  dest=torch.where(ok[:,None],hit,miss)
  # Fixed servo moves preserve end-effector orientation and grip during transport.
  hand=self.ee[:,3:].clone()
  hand[:,3:]=torch.where((self.k==0)[:,None],api.pose[0,3:],hand[:,3:])
  state=torch.cat([dest,hand],-1)
  lifted=self.landing(self.s,self.o,h,g)
  state=torch.where(pickup[:,None],lifted,state)
  phase=self.k+pickup.long()
  elapsed=self.elapsed+cost
  retry=~move|(elapsed>=60)|end|((dest-waypoint).norm(dim=1)>=.015)
  self.elapsed=torch.where(retry,0.,elapsed)
  fresh=self.new()
  self.s,self.o,self.k,self.ee,self.b=[torch.where(end.view(N,*([1]*(a.ndim-1))),a,b) for a,b in zip(fresh,(self.s,self.o,phase,state,left))]
  return win.float(),end.float(),torch.stack([move,call,pickup,win,end,dead],1)
def get_virtual(sim,api,bs,seed,bank,noc):
 return Calibrated(api,bs,seed,bank,noc,pulse=sim=='interactive')
