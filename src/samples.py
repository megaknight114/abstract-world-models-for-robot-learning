"""Convert executed traces into masked supervised targets. No policy gradients or action imitation."""
from scene import *
import time,sys,collections,os
from concurrent.futures import ThreadPoolExecutor
def kin(ee,t):
 q=np.asarray(ee)
 z=np.stack([q[max(t-i,0)] for i in [0,3,9]])
 return np.concatenate([[(z[0,2]-.12)/.12],(z[:,6]-z[:,7])/.08,((z[1:,:3]-z[0,:3])/.06).flatten()]).astype('f')
def parse(p):
 r=json.loads(p.read_text());j=r['job'];i=j['task'];o=VOC.index(r['target'])
 f=p.with_suffix('.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r['hash']
 with np.load(f) as d:
  x=d['xyz'];ee=d['ee'];y=d['flags'];ti=d['t_tri'];ims=d['tri'];w=d['wrist'];tw=d['t_wrist']
 assert len(ee)==len(x)==len(y)==r['steps']+1
 assert r['target']==NAMES[o]
 lift=(x[:,o,2]-x[0,o,2]>.04)&y[:,1]
 held=np.convolve(lift.astype(int),np.ones(3))[:len(lift)]==3
 # Keep binary predicates distinct. Contact and lift are training-only scorer signals.
 hand=np.stack((held[tw],y[tw,0],y[tw,1]),-1).astype('f')
 prop=np.stack([kin(ee,t) for t in tw])
 loc=x[ti,:,:2].copy()
 loc[(loc==3).any(-1)]=np.nan
 st=loc.copy();ix=np.where((abs(x[ti,o,2]-x[0,o,2])>.022)|y[ti,0])[0];st[ix,o]=np.nan
 # Store all end labels (including times of unsuccessful calls) without fabricating unobserved timeouts.
 measures=[];land=[]
 for call in r['branches']:
  a=call['t0'];b=call['end'];k=call['stage']
  if k and not held[a]:continue
  if not k and held[a]:continue
  u=np.full(6,-1,dtype='f')
  for h in range(1,7):
   stop=a+10*h
   if k and y[a+1:min(stop,b)+1,0].any():u[h-1]=1
   elif stop<=b:u[h-1]=float(y[a+1:stop+1,0].any() if k else held[stop])
  if (u<0).all():continue
  if not k:
   for ii,inhand in enumerate(u):
    if inhand==1:
     e=ee[a+10*(ii+1)]
     land.append([*list(e[:2]-x[a,o,:2]),*e[2:]])
  s=assemble(matrix(i,x[a,ids(i),:2]),o)
  # The source is carried when placing; its old position cannot be a feature.
  if k:s[0,:2]=ee[a,:2]
  measures.append((s,ee[a],o,k,u,j['layout'],j['branch'],int(held[b]),int(y[b,0]),a,b))
 mv=[]
 for m in r['moves']:
  a=m['t0'];b=m['end'];v=ee[b,:3]-ee[a,:3]
  mv.append([*v,m['dist'],float(m['hold']),b-a,m['err'],int(held[a]),int(held[b])])
 return dict(land=np.asarray(land).reshape(-1,8),img=ims,loc=st,initial=ti==0,imgname=np.full(len(ims),o),wrist=w,prop=prop,hand=hand,motion=np.asarray(mv).reshape(-1,9)),measures
def build(name):
 start=time.time()
 files=sorted(Path('runs',name).glob('*.json'));plan=json.load(open('plans/'+name+'.json'))
 assert len(files)==len(plan),(name,len(files),len(plan))
 with ThreadPoolExecutor(12) as ex:items=list(ex.map(parse,files))
 data={k:np.concatenate([r[k] for r,_ in items]) for k in items[0][0]}
 rows=[t for _,m in items for t in m]
 for k,v in zip('sc ee obj k target group br terminal inside call0 call1'.split(),zip(*rows)):
  data[k]=np.stack(v)
 print(name,len(files),[data[k].shape for k in ['img','hand','target']],round(time.time()-start,1))
 for k in (0,1):
  y=data['target'][data['k']==k]
  print('entries',k,len(y),'observed',(y>=0).sum(0),'positive',(y>0).sum(0))
 print('relations',data['hand'].sum(0))
 dest=Path('samples');dest.mkdir(exist_ok=True)
 with open(dest/(name+'.tmp'),'wb') as f:np.savez(f,**data)
 (dest/(name+'.tmp')).replace(dest/(name+'.npz'))
 return data
def loadset(tag,keys):
 arrays=[]
 for n in tag.split('+'):
  file=Path('samples',n+'.npz')
  if not file.exists():build(n)
  with np.load(file) as f:arrays.append({k:f[k] for k in keys.split()})
 return {k:np.concatenate([r[k] for r in arrays]) for k in arrays[0]}
if __name__=='__main__':
 for n in sys.argv[1:]:build(n)
