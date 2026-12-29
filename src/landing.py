"""Conditional location and proprioception of a successful VLA return. No action targets are used.
Object/horizon, target XY and receptacle XY are the only conditioning variables."""
import numpy as np,torch,json,sys
from pathlib import Path
from motion_data import load
def data(x):
 o=x[:,0].astype(int);h=x[:,1].astype(int)-1
 y=x[:,2:10].astype(float).copy()
 y[:,3:6]*=np.where(y[:,3:4]<0,-1.,1.)
 feat=np.c_[np.ones(len(x)),x[:,10:14]/.25,np.eye(10)[o]]
 return feat,y,h,o
def fit(tr,val,tag):
 a,b,h,o=data(load(tr)['land'])
 x,y,t,k=data(load(val)['land'])
 ref=np.median(b,axis=0)
 mat=[];noise=[]
 for j in range(6):
  r=h==j
  if r.sum()<15:
   # Pool adjacent horizons for sparse returns. No decision ever consumes the labels.
   r=np.abs(h-j)<=1
  if r.sum()<15:r=h>=0
  w=np.linalg.solve(a[r].T@a[r]+np.diag([1.e-5]+[1.]*(a.shape[1]-1)),a[r].T@b[r])
  mat.append(w)
  err=b[r]-a[r]@w
  noise.append(np.linalg.cholesky(np.cov(err.T)+np.eye(8)*1.e-9))
 mat=np.array(mat);noise=np.array(noise)
 pred=np.einsum('bi,bij->bj',x,mat[t])
 def info(mask):
  if not mask.any():return None
  def score(q):
   z=np.linalg.norm(q[:,:3],axis=1)[mask]*1000
   return [float(np.mean(z)),float(np.median(z)),float(np.percentile(z,90))]
  return dict(n=int(mask.sum()),before_mm=score(y-ref),after_mm=score(y-pred),mean_true_y=float(y[mask,1].mean()),mean_pred_y=float(pred[mask,1].mean()))
 stats={str((j+1)*10):info(t==j) for j in range(6)}
 stats.update(all=info(t>=0),train=tr,valid=val,n_train=len(a))
 Path('reports',tag+'_land.json').write_text(json.dumps(stats,indent=1))
 Path(tag+'_land.json').write_text(json.dumps(dict(w=mat.tolist(),L=noise.tolist())))
 print('success landing',tr,val,stats['all'])
class Land:
 def __init__(self,tag,device):
  v=json.load(open(tag+'_land.json'))
  self.w=torch.tensor(v['w'],dtype=torch.float,device=device)
  self.L=torch.tensor(v['L'],dtype=torch.float,device=device)
  self.eye=torch.eye(10,device=device)
 def __call__(self,s,o,h,gen):
  x=torch.cat((torch.ones_like(s[:,0,:1]),s[:,:2,:2].flatten(1)/.25,self.eye[o]),1)
  u=torch.bmm(x[:,None],self.w[h])[:,0]
  y=u+torch.bmm(self.L[h],torch.randn((len(o),8,1),device=s.device,generator=gen)).squeeze(-1)
  y[:,:2]+=s[:,0,:2]
  return y
if __name__=='__main__':fit(*sys.argv[1:4])
