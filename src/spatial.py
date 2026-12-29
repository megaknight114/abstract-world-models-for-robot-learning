from model import project,rig
import json,numpy as np,torch,cv2
from torch import nn
from pathlib import Path
SLOTS=[0,1,5]
def grid(step=1):
 return np.stack(np.meshgrid(*[(np.arange(n//step)+.5-n/step/2)*.01*step for n in [64,80]],indexing='ij'),-1).astype('f')
def prepare(data):
 p=np.concatenate([grid(),np.full((64,80,1),.039)],-1)
 maps=[project(p,c) for c in rig['cams']]
 def one(views):
  return np.concatenate([cv2.remap(img,m,None,cv2.INTER_LINEAR) for img,m in zip(views,maps)],2)
 return np.stack([one(v) for v in data])
def tensor(a):
 return torch.from_numpy(a).permute(0,3,1,2).contiguous().float().sub_(98.).div_(60.)
def net(kind):
 blocks=[];a=9
 for i,b in enumerate([16,24,32,32,32] if kind=='normal' else [8,12,16,16]):
  blocks.extend([nn.Conv2d(a,b,5 if i==0 else 3,stride=2 if i==0 else 1,padding=2 if i==0 else 1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
  a=b
 return nn.Sequential(*blocks,nn.Conv2d(a,3,1))
def get_logits(model,x,cm):
 v=model(x)
 if cm>2:v=nn.functional.max_pool2d(v,cm//2)
 return v.flatten(2)
def decode(logits,cm):
 p=logits.cpu();g=torch.tensor(grid(max(cm,2)).reshape(-1,2))
 c=g[p.argmax(-1)]
 if cm:return c.numpy()
 w=p.masked_fill(((g-c[:,:,None,:])**2).sum(-1)>.046**2,-1e8).softmax(-1)
 return (w@g).numpy()
def targets(xy,cm):
 center=torch.tensor(grid(max(2,cm)).reshape(-1,2))
 delta=((xy[:,:,None,:]-center)**2).sum(-1)
 if cm:return torch.nn.functional.one_hot(delta.argmin(-1),len(center)).float()
 return (-delta/(2*.011**2)).softmax(-1)
def positions(raw,ckpt):
 obj=torch.load(ckpt,map_location='cpu',weights_only=True)
 n=net(obj['kind']);n.load_state_dict(obj['weights']);n.eval()
 with torch.no_grad():return decode(get_logits(n,tensor(prepare(raw)),obj['cm']),obj['cm'])
def snap(pts,cm):
 if not cm:return np.asarray(pts)
 size=cm/100.
 return (np.floor(np.asarray(pts)/size)+.5)*size
