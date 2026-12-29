"""Registered RGB views -> 7 object-specific heatmaps on the support plane."""
import cv2,json,numpy as np,torch
from torch import nn
from pathlib import Path
DIR=Path(__file__).resolve().parent
rig=json.loads((DIR/'rig.json').read_text())
H,W=80,104
# row -> world x, column -> world y. Sampling stride = 8 mm, output stride = 16 mm.
def grid(stride):
 return np.stack(np.meshgrid(*[(np.arange(n//stride)*stride+(stride-1)/2-(n-1)/2)*.008 for n in (H,W)],indexing='ij'),-1).astype('f')
def project(xyz,cam):
 loc=(xyz-np.array(cam['pos']))@np.array(cam['matrix'])
 return (127.5+128/np.tan(np.deg2rad(cam['fovy']*.5))*loc[...,:2]/loc[...,2:]).astype('f')
def rectify(cams):
 xy=grid(1);p=np.concatenate([xy,np.full((*xy.shape[:2],1),.039)],-1)
 return [project(p,c) for c in cams]
maps=rectify(rig['cams'])
def warp(views):
 return np.concatenate([cv2.remap(img,m,None,cv2.INTER_LINEAR) for img,m in zip(views,maps)],2)
def tensor(x):
 return torch.tensor(np.stack([warp(v) for v in x])).permute(0,3,1,2).contiguous().float().sub_(98.).div_(60.)
def network(v):
 blocks=[]
 for i,(a,b) in enumerate(zip([3*v,24,32,40,40],[24,32,40,40,40])):
  blocks.extend([nn.Conv2d(a,b,5 if i==0 else 3,stride=2 if i==0 else 1,padding=2 if i==0 else 1,bias=False),nn.BatchNorm2d(b),nn.SiLU()])
 return nn.Sequential(*blocks,nn.Conv2d(40,7,1))
def decode(out):
 # Local expectation within 2 cells of mode (unimodal at the scale of one object).
 p=out.flatten(2);g=torch.tensor(grid(2).reshape(-1,2))
 c=g[p.argmax(-1)]
 w=(p.masked_fill(((g-c[:,:,None,:])**2).sum(-1)>.038**2,-1e8)).softmax(-1)
 return (w@g).numpy()
def predict(views,weight='multi.pt'):
 net=network(len(views));net.load_state_dict(torch.load(DIR/weight,map_location='cpu',weights_only=True));net.eval()
 with torch.no_grad():return decode(net(tensor([views])))[0]
def scene(xy):
 return dict(units='m',axes='XY support plane, Z up',bounds=[[-.32,-.42,0],[.32,.42,.45]],objects=[dict(id=k,xyz=[*map(float,p),z],size=box[0],center_offset=box[1],action='place' if i==1 else 'pick') for i,(k,p,z,box) in enumerate(zip(rig['names'],xy,rig['z'],rig['boxes']))])
if __name__=='__main__':
 import sys
 from PIL import Image
 x=np.stack([np.asarray(Image.open(p).convert('RGB')) for p in sys.argv[1:]])
 assert x.shape==(3,256,256,3),'Pass three 256x256 files in camera order A, B, C'
 print(json.dumps(scene(predict(x)),indent=2))
