import torch, numpy as np
from torch import nn
from spatial import grid,prepare,tensor,decode
def cnn():
 a=9;layers=[]
 for i,b in enumerate((24,32,48,48,48)):
  layers.extend((nn.Conv2d(a,b,5 if i==0 else 3,stride=2 if i==0 else 1,padding=2 if i==0 else 1,bias=False),nn.BatchNorm2d(b),nn.SiLU()))
  a=b
 return nn.Sequential(*layers,nn.Conv2d(a,11,1))
def load(path='scene.pt'):
 m=cnn();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval();return m
@torch.no_grad()
def locate(m,ims):
 x=tensor(prepare([ims]));return decode(m(x).flatten(2),0)[0]
