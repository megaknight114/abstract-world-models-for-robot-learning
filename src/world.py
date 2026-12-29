"""Libero physical world. All target evaluation is kept in the rollout runner."""
from catalog import *
from scipy.spatial.transform import Rotation
from libero.libero.envs.env_wrapper import ControlEnv
from robosuite.utils.transform_utils import quat2axisangle
import time,os
TASKS=json.load(open('tasks.json'))
PRODUCTS=['alphabet_soup','bbq_sauce','butter','chocolate_pudding','cream_cheese','ketchup','milk','orange_juice','salad_dressing','tomato_sauce','basket']
def norm(k):
 s=re.sub(r'_\d+$','',k)
 for word in PRODUCTS:
  if s==word or s.endswith('_'+word):return word
 return s
def role(lang):
 keys=[k for k in PRODUCTS[:-1] if k.replace('_',' ') in lang.lower()]
 assert len(keys)==1,lang
 return keys[0]
def prop(o):
 return np.r_[o['robot0_eef_pos'],quat2axisangle(o['robot0_eef_quat'].copy()),o['robot0_gripper_qpos']].astype('f')
def by(mode,suite='libero_object'):
 return [t for t,x in enumerate(TASKS) if x['suite']==suite and x['perturb']==mode]
class Room:
 def __init__(self,idx):
  self.idx=idx;self.spec=a=TASKS[idx];self.lang=a['language'];self.ss=states(a['init'])
  e=self.e=ControlEnv(bddl_file_name=str(Path(a['path']).resolve()),use_camera_obs=False,camera_heights=256,camera_widths=256,hard_reset=False)
  e.seed(986);np.random.seed(986);e.reset()
  self.names=list(e.env.objects_dict.keys())
  self.mapping={norm(k):k for k in self.names}
  self.m=m=e.sim.model;self.d=d=e.sim.data
  self.c=c=m.camera_name2id('agentview')
  self.cam=(m.cam_pos[c].copy(),m.cam_quat[c].copy(),m.cam_fovy[c])
  self.reset(0)
  self.start={k:self.d.get_joint_qpos(e.env.objects_dict[k].joints[0]).copy() for k in self.names if len(e.env.objects_dict[k].joints)==1}
 def reset(self,i,xy=None):
  e=self.e;e.seed(817);np.random.seed(817)
  e.reset();e.robots[0].gripper.current_action[:]=0
  assert len(e.get_sim_state())==len(self.ss[i]),(self.idx,len(e.get_sim_state()),len(self.ss[i]))
  o=e.set_init_state(self.ss[i]);self.o=o
  if xy is not None:
   assert len(xy)==len(self.names)==7 and norm(self.names[1])=='basket'
   for k,p in zip(self.names,xy):
    q=self.start[k].copy();q[:2]=p;j=e.env.objects_dict[k].joints[0]
    self.d.set_joint_qpos(j,q);self.d.set_joint_qvel(j,np.zeros(6))
   e.sim.forward()
  for _ in range(10):self.tick(np.array([0,0,0,0,0,0,-1]))
  return self.o
 def tick(self,a):
  self.o=self.e.step(a)[0]
  return prop(self.o)
 def rgb(self,cam='agentview'):
  return self.e.sim.render(height=256,width=256,camera_name=cam)[::-1,::-1].copy()
 def view(self):
  return self.rgb(),self.rgb('robot0_eye_in_hand'),prop(self.o)
 def xy(self):
  return np.array([self.o[k+'_pos'][:2] for k in self.names])
 def contact(self,k):
  return bool(self.e.env.check_contact(self.e.robots[0].gripper.contact_geoms,self.e.env.objects_dict[k].contact_geoms))
 def scan(self):
  m,c=self.m,self.c;views=[self.rgb()]
  for pos in [[.39,-.62,.74],[.39,.62,.74]]:
   z=np.subtract(pos,[0,0,.04]);z/=np.linalg.norm(z);x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
   m.cam_pos[c]=pos;m.cam_quat[c]=np.roll(Rotation.from_matrix(np.stack([x,y,z],1)).as_quat(),1);m.cam_fovy[c]=49.
   self.e.sim.forward();views.append(self.rgb())
  m.cam_pos[c],m.cam_quat[c],m.cam_fovy[c]=self.cam;self.e.sim.forward()
  return np.stack(views)
 def close(self):self.e.close()
if __name__=='__main__':
 from PIL import Image
 for i in [by('swap')[6],by('object')[0],by('task','libero_spatial')[0],by('swap','libero_goal')[0],by('lan','libero_10')[0]]:
  t=time.time();r=Room(i);print('ok',i,r.lang,r.names,prop(r.o)[:3],time.time()-t)
  if i==by('swap')[6]:
   a=r.scan();Image.fromarray(np.hstack(a)).save('tri.png')
   print('centers',r.xy().round(3))
  t=time.time()
  for j in range(6):
   r.reset(j);r.scan()
  print('per scan reset',round((time.time()-t)/6,3));r.close()
