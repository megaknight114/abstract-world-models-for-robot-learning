"""Official task files. Only language is exposed to the agent. Goal atoms are for evaluation."""
import re,collections,csv,hashlib,json,pickle,zipfile
import numpy as np
from pathlib import Path
ROOT=Path('hf')
def latin1(s,enc):
 if enc!='latin1' or not isinstance(s,str):raise ValueError
 return s.encode(enc)
class Safe(pickle.Unpickler):
 def find_class(self,m,n):
  return {('_codecs','encode'):latin1,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,('numpy._core.multiarray','_reconstruct'):np.core.multiarray._reconstruct}[m,n]
def states(path):
 with zipfile.ZipFile(path) as z:
  s=Safe(z.open(next(a for a in z.namelist() if a.endswith('/data.pkl')))).load()
  x=np.asarray(s,dtype=np.float64)
  assert x.ndim==2 and np.isfinite(x).all()
  return x
def text(s):return re.search(r'\(:language\s+([^)]*)\)',s).group(1).strip()
def read(p):
 p=Path(p);s=p.read_text()
 suite=p.parent.name;extra=len(p.parts)>4
 if not extra:suite,mode=suite.rsplit('_',1)
 else:mode=p.parts[-4]
 ip=ROOT/'init_files'/p.parent.name/(p.stem+'.pruned_init')
 g=s.split('(:goal',1)[-1].split('(:perturbation_config')[0].strip()
 atoms=re.findall(r'\(\s*(On|In|Open|Close|Turnon|Turnoff)\s+([^()]+?)\)',g)
 assert len(atoms)>0 and len(re.findall(r'\(\s*\w+',g))==len(atoms)+1,(p,g)
 return dict(suite=suite,perturb=mode,path=str(p),init=str(ip),language=text(s),atoms=[' '.join(t) for t in atoms],n=len(states(ip)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':
 rows=[read(p) for p in sorted(ROOT.rglob('*.bddl')) if not p.name.startswith('.')]
 assert len(rows)==440
 h={v['path']:v['sha256'] for v in json.load(open('hf/metadata/dataset_index.json'))['entries']}
 assert len(h)==280 and all(r['sha256']==h[r['path'][3:]] for r in rows if r['path'][3:] in h)
 with open('tasks.csv','w',newline='') as out:
  w=csv.DictWriter(out,list(rows[0].keys()));w.writeheader();w.writerows(rows)
 Path('tasks.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1))
 for r in [rows,[r for r in rows if r['perturb'] in ['lan','swap','task','object']],[r for r in rows if r['perturb'].startswith('01_')]]:
  print(len(r),collections.Counter(a.split()[0] for x in r for a in x['atoms']),sum(len(x['atoms'])>1 for x in r),collections.Counter(x['n'] for x in r))
 print('phrases',len(set(x['language'] for x in rows)))
