"""Frozen, stateless Kimi semantic interface. No controller logic."""
from pathlib import Path
from functools import lru_cache
import json
NAMES='alphabet_soup bbq_sauce butter chocolate_pudding cream_cheese ketchup milk orange_juice salad_dressing tomato_sauce'.split()
VERBS=['PICK','PLACE_IN','MOVE_TO','STOP']
SPEC="""You are the semantic planner of a robot in a manipulation simulator. Choose one current intent based only on the user's instruction and the provided current observation. A low-level planner handles all metric positioning (including any necessary approach for a skill), timing and motion, using a separate geometric map. Your sensor gives the gripper contents and the basket relation when detected. A null relation means no such relation was detected. Category IDs are a general vocabulary, not a guarantee of presence. Object IDs: %s. The container ID is basket.
Interface: PICK(object) requests grasping an object with a free gripper. PLACE_IN(object) requests putting the held object in the basket. MOVE_TO(object or basket) requests only positioning. STOP requests termination.
Reply only with a JSON object with keys verb (PICK, PLACE_IN, MOVE_TO or STOP) and object (ID or null for STOP). No other fields."""
def message(task,holding=None,inside=None):
 return (SPEC % ', '.join(NAMES))+'\n'+json.dumps(dict(instruction=task,current_observation=dict(holding=holding,in_basket=inside)),sort_keys=True)
def statekey(task,holding=None,inside=None):
 import hashlib
 return hashlib.sha256(message(task,holding,inside).encode()).hexdigest()
@lru_cache(None)
def table():
 return json.loads(Path('kimi.json').read_text())
def decide(task,holding=None,inside=None):
 k=statekey(task,holding,inside)
 if k not in table():raise KeyError((task,holding,inside))
 row=table()[k]
 return row['answer'],k
