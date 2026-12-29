# Learning robot policies in abstract world models

Can a high-level controller learn useful behavior without running the full physics simulator for every training step? We trained a planner in an abstract environment, then paired it with a frozen SmolVLA policy in LIBERO-Pro Object.

## From observations to an executable plan

1. [Perception](src/perception.py) converts images into object locations and scene geometry. A [semantic interface](src/director.py) maps the instruction and current state to an intent.
2. The [abstract simulator](src/abstract.py) combines collision checks with learned models of [motion](src/motion.py), [skill success](src/cap.py) and [post-grasp state](src/landing.py). Calls to the frozen policy in MuJoCo provide supervision for the models.
3. [PPO](src/mppo.py) learns where to move, how long to move and when to delegate a skill. At [execution](src/deploy.py), the planner observes the scene again after the skill runs.
4. A separate [feedback experiment](reports/CYCLE.md) collected new execution data, updated the models and retrained the planner. The observed gain of 0.92 percentage points had a 95% interval from −0.67 to +2.50.

## Training in the abstract environment

The grid varies the number of MuJoCo episodes used for capability calibration and the number of abstract actions used for planner training. Each cell averages three seeds on the same 400 layouts across 10 objects and four perturbation types. The 14,400 evaluations are paired across policies.

| Calibration episodes | 131,072 actions | 2,097,152 actions | 8,388,608 actions |
|---:|---:|---:|---:|
| 240 | 66.42% | 78.00% | 78.00% |
| 960 | 64.17% | 76.83% | 79.17% |
| 3,840 | 66.17% | 76.58% | 77.17% |
| 15,360 | 68.17% | 79.33% | 78.17% |

At the largest calibration budget, extending short training to the middle checkpoint improved success by 11.17 percentage points. Changing the calibration budget alone at that checkpoint gave less decisive results. This comparison concerns simulated pick-and-place on Object. It does not measure real-robot transfer.

[Paired comparisons](reports/24h/GRID.md) · [Episode table](results/episodes.csv) · [Per-seed results](reports/24h/grid_evidence.json)

The archived episode table projects the original audit log onto the policy, layout, outcome and step fields. Source excerpts preserve the environment and controller logic. Retraining requires the original assets, semantic cache, checkpoints, and the [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) environment.

## Check the archive

Check all 36 policies against the same 400 layouts and recover all 12 cells, including each seed’s success rate. Run from the repository root with Python 3.10 or later. The check uses the standard library and does not require a GPU.

```sh
python3 verify.py
```

The script checks the files listed in `SHA256SUMS` and the recorded measurements. Full training and independent proof review are outside the scope of this check.
