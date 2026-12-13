<h1 align="center">RelRL: Scene-Graph World Models with Graph-Derived Progress</h1>

## Getting started

Tested on Linux with Python 3.11 and an NVIDIA GPU. One script builds the conda environment:

```bash
git clone https://github.com/chickbong221/RelRL.git
cd RelRL
bash sim_vla/install.sh        # creates the conda env "dreamer"; add --verify to check it
conda activate dreamer
```

MS-HAB tasks also need [MS-HAB](https://github.com/arth-shukla/mshab) and its assets (`MS_ASSET_DIR`).
Logging goes to TensorBoard and Weights & Biases. Run `wandb login`, or pass `wandb.enabled=false`.

## Training logs

All training and evaluation curves are public on Weights & Biases: [RelRL project](https://wandb.ai/letuanhf-hanoi-university-of-science-and-technology/RelRL).

## Supported tasks

| Suite | Tasks | Config |
|---|---|---|
| ManiSkill | PickCube, StackCube, PegInsertionSide, PlaceSphere, PullCubeTool, PlugCharger, StackPyramid | `env=maniskill env.task=maniskill_<Task>-v1` |
| MS-HAB (tidy house) | pick, scenes A / B / C | `env=mshab_pick_a`, `mshab_pick_b`, `mshab_pick_c` |
| SO-101 (real data) | stackcube, cubes_in_cup | `sim_vla`, `--data real` |
| R2-Dreamer benchmarks | DMC, Atari 100k, Crafter, Meta-World, MemoryMaze, IsaacLab | `env=dmc_vision`, ... |

## Example usage

### Training the world model and policy

The graph model and its graph-free control on an MS-HAB pick task:

```bash
python train.py env=mshab_pick_b model=size100M_graph_simple \
    env.graph.whitelist_dir=scenegraph/configs/subtask_whitelists/tidy_house \
    model.graph.entity_vocab=19

python train.py env=mshab_pick_b model=size100M env.obs_mode=rgb
```

Any Hydra key can be overridden on the command line; `configs/configs.yaml` lists the defaults. Slurm
launchers for every arm of the paper are in `runs/`.

### SmolVLA imitation

```bash
python -m sim_vla.data.collect --env-id PickCube-v1 --num-traj 1000 --out-dir data/sim_vla_demos --name demos
python -m sim_vla.training.pipeline --task pickcube --experiment graph_progress \
    --world-steps 25000 --imitation-steps 25000 --online-steps 0 --seed 0 --device cuda \
    --save-checkpoints --out logdir/sim_vla/pickcube/graph_progress_seed0
```

Use `--experiment dreamer` for the graph-free baseline. The real SO-101 data path and the remaining
commands are in [`sim_vla/README.md`](sim_vla/README.md).

### Tests

```bash
python -m unittest discover -s tests -t .
bash sim_vla/run_tests.sh
```
