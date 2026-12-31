# ripe

`main`: the supervised-classification template (MLP, CNN, ResNet, VGG, DenseNet trunks) with the config, dataset, trainer, logger and W&B sweep machinery that the other branches (`diffusion`, `gan`, `normalizing-flow`, `protopnet`, `prototype`, `transformer`, `vae`) are built from. The README is the full reference for every config key and design choice; read it before changing behavior.

## Layout

- `main.py`: one run, top to bottom (Logger, Trainer, epoch-0 eval, `trainer.run`, final eval and test). Takes only `--cfg`, `--resume`, `--profile`.
- `sweep.py`: W&B sweep agent; generates one config per trial and launches `main.py`.
- `setup/cfg/`: `Config` (`__init__.py`) and run configs (`<family>/<model>_<dataset>.yml` in per-family subfolders, plus `mlp_mnist.yml` and `template.yml` at the top); `setup/sweep/`: sweep specs.
- `src/{dataset,model,loss,optimizer,trainer}/`: one factory per module (`init_*`, `match name:`); `src/logger.py`, `src/utils.py`, `src/profiler.py`. `Trainer.__new__` in `src/trainer/base.py` dispatches on `model.name`.
- `analysis/`: empty package (`__init__.py` only); the README gifs are assembled from saved `predict_batch.png` frames outside the repo code.
- `saved/`: run outputs, untracked except `saved/fig/` (README gifs and diagram). Never delete under it without `git ls-files saved` first.
- `src/model/pretrained/`, `data/`: downloaded weights and datasets, untracked.

## Commands

- Install: `uv venv --python=3.13 && uv pip install -r requirements.txt` (`pyproject.toml` and `uv.lock` are gitignored).
- Run: `python main.py --cfg setup/cfg/mlp_mnist.yml` (about 25 s on GPU; the cheapest end-to-end check). Resume: `python main.py --cfg saved/<name>/cfg.yml --resume`.
- Sweep: `python sweep.py --cfg setup/sweep/<spec>.yml --count N`.
- There is no test suite or CI; verify with a short run of the affected config.

## Conventions

- Layout follows `~/.claude/skills/_shared/code-structure.md`: config is the only interface, batches are dicts, plots are trainer methods returning figures, losses reduce by sum.
- Write `1.0e-3`, not `1e-3`, in new YAML (the latter parses as a string).
- Run names refuse to overwrite an existing `saved/<name>`.
- `main.py` is the same file on every branch; a family hooks in through its trainer, logger or factories, never by editing it. A family branch keeps only the configs its README teasers run (see the `commit` skill).

## Claude material

@.claude/LESSONS.md

- [.claude/README.md](.claude/README.md): skills, agents, diagrams (skill: `commit`).
- [.claude/docs/](.claude/docs/): detailed write-ups, indexed in that README (`readme-structure.md`: how the README is laid out).
