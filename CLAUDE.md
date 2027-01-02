# ripe (prototype)

`prototype`: interpretable "this looks like that" classifiers on BIOSCAN-1M and Canadian invertebrates (ProtoPNet, ProtoTree, TesNet, Deformable ProtoPNet), plus the multimodal image-and-DNA models that fuse them (ALP, CAL), built on the classifier trunks of `main`. It is `main`'s template plus these families, so `main`'s README rules apply here; this branch's README is the full reference for every config key and design choice, and the sweeps run on the Duke cluster.

## Layout

- `main.py`, `sweep.py`: one run; the W&B sweep agent. `train_alp.py`, `train_alp_scratch.py`, `train_cal.py`: the multimodal drivers. `prototree_variants.py`: the confidence-deferral frontier for ProtoTrees.
- `setup/cfg/<family>/`: run configs (`protopnet`, `prototree`, `tesnet`, `deformable`, `alp`, `cal`, `geneticcnn` and the classifier trunks); `setup/sweep/`: sweep specs; `setup/batch/`: batch manifests for `scripts/launch_sweeps.sh`.
- `src/{dataset,model,loss,optimizer,trainer}/`: one factory per module; `src/explain.py` draws the "this looks like that" figure; `src/receptive_field.py` maps a feature cell to image pixels.
- `scripts/`: the cluster-side scripts (they reach the cluster through the one central pull), `dry_run.py`, `explain.py`, `stage_backbone.py`, `make_gif.py` and `readme_protopnet_teasers.py` (the ProtoPNet gifs and their README block, both built from `saved/pp_*` runs), and the `check_*` guards on model arithmetic.
- `analysis/`: scripts behind the ALP write-ups. `docs/references.md`: what is in each reference PDF (the PDFs are gitignored).
- `saved/`: run outputs, untracked except `saved/fig/`; `saved/backbones/` holds the staged trunks and differs between mbarch and the cluster. `data/`, `src/model/pretrained/`: untracked.

## Commands

- Run: `python main.py --cfg setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml`; resume with `--resume` on `saved/<name>/cfg.yml`. ALP and CAL: `python train_alp.py --cfg setup/cfg/alp/alp_bioscan1m.yml`, `python train_cal.py --cfg setup/cfg/cal/cal_bioscan1m.yml`.
- Smoke test before an allocation: `python scripts/dry_run.py --cfg <cfg>` (`--fit 32 64 128` for peak memory), locally in the repo's `.venv`.
- Sweep: `python sweep.py --cfg setup/sweep/<spec>.yml --count N`; the cluster workflow is in the `launch-sweep` and `watch-sweeps` skills.
- After touching a model file, run the matching `scripts/check_*_equivalence.py` or `scripts/check_prototree_routing.py` (no GPU, no data, about a second each).
- There is no test suite or CI.

## Conventions

- Layout follows `~/.claude/skills/_shared/code-structure.md`: config is the only interface, batches are dicts, figures are trainer methods named in `log.visualize`.
- Write `1.0e-3`, not `1e-3`, in new YAML (the latter parses as a string).
- `Logger` reads the top-level `log` block, not `run.log`.
- `main.py` is the same file on every branch; a family hooks in through its trainer, logger or factories, never by editing it. This branch is exempt from the rule that a family keeps only its README teasers' configs, since the sweeps need theirs.

## Claude material

@.claude/LESSONS.md

- [.claude/README.md](.claude/README.md): skills, agents and diagrams, and the index of `.claude/docs/`.
- Skills: `launch-sweep`, `watch-sweeps`, `clean-runs`, `dry-run`, `commit`; agent: `check-sweep-spec`.
- [.claude/docs/](.claude/docs/): the implementation write-ups that used to be in this file (forward passes, per-family specifics, batch sizes, the model registry, ALP, CAL, cluster operations); traps and lessons are in `.claude/LESSONS.md`.
