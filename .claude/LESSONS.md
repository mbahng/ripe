Rules learned from corrections in this repo, kept by `learn-from-correction`.

## Cluster operations

### Monitoring and teardown

```
squeue -u mb625                                  # what's running
sacct -u mb625 -S now-1day --format=JobID,State,Elapsed,NodeList
tmux capture-pane -p -t <session> | tr '\r' '\n' | tail -40
scontrol show job <id> | tr ' ' '\n' | grep -E 'TimeLimit|EndTime'   # what's left
```

- **Stopping an agent**: `C-z` then `kill -9 %1` stops the *agent*, but `sweep.py` runs each trial as a `subprocess.Popen([... "main.py" ...])`, so SIGKILL on the parent **orphans the trial**, which keeps training and keeps its GPU memory. Kill the whole process group, and verify:

  ```
  C-z ; kill -9 -$(ps -o pgid= %1 | tr -d ' ')     # the group, not just the agent
  srun --jobid=<id> --overlap nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  ```

  This has cost real trials. Restarting the `convnext_small_caninv` agent on 2026-12-03 left a 12.2 GB orphan on the card; convnext_small needs 12.5 GB of a 23 GB A5000, so every subsequent trial OOM-ed. It squatted for 5 h 48 m and burned **131 of that sweep's 139 trials** before finishing its own 75 epochs and exiting, after which trials succeeded again immediately. Plain `Ctrl-C` only kills the current trial; the agent starts the next one.
- **Do not confirm a kill from a short observation window.** The orphan above looked dead because its trial directory sat at the same epoch count across a 95 s check -- but an epoch there takes ~180 s, so mid-epoch and dead are indistinguishable over that span. Confirm against `nvidia-smi` on the node, or watch for longer than one epoch.
- **A live allocation cannot be extended.** `scontrol update JobId=<id> TimeLimit=...` returns `Access/permission denied` for a normal user -- Slurm only lets users *reduce* a limit, and the partition's `MaxTime=90-00:00:00` is irrelevant to that. So the `--time` chosen at `srun` is final: if a sweep needs restarting with more time than its allocation has left, submit a **new** job. Acquire the new allocation *before* releasing the old one whenever you need at least as many GPUs as you are giving back -- the a5000 pool is routinely at 90% utilisation (12 free of 124 on 2026-12-05).
- **Closing a sweep** server-side: agents finishing does not do it. Use `wandb sweep --stop <entity>/<project>/<id>`, or `--cancel` to kill active runs.
- **Clear stale tmux sessions before a new batch.** Sessions outlive their allocations and a dead one looks identical to a pending one. All eight sessions from the 2026-12-21 batch were still alive four days after their allocations expired. `scripts/launch_sweeps.sh` *skips* a session whose name already exists, so a leftover session silently means no allocation.
- **`JOB GONE` beside a live session is the normal end state of a finished batch**, not a failure. Judge it by the allocation's age, never by whether the session exists.
- **Persist Slurm job ids; do not re-scrape them.** The `srun: job N` line scrolls out of the visible pane region within minutes, so a status check that re-scrapes reports every job as `GONE` even while all of them are RUNNING -- which is exactly what the first version of `sweep_status.sh` did. Job ids go to `saved/_batch/<manifest>.state` the first time they are seen.
- Check disk before launching: a ProtoPNet trial with per-epoch optimizer checkpoints is ~19 GB, versus ~0.3 GB without. Five sweeps of the former is ~2.4 TB.

### Bugs to check for, every time

1. **Does every swept path actually exist in the base config?** `sweep.py` prints a warning at sweep creation listing parameters that *create* a key rather than override one (`report_new_keys`). Read it. `run.optimizer.lr` was written as a sibling of the `all` block for 333 trials across five sweeps — wandb recorded the sampled lr, the optimizer never saw it, and everything trained at the base `1e-5`. Creating keys is legitimate (`log.abandon.*` does it), so the warning is advisory; you have to judge each line.
2. **Is `--trialtime` sized off the slowest config, not the mean?** Two separate batches were guillotined mid-training this way. Size it from a measurement -- batches-per-epoch × the first epoch's `it/s` on the *slowest* configuration -- not from a sibling trunk's number. Over-budgeting costs too, in search rather than in trials. On 2026-12-21 the wide ProtoTree trunks ran 547 batches at batch 64 against resnet34's 274 at 128, and the 12 h given to `pt_v16` turned out to be right: six of its seven trials finished all 76 epochs at ~11.8 h each. The 18 h given to `pt_d161` on the same reasoning bought 6 trials where resnet34 got 16. A budget that is twice what a trial needs halves the sweep.
3. **Is the metric name right?** `Logger.save` flattens to `<split>.<name>`; `metric.name` must match a flat key exactly. `log.abandon.metric` raises `KeyError` listing the valid keys if it doesn't.
4. **Coupled fields.** `run.dataset.shape` must agree with `model.in_size`; `rank`/`min_samples` change the class count that `num_classes` and `prototype_shape[0]` encode. Nothing validates this and the run dies partway.
5. **Never run `pkill -f` or `pgrep -f` over ssh with a pattern that can match your own command line.** `pkill` has killed the controlling session repeatedly. `pgrep` fails more quietly: `while pgrep -f clean_runs.py; do sleep 60; done` matches the very shell running the loop, so it waits on itself forever -- that one sat for 30 minutes after the job it was watching had finished. Kill and poll **by PID**, or bracket a character so the pattern cannot match itself (`pgrep -af "[c]lean_runs.py"`).
6. **Is one GPU running two trials?** An orphaned trial from a killed agent will happily share a GPU with its replacement; the symptom is per-epoch time roughly tripling (26 min/epoch on a job that should take 8), or -- when the two together exceed the card -- a run of trials dying at epoch 1 with `torch.OutOfMemoryError`. The message names the other process: `Process <pid> has 12.21 GiB in use ... this process has 9.82 GiB in use`. Two numbers summing to the card's capacity means a squatter, not a trial that is genuinely too big. See **Monitoring and teardown** for how to avoid making one.
7. **Never size a trunk by scanning for its last `nn.Conv2d`.** Right for a resnet, wrong for a densenet, whose final conv emits `growth_rate` (32) channels while the block it sits in outputs the concatenation of every layer before it (1024 for densenet121). Trunks expose `out_channels`; ask them.
8. **Neither budget flag can stop a sweep hung inside `wandb.agent`.** `--trialtime` is enforced by `run_trial` against the `main.py` subprocess, and `--walltime` is only checked *between* `wandb.agent` calls, so a hang in the call itself is unbounded by both. Symptom: the agent process is alive, its log ends at `wandb.wandb_agent - INFO - Running runs: []`, and `pgrep -af main.py` shows no child. Both local GeneticCNN sweeps did this and idled for 2 h 15 m past their 2 h budget. Check progress by counting trial directories on disk, not by trusting that the agent is still running.
9. **Node failures are silent in wandb.** An I/O failure on `fitz-02` killed two sweeps and they simply stopped reporting. Cross-check `squeue` against the wandb run list, not just the UI.

## Measuring

- **For a dataset this repo has swept, start from the winning trial's `cfg.yml`, not a config you write, and compare the first finished run with the registry before queueing the rest.** `model-registry.md` lists every ProtoPNet trial's sweep id and score; twelve gif runs on BIOSCAN-1M and Canadian invertebrates built from hand-written configs (ImageNet trunks, 26 epochs) scored 35-59% where the winning trials score 80%+. The trial configs are on dcc at `~/xt/ripe/saved/sweep-<id>/<trial>/cfg.yml`, and they name staged trunks under `saved/backbones/`, which have to be copied alongside.

### Two instruments, and they differ by up to 5 GB

"Peak memory" names two different quantities here, and the figures already recorded in this file are the *smaller* one:

| | what it counts | measures |
|---|---|---|
| `torch.cuda.max_memory_allocated` | live tensors | how much the model needs |
| **nvidia-smi, per process** (what `dry_run.py` reports) | allocator pool + CUDA context | **whether the run fits** |

Measured in one process, at batch 64, 494 classes:

| trunk | allocated | reserved | nvidia-smi | previously recorded |
|---|---|---|---|---|
| vgg13_bn | 7.41 | 12.48 | 12.79 | 7.4 |
| vgg16_bn | 8.04 | 12.59 | 12.90 | (7.4-8.6) |
| vgg19_bn | 8.66 | 13.02 | 13.32 | 8.6 |
| convnext_tiny | 6.88 | 7.50 | 7.80 | 6.8 |
| convnext_small | 10.93 | 11.61 | 11.91 | 10.8 |
| densenet121 | 7.94 | 8.81 | 9.11 | 7.9 |
| densenet201 | 12.42 | 13.31 | 13.62 | 12.4 |
| resnet50 | 5.43 | 6.43 | 6.74 | - |

**The last two columns settle a conflict that looked like a hardware difference and was not.** The figures under **VGG / DenseNet / ConvNeXt** were filed as A5000 numbers; they reproduce here to 0.1 GB, so they were measured on *this* card and they are `allocated`. Nothing about them was wrong except the label. The gap to the number that decides an OOM is ~1 GB on resnet/densenet/convnext but **4.7-5.4 GB on VGG**, which fragments the allocator badly -- so a VGG batch sized off the live-tensor figure is sized off a number 40% too small. Always name the instrument beside a memory figure.

### Fixed: no ProtoPNet-family dry run had ever entered the joint phase

`cheapen()` set `push_every: 1`, and `ProtoPNetTrainer.run` spends a joint epoch on a push *instead of* a training epoch. Every joint epoch was therefore a push, the backbone was never unfrozen, and the measured peak was the warm phase's. **ProtoPNet resnet50 at batch 64 read 1.5 GB; it is 7.0 GB.** Understated 4.7x, across the whole family including TesNet and Deformable. The tell was in the output the whole time -- 13-20 s per config against a classifier's 288 s, 3 epochs against 120.

`push_every` is now 2 with `joint_epochs >= 2`, so joint epoch 1 trains and epoch 2 pushes. ProtoTree was never affected -- it pushes *in addition* to training -- and that is a claim worth checking rather than asserting, so it was re-measured too: resnet34 reads 2.2/3.6/7.3 before the fix against 2.5/3.7/7.3 after, resnet50 4.2/7.7/14.4 against 4.4/7.9/14.7. Every row agrees within 0.3 GB, which is this instrument's run-to-run spread. **The ProtoPNet, TesNet, Deformable and ProtoTree rows below are all post-fix; the classifier rows are the original pass, which was never affected** (a classifier config has no `joint_epochs` to cheapen, so those runs did the full 120 epochs). The last-only phase is still not exercised by a dry run (`last_only_epochs` is cheapened to 0), but it trains the head alone and cannot set the peak.

### What a difference has to be to be real

Every number in the tables above is one sweep's best trial, and a sweep is a stochastic search: re-running the same config with a different seed re-samples the whole trajectory. Several configs have been swept **twice, independently, at full budget**, which measures that directly -- the gap between two such sweeps is what a re-run can produce with nothing changed.

| config | sweep A | sweep B | range | epochs |
|---|---|---|---|---|
| `protopnet_resnet34_bioscan1m` | 0.8379 | 0.8375 | **0.0004** | 115 |
| `protopnet_resnet50_bioscan1m` | 0.8597 | 0.8565 | **0.0032** | 115 |
| `prototree_resnet50_caninv` | 0.7055 | 0.6997 | **0.0058** | 76 |
| `prototree_resnet34_bioscan1m` | 0.7769 | 0.7689 | **0.0081** | 76 |
| `prototree_resnet50_bioscan1m` | 0.7567 | 0.7470 | **0.0097** | 76 |

**ProtoPNet sweeps repeat to within ~0.3 points; ProtoTree sweeps to within ~1 point.** So:

- **A ProtoTree difference under 0.010 is not a result.** This retires a lot of past reasoning: the staged tree's 0.7769 against the 2026-12-21 sweep's 0.7689, and 0.7759 against 0.7808 for depth 10 vs 11, are both inside one re-run's range. Where this file says a lever was "worth +0.5 points", it was worth nothing measurable.
- **It also tells you which findings are safe.** The wide-prototype sweeps landing at 0.7239 against 0.7709 are 4.7 points down, five times the noise floor; vgg16_bn's 0.5081 is 25 points below the field. Those stand.
- **ProtoTree is the noisier family by 3x**, which is consistent with its accuracy coming from discrete routing decisions rather than a smooth head.

Comparisons against a truncated sweep are not replicates and are excluded above: `protopnet_resnet18_bioscan1m` reads 0.8124 against 0.6640, but the second ran 20 epochs of 115.

## ProtoTree

### Fixed: two bugs that made `log_probabilities` a different model

`Branch.forward` picks a child by thresholding the branch's routing probability at 0.5, but it published `ps` in whatever units the internal parameterisation used. Under `log_probabilities: true` that is log s_n, and since the activation is strictly below 1 (the `1 + 1e-5` denominator), log s_n < 0 < 0.5 for **every** input: the test never fired and every sample hard-routed left into the single leftmost leaf. Soft routing was unaffected, which is exactly what made it invisible -- the only number it destroyed is the only one a ProtoTree is scored on.

Measured before the fix, on a one-branch tree at similarity 0.90, which must go right:

| `log_probabilities` | published ps | child reached |
|---|---|---|
| `false` | 0.9000 | right ✓ |
| `true` | −0.1054 | **left ✗** |

**The fix is to publish the routing probability in probability units in both parameterisations** and keep the log form only for the mixture arithmetic, rather than to special-case the threshold. Three consumers compare `info["ps"]` against 0.5 or against 1 − p -- the threshold itself, `hard_routing_leaves`, and the path-certainty statistic in `prototree_variants.py` -- and all three were wrong in the same way for the same reason, so normalising at the source fixes them together and stops the next consumer from inheriting it.

`scripts/check_hard_routing.py` pins it: a branch routes right exactly when its similarity exceeds 0.5, `forward(hard_routing=True)` agrees with `hard_routing_leaves`, and both parameterisations reach the same leaf. It builds the `Branch`/`Leaf` nodes directly, so it needs no backbone, dataset or GPU and runs in about a second. Checked against the unfixed code, where all four cases fail and every one collapses to the leftmost leaf.

**No recorded result changes.** Every `setup/cfg/prototree/*.yml` sets `log_probabilities: false` and the constructor defaults to false, so the live path was always the probability parameterisation, where `p_right` is `ps` and the code is byte-for-byte equivalent to before. Re-verified end to end after the change: the r34 ProtoTree dry run still trains and still peaks at 2.1 GB at batch 32, matching the number in **The local machine**.

**Second bug, same flag: the root's path probability was off by a factor of e.** `Branch.forward` seeded the root's arrival probability with 1 in both modes, but in log space certainty is log 1 = 0. `pa` accumulates additively there, so every node inherited a +1 offset and `exp(pa)` came out e = 2.718 times the true path probability. The soft logits absorb it -- an additive constant on every leaf cancels out of the NLL and the argmax -- which is why it was invisible. But `batch_derivative_free_update` **exponentiates** `pa`, so every leaf update was e times too large, and the accumulated counts go through a softmax, where a scale factor does not cancel. The fitted leaves came out sharper. Measured on a depth-3 tree, the same leaf fits `[0.200, 0.330, 0.216, 0.254]` with the correct root and `[0.125, 0.483, 0.153, 0.239]` with the e factor.

Both references (Nauta's and protopnext's) write 1 in both modes. Diverging from them here is deliberate: the property worth having is that the two parameterisations describe the *same model*, so that switching the flag cannot silently move a result.

**`log_probabilities: true` is now the default in all 24 configs.** Path probabilities are summed down the tree rather than multiplied, which is the numerically better form at depth 10 and the only safe one deeper. It is only safe to switch because the modes are now equivalent: `scripts/check_prototree_routing.py` asserts the soft logits agree exactly, `exp(log pa)` equals the probability-mode `pa`, and one derivative-free leaf update leaves identical leaf parameters -- and it fails on either unfixed version.

**Operational warning: do not `git pull` on the cluster while the wide-prototype sweeps are running.** `sweep.py` builds each trial's config from `base_config` on disk, so a pull mid-sweep would switch subsequent trials to the new parameterisation and make a sweep's own trials incomparable with each other.

## Harness

### Harness gotchas found while setting this up

- **`Logger` reads top-level `cfg["log"]`, not `cfg["run"]["log"]`.** Anything set under `run.log` is silently ignored. This cost three retrains: `checkpoint.every` of 5 and then 1 both still wrote only epochs 0 and 50, because the top-level block said 50. `log.abandon` lives in the same place, so a config setting it under `run.log` has **no abandon gate at all**.
- **ProtoPNet needs `conv_info()`**, which `GeneticCNN2D` lacked (ProtoTree only needs `out_channels`). Added, along with `num_layers()`.
- **Prototype visualisation crashes on DNA**: `_displayable` denormalises with 3-channel ImageNet statistics against a (4, 1, L) tensor. Set `push_visualize_every: 0` -- a barcode prototype is a sequence motif, not a patch.
- **`cfg["augmentation"]` is required even in dna mode.** `_bioscan` builds the image transform pipeline unconditionally; removing the block raises KeyError.
- **ProtoPNet accuracy arrives in the last-only phase.** The genetic model went 0.4522 at epoch 50 to 0.9620 at 95, so a coarse checkpoint interval loses the model entirely.
- **The cluster's oh-my-zsh now prompts to update at login** and swallows the `srun` typed behind it. The allocation still succeeded, so the pane looked idle while actually sitting on the compute node -- `squeue -u mb625` is the check, not the pane.
