# CLAUDE.md

Operational notes for running hyperparameter sweeps on the Duke cluster. The mechanics of `sweep.py` itself (spec format, `--count` / `--walltime` / `--trialtime`, where output lands) are in `README.md` under **Hyperparameter Sweeps** — this file is the part that isn't in the code: how to drive the cluster, what each model family needs, and the mistakes that have actually cost runs.

## Skills

Four project skills in `.claude/skills/` and one project agent in `.claude/agents/` carry the sweep workflow and the porting workflow; prefer them over re-deriving these notes, and keep them in step when a procedure here changes.

| skill | for |
|---|---|
| `launch-sweep` | launching a batch: manifest, allocations, agents, verification |
| `watch-sweeps` | status, diagnosis, results, stopping an agent safely |
| `clean-runs` | pruning sweep output to reclaim disk, dry-run first |
| `dry-run` | smoke-testing a config on mbarch before it costs an allocation |

| agent | for |
|---|---|
| `check-sweep-spec` | checking specs against their base configs **before** launch, from a fresh context; `launch-sweep` spawns it for the whole manifest (script: `scripts/check_sweep_spec.py`) |

The cluster-side scripts they drive are in `scripts/` (they have to arrive through the one central pull); batch manifests are in `setup/batch/`. `scripts/check_*_equivalence.py` and `scripts/check_prototree_routing.py` are the local guards on model arithmetic -- no GPU, no data, about a second each; run the relevant one after touching a model file.

The reference PDFs this file cites by name (`Multimodal_ProtoTree.pdf`, ProtoPNeXt, the ProtoPNet supplement) are gitignored because they are 116 MB together; **`docs/references.md` records what is in each and what we took from it**, including the ProtoPNeXt findings we already implement and the one we do not.

## The environment

| | |
|---|---|
| ssh host | `dcc-cs-01` (lands on `compsci-login-01`) |
| user | `mb625` |
| repo | `~/xt/ripe` → `/usr/project/xtmp/mb625/ripe` |
| venv | `source .venv/bin/activate` inside the repo |
| partition | `compsci-gpu`, `--gres=gpu:a5000` |
| wandb | entity `bahngmc-duke-university`, project `multimodal_protopnets` |

`~/xt` is `xtmp`, a shared 400 TB filesystem mounted on every node. That matters for two reasons: all agents write into the same `saved/sweep-<id>/`, and the datasets live there too, so ten concurrent jobs contend on it.

Datasets: `bioscan1m` (506 species) and `caninv` (494 classes). Both are fixed-split with train/val/test; the trainer runs one test evaluation at the end of training.

### The local machine

`mbarch` is the Arch desktop, and the repo lives there too, so a smoke test needs no ssh. The full datasets are under `data/` -- `bioscan_1m` 8.7 GB, `canadian_invertebrates` 34 GB -- so a local run exercises the real data through the real code path.

| | |
|---|---|
| GPU | RTX 5070 Ti, 16303 MiB (~15.5 GB usable) |
| torch | 2.14.1+cu130, in the repo's own `.venv` (not `uv run`) |
| host | 16 cores, 30 GB RAM |

**It is faster than an A5000 but has two thirds of its memory**, so a config sized for the cluster can OOM here by design. Measured peaks with `scripts/dry_run.py`: ProtoTree resnet34 is 2.5 / 3.7 / 7.3 GB at batch 32 / 64 / 128, fitting `1.3 GB + 38 MiB/sample`; ProtoTree densenet161 is 9.2 GB at batch 32 and **OOMs at the cluster's own batch 64**. **Batch sizes** has the same measurement for every trunk and family, and the caveats that make these numbers mean what they say. Halve the batch locally and judge a dry run by whether it trains, not by whether it fits. A dry run costs 20-40 s.

Note `saved/backbones/` differs between the two machines: a spec whose trunk is not staged here dies in 7 s with `FileNotFoundError` on `model.pt`.

## The launch recipe

### 1. Edit, commit and push locally, pull once centrally

Work on the specs and configs in the local checkout, commit, push to `origin/prototype`, then do **one** pull on the cluster:

```
ssh dcc-cs-01 'cd ~/xt/ripe && git fetch && git reset --hard origin/prototype'
```

Never pull from inside the tmux panes. Five concurrent pulls into the same NFS checkout corrupted the repo once already.

### 2. One tmux session per sweep

Name them so they're greppable — `pt_bio50`, `pp_can152`, `rn_bio18`:

```
tmux new-session -d -s pt_bio50
tmux send-keys -t pt_bio50 'srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 \
  --mem=64G --partition=compsci-gpu --gres=gpu:a5000 --time=73:00:00 --pty zsh -i' C-m
```

- **`--mem=64G` is mandatory.** The partition default is 4.5 GB and omitting it is what OOM-killed a whole batch of trials. The `sr` wrapper has no `--mem` flag, which is why this uses `srun` directly.
- **`--cpus-per-task=16`** — the dataloaders use 8+ workers.
- **Allocate one hour more than the agent's `--walltime`** (73 h for a 72 h sweep) so the agent exits cleanly rather than being reclaimed mid-trial.

### 3. Wait for the allocation, *then* start the agent

The allocation can pend for minutes to hours. Do not type ahead of `srun` — keys sent before the shell exists are swallowed. Poll for the prompt, and **clear the pane and its scrollback before deciding** whether the node is up:

```
tmux send-keys -t pt_bio50 'clear && tmux clear-history' C-m   # before polling
tmux capture-pane -p -t pt_bio50 | tr '\r' '\n' | tail -5
```

Stale `srun: job ... has been allocated resources` lines left in the scrollback have fired launchers against sessions that were still pending. The `tr '\r' '\n'` is also required generally — tqdm's carriage returns otherwise collapse the entire pane into one unsearchable line.

**Do not detect readiness by sniffing for a shell prompt.** The prompt here is an oh-my-zsh theme whose last line is `> ripe git:(prototype)` -- no `$`, no `#` -- so the obvious test silently never fires and every agent sits unstarted while the nodes burn allocation. Take readiness from Slurm instead, which cannot drift with the shell theme:

```
pane=$(tmux capture-pane -p -t "$s" | tr '\r' '\n')
jobid=$(echo "$pane" | grep -oE 'srun: job [0-9]+' | head -1 | grep -oE '[0-9]+')
state=$(squeue -j "$jobid" -h -o "%T")
last=$(echo "$pane" | grep -v '^[[:space:]]*$' | tail -1)
# RUNNING = the allocation exists; a trailing non-srun line = the shell is up
[ "$state" = RUNNING ] && [[ "$last" != srun:* ]] && send_the_agent_command
```

Also note `tmux capture-pane` only returns the *visible* region, so a sweep URL printed minutes ago is gone. Read sweep ids off disk (`grep '^name:' saved/sweep-*/sweep.yml`), not off the pane.

Once the allocation has landed:

```
tmux send-keys -t pt_bio50 'cd ~/xt/ripe && source .venv/bin/activate && \
  python sweep.py --cfg setup/sweep/prototree_resnet50_bioscan1m.yml \
  --walltime 72 --trialtime 10' C-m
```

Each session creates its own sweep. To put several agents on *one* sweep, create it once with no budget flag and pass `--id <sweep id>` on every agent — otherwise you get N separate sweeps. (This has happened: a sweep-id scrape timed out, the launcher re-ran, and two `prototree_resnet50_caninv` sweeps appeared in the UI.)

### 4. Verify, don't assume

```
squeue -u mb625                              # all jobs RUNNING, 16 CPUs / 64 G
tmux capture-pane -p -t pt_bio50 | tr '\r' '\n' | grep -E 'Created sweep|Loading Model|Trial config'
```

After ~20 min the wandb API should show one `running` run per sweep and zero `crashed`/`failed`.

## The forward pass

What the four models compute, in one place, because the knobs the rest of this file tunes (`proto_channels`, `k_for_topk`, `depth`, `num_addon_layers`, the modality weights) are all parameters of these equations. Everything here is read off `src/model/{protopnet,prototree,alp,cal}.py`; where the code deviates from the obvious formula the deviation is stated rather than smoothed over.

### The shared stem

All four start the same way. An input x (an image in ℝ^(3×224×224), or a barcode in ℝ^(4×1×720)) goes through the trunk f and a 1×1 add-on stack g₁:

```
z = f(x) ∈ ℝ^(D₀ × H × W)        D₀ = backbone.out_channels
ẑ = g₁(z) ∈ ℝ^(D × H × W)
```

The trunk is built with `num_classes=0`, so it stops at the feature map and no head exists; `D₀` is read off `backbone.out_channels` and never by scanning for the last conv (**bug #7**). The H×W grid is 7×7 for a 224px image and 1×40 for a 720bp barcode, so a "patch" ẑ_hw ∈ ℝ^D is a square of image or a window of sequence.

The two models build g₁ differently, and the difference is not cosmetic:

| | ProtoPNet | ProtoTree |
|---|---|---|
| stack | Conv1×1(D₀→D) → ReLU → Conv1×1(D→D) → **Sigmoid** | Conv1×1(D₀→D), then `num_addon_layers − 1` × [ReLU → Conv1×1(D→D)], then **Identity** |
| D | `prototype_shape[1]` | `proto_channels`, or D₀ when it is 0 |

**ProtoTree's add-on deliberately has no sigmoid** (`include_sigmoid: false` everywhere). A sigmoid puts every patch in the positive orthant, where all cosines crowd toward 1 and the routing probabilities lose their spread; the reference refuses to build a tree with one. ProtoPNet can afford it because its head is a learned linear layer, not a probability.

Prototypes are P vectors p₁, …, p_P ∈ ℝ^D, stored as a (P, D, 1, 1) tensor. The 1×1 spatial shape is enforced: the cosine is taken over the channel dimension of a *single* patch, so a prototype is a point in latent space, not a patch template.

### ProtoPNet

Cosine distance from every prototype to every patch:

```
d_j(x)_hw ≔ 1 − ⟨ẑ_hw, p_j⟩ / (‖ẑ_hw‖ ‖p_j‖) ∈ [0, 2]
```

Computed as `1 − conv2d(normalize(ẑ), normalize(p))`: once both sides are L2-normalised along the channel axis a 1×1 convolution *is* the cosine, so there is no (B, P, D, H, W) broadcast to materialise and no ‖x‖² + ‖p‖² − 2⟨x,p⟩ rewrite to be careful about. Normalising the prototypes rather than constraining them is what keeps push exact — a prototype set equal to a real patch scores cosine 1 whatever that patch's magnitude is.

Max-pool over space, then a linear head with no bias:

```
a_j(x) ≔ 1 − min_hw d_j(x)_hw = max_hw cos(ẑ_hw, p_j) ∈ [−1, 1]
ŷ(x)   ≔ W a(x),   W ∈ ℝ^(K×P)
```

`forward` returns (ŷ, min_hw d), the second output being what the cluster and separation costs consume. Prototype j is assigned to class ⌊j / (P/K)⌋, and W is initialised to +1 on a prototype's own class and −0.5 elsewhere — `set_last_layer_incorrect_connection(-0.5)`. That init is load-bearing: the comment in the source says learning is "trash" without it.

So a ProtoPNet's whole claim is **one number per prototype**: how much the single most similar patch in this image looks like p_j. That is why `max_distance = 2.0` is published rather than re-derived, and why a prototype's evidence can be visualised as one highlighted patch.

### ProtoTree

Same stem, different activation and a completely different head.

**Activation.** Cosine passed through a ReLU, so it lands in [0, 1) rather than [−1, 1]:

```
s_j(x)_hw ≔ ReLU( ⟨ẑ_hw, p_j⟩ / (‖ẑ_hw‖_ε ‖p_j‖_ε (1 + 1e−5)) ) ∈ [0, 1)
```

The ε's are asymmetric by inheritance, not by design — inside the square root for the patch, added to the norm for the prototype — and the `1 + 1e−5` keeps the result *strictly* below 1. Both are reproduced from the reference step for step; the normalisation constant 64 scales both sides and divides back out, and exists only to keep the convolution off denormal magnitudes. **The strict `< 1` matters later**; see the latent bug at the end of this section.

**Reduction.** One number per prototype, the mean of its k strongest patches:

```
s_j(x) ≔ (1/k) Σ_{i=1}^{k} s_j(x)_(i)        k = k_for_topk, s_(1) ≥ s_(2) ≥ …
```

k = 1 is the plain max, i.e. ProtoPNet's rule. This is the knob that broke the 0.666 plateau (**ProtoTree** under Per-family specifics), and it is split out of `tree_forward` as `reduce_activations` precisely so the ALP can reduce each modality separately and route the combination.

**The tree.** A complete binary tree of depth L, built deterministically by `_init_tree`, so two trees of the same depth have *identical* structure — same leaf set, same paths, same `_out_map`. There is only one topology.

```
branches 𝓑, |𝓑| = 2^L − 1 = 1023      one prototype each, via out_map: 𝓑 → {0, …, P−1}
leaves   𝓛, |𝓛| = 2^L   = 1024
```

Branch n routes **right with probability equal to its own prototype's similarity**:

```
g_n(x) ≔ s_{out_map(n)}(x) ∈ [0, 1)
```

There is no separate gating network — the similarity *is* the probability. The probability of reaching leaf ℓ is the product along its root-to-leaf path:

```
π_ℓ(x) ≔ Π_{n ∈ path(ℓ)}  g_n(x)       if the path turns right at n
                          1 − g_n(x)   if it turns left
```

Each leaf carries unnormalised class scores θ_ℓ ∈ ℝ^K, **fitted by a derivative-free update rather than by gradient descent** (`requires_grad=False`, written in place by `batch_derivative_free_update`), giving c_ℓ ≔ softmax(θ_ℓ) ∈ Δ^(K−1). The model's output is the path-probability-weighted mixture, returned as a log so an NLL can consume it:

```
ŷ(x) ≔ Σ_{ℓ ∈ 𝓛} π_ℓ(x) c_ℓ,        logits = log ŷ(x)
```

`Branch.forward` computes this recursively as (1 − g_n)·(left subtree) + g_n·(right subtree), which unrolls to exactly that sum — and it is 2047 Python module calls per batch, which is why **ProtoTree is kernel-launch-bound, not compute-bound**.

**Hard routing.** Replace each g_n by the indicator 𝟙{g_n(x) > 0.5}. Then every π_ℓ(x) ∈ {0, 1}, exactly one leaf is reached, and

```
ŷ(x) = c_{ℓ(x)},    prediction = argmax_k c_{ℓ(x), k}
```

This is the number to report — **always hard-routed balanced accuracy**. Two consequences that explain results recorded elsewhere in this file:

- **The hard output takes only |𝓛| distinct values**, one per leaf, and the fitted leaf distributions are nearly one-hot. Measured: leaf maxprob takes **8 distinct values** across 11,651 test samples, against 11,607 for the soft output. Every sample landing in a given leaf is therefore indistinguishable, which is why leaf-maxprob deferral is almost flat and soft maxprob is the signal to use (**The same deferral frontier for ProtoTree**).
- **The soft output is a mixture over 1024 leaves, not a calibrated posterior**, which is why conformal set-size deferral transfers to ProtoPNet (whose logits go through a softmax) and not to ProtoTree.

A branch's routing probability does not depend on how its siblings routed, so the hard path can be read off the `ps` values a *soft* forward already produced — `hard_routing_leaves` does this instead of a second pass.

### ALP: one tree, two modalities

The fused tree keeps the **image** tree's topology, leaves and `out_map`, and takes the genetic tree's trunk, add-on and prototypes. Each branch gets a scalar modality weight m_n, and the only change to the forward pass is which similarity it routes on:

```
s_n^(I+G)(x^I, x^G) ≔ σ(m_n) s_n^(G)(x^G) + (1 − σ(m_n)) s_n^(I)(x^I)
```

then `route_similarities` runs exactly as above with g_n = s_n^(I+G). **σ(m) weights genetic here**, the opposite of `../protopnext-image-genetic` and of CAL below; every initialisation sign flips between the two conventions.

The fusion happens at the *similarity* level, one scalar per node, not at the logit or feature level. That is the whole architecture, and it is also the source of the ceiling analysed in **t=0.9 cannot reach 85%**: the weight is per node, so one modality choice serves every sample passing through that node, and because the root lies on all 1024 paths a nonzero image success rate forces the root to be image.

### CAL: two ProtoPNets, a predictor, and an abstention test

Per-class weights m_k over two ProtoPNet logit vectors:

```
ŷ_k ≔ σ(m_k) ŷ_k^(I) + (1 − σ(m_k)) ŷ_k^(G)
```

**σ(m) weights image here**, m is per *class* rather than per node, and the logit scales differ sharply (image [−80, 79] std 4.3, genetic [−263, −130] std 15.4), so σ = 0.5 is already genetic-dominated.

The abstention test is the part that is not an ensemble. A linear predictor ĥ estimates the genetic logits from the *image* prototype activations, ĥ: a(x^I) ↦ ℝ^K, and split conformal on val gives a per-class radius δ_j at level α. With k̂ ≔ argmax_j ŷ_j^(I), take the worst admissible genetic contribution — the predicted class hurt by falling, every rival by rising:

```
w_j ≔ σ(m_j) ŷ_j^(I) + (1 − σ(m_j)) · { ĥ_j − δ_j   if j = k̂
                                       { ĥ_j + δ_j   otherwise
d_j ≔ w_k̂ − w_j
```

**Abstain — i.e. answer from the image alone, no barcode query, and count the sample a success — iff min_{j ≠ k̂} d_j > 0.** Genetics cannot change the answer, whatever it would have said inside the conformal interval.

This is why CAL has no dial on this dataset: the radius is δ ≈ 49.8 at α = 0.05 against a genetic-logit std of 15.4, so the test only passes once (1 − σ) ≤ 0.05, i.e. once the model has discarded genetics. The activation-space variant bounds the same quantity through the genetic head corner-by-corner (`activation_bounds_to_logit_margins`) and fails identically. Details in **Why the CAL frontier is not smooth**.

### Push memory, and what the parameterisation costs

**Push does not raise peak VRAM, even though it holds a second copy of the model.** `ProtoTreeTrainer.push_eval` does `copy.deepcopy(self.model).to(self.device)` unless `push.in_place`, and **every ProtoTree config sets `in_place: false`**, so during push a whole second model sits on the card beside the training model and its three optimizers. That looks like it must be the peak. Measured, it is not:

| config | batch | `in_place: true` (no copy) | `in_place: false` (copy) |
|---|---|---|---|
| ProtoTree resnet34 | 128 | 6.8 GB | 6.8 GB |
| ProtoTree densenet161 | 32 | 8.9 GB | 8.9 GB |

Identical to the reported precision. Push runs under `no_grad`, so the training activations and their graph are freed first, and the copy fits inside the allocator pool those left behind. The high-water mark is set during the **backward pass of training**, not during push. ProtoPNet never had the question -- it pushes in place and makes no copy.

Two caveats before relying on this. It was measured on two trunks, and the margin is the size of the freed activation graph, so a config with a very large model and a very small batch -- where the copy is big relative to activations -- could still invert it; re-measure rather than assume for a new architecture. And `nvidia-smi` reports the allocator's *reserved* pool, which is a high-water mark, so this is the right instrument for the question but it cannot tell you when within the epoch the peak happened.

**`log_probabilities: true` costs about 7% of peak at a large batch.** The log path allocates the `log(1 - exp(-x))` intermediate (`expm1`/`log1p`, split at log 2) and a stacked `logsumexp` at every one of the 1023 branches:

| config | batch | `false` | `true` | delta |
|---|---|---|---|---|
| ProtoTree resnet34 | 128 | 6.8 GB | 7.3 GB | +0.5 GB |
| ProtoTree densenet161 | 32 | 8.9 GB | 9.0 GB | +0.1 GB |

It scales with batch × branches, as the arithmetic says it should. Budget for it when sizing a batch: at resnet34's 128 it is half a gigabyte, which is inside the 8% headroom `dry_run.py --fit` already reserves, but it is not free.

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



## Per-family specifics

### ResNet (`setup/sweep/resnet<N>_<dataset>.yml`)

- Sweep metric: `val.balanced_accuracy`.
- Searches `run.optimizer.all.{lr,momentum,weight_decay}` plus augmentation.
- **`CrossEntropy` reduces by `sum`**, so the gradient scales with batch size and the lr range is only valid at the config's batch size. Halve the bounds if you double the batch.
- `log.checkpoint.every: 1` — these runs are the source of the ProtoPNet and ProtoTree backbones, so losing the peak epoch loses the backbone. Setting it to 20 on the caninv sweeps cost 0.26–0.39 accuracy points on three backbones.
- ~1 h/trial; a 72 h sweep gets 60–80 trials.

### ProtoPNet (`setup/sweep/protopnet_resnet<N>_<dataset>.yml`)

- Sweep metric: `val.balanced_accuracy`.
- Initialised from a staged resnet backbone (see **Staging backbones** below) via `run.model.backbone_checkpoint`.
- Augmentation is **pinned, not swept** — to the winning values of the backbone's own run, so fine-tuning sees the input distribution the trunk was trained on.
- `log.abandon` at epoch 8 below 0.35.
- ~2–3 h/trial depending on prototypes per class.
- The resnet152 sweeps abandon heavily. The cause is `joint.backbone.lr`: every survivor was ≤1.33e-5, every abandoned trial 1.84e-5–4.97e-5, and r152 also starts slower than r50 (median epoch-8 0.55–0.59 vs 0.76–0.80). It is the search range, not a bug.

### TesNet and Deformable ProtoPNet (ported 2026-12-28)

Two more families from `../protopnext-image-genetic`, both wired the normal way -- a config under `setup/cfg/<family>/`, a model in `src/model/`, loss terms in `src/loss/regularization.py`, a `Trainer` subclass dispatched from `Trainer.__new__` -- rather than as a top-level driver script the way ALP and CAL were. `docs/references.md` records which reference files each came from; the `port-protopnet-model` skill records the procedure.

**Both are equivalent to the reference on the whole forward pass, and the checks prove it by running the reference's own modules.** `scripts/check_tesnet_equivalence.py` (12 checks) and `scripts/check_deformable_equivalence.py` (14 checks) build both arms from one seed with weights copied across, compare add-on output, prototype activations, every loss term and the logits, and both were verified to *fail* when a deviation is reintroduced -- dropping the `1 + 1e-5` (caught at 8.8e-6) and dropping the `(row, col) -> (x, y)` flip in `grid_sample` (caught at 0.498). Run them before touching either family; they need no backbone, dataset or GPU and take about a second.

| | TesNet | Deformable |
|---|---|---|
| what changes vs ProtoPNet | activation + two loss terms, no new layer | spatial prototypes, offset predictor, a fourth phase, one loss term |
| activation | reference cosine, `relu(cos)/(1+1e-5)` | same |
| `max_distance` | **1.0**, not 2.0 | **1.0**, not 2.0 |
| prototypes | `[P, 128, 1, 1]` | `[P, 128, 2, 2]` -- ph x pw *parts* |
| extra loss | `orthogonality`, `grassmannian_orthogonality` | `offset_l2` |
| phases | warm / joint / last-only | warm / **warm_pre_offset** / joint / last-only |
| optimizers | 3 | **4** |

**`max_distance` is 1.0 for both.** The ReLU puts the similarity in [0, 1), so `1 - similarity` is in (0, 1]. The cluster and separation costs invert a masked minimum against that bound; leaving it at ProtoPNet's 2.0 offsets both costs by a constant -- harmless to the gradient, wrong in the logs, and wrong in any comparison against a ProtoPNet row.

**The cosine is not the one `ProtoPNet.distances` computes**, and a family built with the reference's `lookup_activation("cosine")` must not be given it. `src/model/activations.py` holds the shared implementation; `ProtoTree.prototype_activations` is a second, inlined copy, kept because cluster sweeps depend on that file byte for byte, and the TesNet check pins the two together. Measured gap against `ProtoPNet.distances`' similarity: **0.94 overall** (the missing ReLU, on negative cosines) and **6.8e-5 where the reference is positive** (the epsilon placement and the `1 + 1e-5`).

**Deformable's prototypes have spatial extent but the comparison is still 1x1.** The parts are gathered by `grid_sample` at predicted locations, concatenated along the channel axis into one `D x ph x pw` vector, and compared against the prototype flattened the same way. That is why the family fits ProtoPNet's machinery at all. `push_patch_dim` and `unflatten_push_patch` are the two hooks that let `push` stay shared; the equivalence check asserts the round trip *and* that a pushed prototype scores the exact cosine its own patch implies (0.999944, not 1 -- the asymmetric epsilon), because inverting the reshape is necessary but not sufficient: a part-order mismatch inverts cleanly and still pairs each part with the wrong location.

#### Three reference defects, reproduced or refused on purpose

- **`OrthogonalityLoss` does not group by class.** It reshapes to `(num_prototypes_per_class, num_classes, ...)` where prototypes are laid out class-major (`j // per_class` is the class, which is what `prototype_class_identity` encodes and what push assumes), so its group k holds flat indices `{i*num_classes + k}` -- prototypes of *different* classes. `GrassmannianOrthogonalityLoss`, in the same reference file, reshapes the other way, so TesNet's two terms disagree with each other about the layout. Measured on one prototype tensor: **2.4807 the reference's way, 3.7670 grouped by class.** `run.loss.orthogonality_class_major` defaults to `false`, which reproduces the reference; `true` is the grouping the name claims and does **not** reproduce its runs.
- **`OffsetL2Cost` is fed a quantity that is not the offsets.** `_offsets_to_sample_locs` adds the latent grid index and divides by `H-1` **in place**, through a view that aliases the predictor's output, so what reaches the cost is a normalized sample *position*, minimised at the grid's top-left corner. Measured: the received tensor differs from the raw offsets by up to 3.39.
- **The offset-bias initialiser strides by the prototype height** where row-major indexing needs the width, so for `ph != pw` two parts share a bias slot. Square prototypes -- (2,2) and (3,3), the only shapes the reference itself uses -- are unaffected, so `src/model/deformable.py` refuses non-square with an explanatory error rather than reproducing the aliasing.

#### The one default that is deliberately not the reference's

**`offset_l2_target: deviation`.** Neither quantity the reference offers regularizes the deformation; both relocate the parts. The predictor's bias *is* the rigid grid (+-1 for a 2x2 at dilation 2), so penalizing the raw output drives it to zero, which puts every part on the **same centre** -- a 2x2 prototype degenerates into four copies of one vector. Measured in a 30% subsample run: the per-sample offset norm fell **19.799 -> 0.15** as soon as joint training released the offsets, *while validation accuracy rose*. That is why the term is logged every epoch: the failure makes the model a working ProtoPNet, so no accuracy metric can see it.

| `offset_l2_target` | penalizes | minimised by |
|---|---|---|
| **`deviation`** (default) | predictor output - rigid grid; **exactly 0 at init** | no deformation |
| `raw` | predictor output | every part on one centre |
| `reference` | the tensor the reference's cost receives | the grid's top-left corner |

#### The Grassmannian term needed rewriting to fit

At 506 classes it cost **12.4 GB of peak VRAM against ProtoPNet's 3.8 GB at the same batch** (resnet50, batch 32), and the reference's `mini_batch_size` does not fix that -- autograd retains every block's difference tensor, so the total retained is the same `K^2/2 x D^2` however the loop is chunked:

| method | `mini_batch_size` | peak (K=506, D=128, incl. backward) |
|---|---|---|
| `pairwise` (the reference's) | 32 | 8.46 GB |
| `pairwise` | 64 | 9.27 GB |
| `pairwise` | 128 | 11.65 GB |
| `pairwise` | None | **OOM** |
| **`gram`** (default here) | n/a | **0.16 GB** |

`gram` reaches the same Frobenius distances through `||A-B||^2 = ||A||^2 + ||B||^2 - 2<A,B>`, so it never builds a difference tensor: one `(K, K)` Gram matrix instead of a `(K, K, D^2)` one. Identical values, gradients agreeing to 1e-6 relative, both asserted in the check. Masked entries are set to 1 *before* the square root, because the diagonal is exactly zero and `sqrt'(0)` is infinite -- masking afterwards backpropagates `0 x inf = NaN`. TesNet is back to 3.8 GB -- to the *same* figure as ProtoPNet on the same trunk and batch, which is the right target: the term should cost nothing.

#### Measured: both families train, and the offset fix is worth ~9 test points

Four short local runs on `resnet50` trunks, 30% subsample, 2 warm + (2 warm_pre_offset) + 8 joint + 2 last-only epochs, batch 32. Not tuned and not comparable to the registry's full-budget numbers -- the question is only whether each family learns and whether the loss terms behave.

| family | dataset | best val | final val | final test | train CE |
|---|---|---|---|---|---|
| TesNet | bioscan1m | 0.4685 | 0.4678 | 0.4885 | 6.23 -> 1.84 |
| TesNet | caninv | 0.4203 | 0.3357 | 0.3500 | 6.20 -> 2.35 |
| **Deformable** | bioscan1m | **0.5611** | 0.5520 | **0.5768** | 6.23 -> 1.52 |
| **Deformable** | caninv | **0.4844** | 0.4272 | **0.4385** | 6.20 -> 1.93 |

Chance is 0.00198 (506 classes) and 0.00202 (494), so every run is 170-290x chance within a few epochs. **Read best-val against final-test as different epochs, not as a generalization gap** -- final val and final test agree within a point everywhere, which is the caveat **The model registry** states for every row in this file.

The `offset_l2_target` correction, same configs, same seed, nothing else changed:

| target | offset norm after joint | bioscan val / test | caninv val / test |
|---|---|---|---|
| `raw` (parts collapse to one centre) | 19.799 -> **0.15** | 0.5405 / 0.4881 | 0.4205 / 0.3519 |
| **`deviation`** | **0.000 -> 0.007-0.02** | **0.5611 / 0.5768** | **0.4844 / 0.4385** |

**+8.9 and +8.7 test points**, with train CE falling further too (2.55 -> 1.52 and 3.11 -> 1.93). Under `deviation` the term reads exactly 0.0000 through warm and warm_pre_offset, which is the check that the offsets really are frozen in those phases, then settles around 0.01 -- the parts deform slightly off the rigid grid instead of piling onto its centre.

Two behaviours in the logs that are correct and look alarming:

- **The orthogonality terms spike at exactly the push epochs** (TesNet: 0.70 -> 588 at the epoch-6 push). Push replaces prototypes with real latent patches, which are not orthogonal to each other. It recovers over the following epochs.
- **Both regularizers freeze during last-only**, reading identical values for the final epochs, because the prototypes no longer move. A constant there is the expected signature, not a stuck run.

### ProtoTree (`setup/sweep/prototree_resnet<N>_<dataset>.yml`)

- Sweep metric: `postpush_val.hard_balanced_accuracy`; convergence and abandon both key off `val.hard_balanced_accuracy`. **Always report hard-routed balanced accuracy** for ProtoTree — soft numbers are not comparable and are not what the model is for.
- `k_for_topk` is the decisive knob. All thirteen early manual runs used `k=1` and plateaued at 0.666; sweeping `{1, 3, 5}` is what broke past it.
- **`k=1` has never won a sweep and should come out of the search.** It is kept in `{1, 3, 5}` for the historical reason above, but pooled over all 63 trials of the five narrow bioscan sweeps (`sqhsmpo5`, `lncyvzgf`, `7zg2m7o5`, `i7h4i6n1`, `7qearxdp`), peak `val.hard_balanced_accuracy` by k is **k=1: n=11, mean 0.7160, best 0.7654; k=3: n=17, mean 0.7414, best 0.7766; k=5: n=35, mean 0.7464, best 0.7759.** k=1 is the worst arm in every one of the four sweeps that sampled it; k=3 and k=5 are indistinguishable and both should stay. It consumed 17% of narrow trials and **25% of the wide sweeps'** much scarcer ones. Searching `{3, 5}` buys roughly a fifth more trials for nothing.
- **Orthogonality's optimum is interior, so widening its range is not a lever.** Over the same 63 trials the best trial per sweep sat at 0.16 / 0.21 / 1.10 / 0.89 / 0.24 against a search range of 0.05-1.5 -- scattered through the middle, with no accumulation at the ceiling, and Spearman against score weak and inconsistent (+0.36, +0.10, +0.35, +0.24, -0.09). So the ConvNeXt edge-clustering rule does **not** fire here, and the very high values the wide trials chose (46, 839) are best read as the price of keeping 1023 prototypes apart in a larger latent, not as a benefit that the narrow range was cutting off. Checked specifically because the wide sweeps made it look like a missed lever; it is not.
- Backbone quality dominates everything else: the same recipe scored 0.5542 on a resnet18 trunk and 0.7062 on resnet50.
- Pinned: `warm_epochs: 15`, `joint_epochs: 60`, `depth: 10`.
- Per-dataset architecture — bioscan `proto_channels: 0` + 1 add-on layer, caninv `proto_channels: 128` + 2. Do not carry a caninv tuning result over to bioscan (orthogonality range, `proto_channels`, add-on layers and depth have each had to be un-generalised once).
- Batch 128 for r18/34/50, 64 for r101/152; `backbone_override.layers` is `layer4.1` for r18/34 and `layer4.2` otherwise.
- `push.every: 2` and `push.visualize_every: 10`. Pushing is evaluation-only — training continues from the unpushed prototypes.
- `log.abandon` at epoch 14 below 0.20 (raised from 0.08, which almost never fired).
- **ProtoTree is kernel-launch-bound, not compute-bound** — `tree_forward` makes 2047 Python module calls per batch. Raising the batch 32→128 gave 1.77× on train; with `push.every: 2` bioscan went 13.4 → ~7.5 min/epoch. Budget `--trialtime` from the *slowest* configuration, not the average: 9 h guillotined bioscan r18 at epoch 42/75, and 12 h killed all six bioscan r152 trials around epoch 60/76 with no test numbers at all.
- `F.nll_loss` reduces by **mean**, unlike the resnet CE. A larger batch does not call for a smaller lr; it means fewer updates per epoch, so if anything widen the range upward.

### VGG / DenseNet / ConvNeXt (`setup/sweep/{vgg*,densenet*,convnext*}_<dataset>.yml`)

Nine more classifier backbones alongside the five resnets, chosen to sit near resnet50's 23.5 M-parameter trunk: `vgg13_bn`/`vgg16_bn`/`vgg19_bn`, `densenet121`/`densenet161`/`densenet201`, `convnext_tiny`/`convnext_small`/ `convnext_base`. Same sweep metric (`val.balanced_accuracy`), same batch 64, same augmentation search as the resnets, so the families compare directly.

- **VGG uses the `_bn` variants.** The classifier sweep fine-tunes the whole trunk at lr up to 3e-3 under sum-reduced CE; plain VGG is unstable there.
- **ConvNeXt uses AdamW, not SGD.** Its spec drops `momentum` from the search (AdamW never reads it) and uses decoupled-decay-scale `weight_decay` (`0 .. 0.3`), not the SGD grid.
- **The first ConvNeXt lr range, `1e-7 .. 2e-5`, was too low.** It was derived, not measured -- a mean-reduced fine-tuning rate divided by batch 64 -- and the first sweeps put the optimum hard against the ceiling: convnext_small_bioscan1m peaked at lr 1.84e-5 and convnext_tiny_bioscan1m at 1.80e-5, both against a 2.0e-5 bound, with accuracy rising monotonically all the way up. Derive a bound if you must, but treat the first sweep as the measurement and widen it once the best trials cluster at an edge.
- **Batch stays 64 for all nine** so one lr range stays meaningful. Peak training memory at batch 64, as **live tensors** (`torch.cuda.max_memory_allocated`): VGG 7.4-8.6 GB, densenet121 7.9, densenet201 12.4, densenet161 ~14.7, convnext_tiny 6.8, convnext_small 10.8, convnext_base 14.3. These were measured on **mbarch, not on an A5000** -- see **Batch sizes**, which reproduces all of them to 0.1 GB on that card and gives the larger figure that actually decides whether a run fits.
- `diagnose.every` is 50, not the bioscan resnet configs' 1. Diagnostics do not affect training or the sweep metric, and dumping weights/gradients/samples every epoch across 18 sweeps is pure overhead.
- **ViT is deliberately absent.** Self-attention has no honest `conv_info()` -- after layer 1 every token sees the whole image -- so ProtoPNet's receptive field for visualization would be a fiction; its 14×14 token grid also quadruples the downstream prototype cost; and torchvision has no ViT-S, so a size-matched variant needs `timm`.

Do not port ConvNeXt from `protopnext-image-genetic`. Its `create_convnext()` builds `convnext_base` whatever variant it is asked for, then loads through the private `_load_from_state_dict(ckpt, "", {}, True, [], [], [])` with empty missing/unexpected/error lists, so every key mismatch is discarded silently: asking it for `convnext_small` returns a base model with partly random weights and no complaint. `src/model/convnext.py` builds on torchvision instead.

## Batch sizes

Every batch size in `setup/cfg/` measured against what the hardware actually allows, on mbarch (RTX 5070 Ti, 15.4 GB usable after the desktop), one `scripts/dry_run.py --random-trunk` per point. Read the two paragraphs below before reading the table: both of them changed what the numbers mean.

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

### The measurements

`cfg` is what `setup/cfg/` configures today. Datasets are collapsed: bioscan1m and caninv agree within 0.5 GB everywhere except classifier resnet152 (0.9). `MiB/sample` is the slope through the two smallest uncensored points.

| family | trunk | cfg | measured peak, nvidia-smi (GB) | MiB/sample | fits 15.4 | fits 23.6 |
|---|---|---|---|---|---|---|
| classifier | convnext_base | 64 | 32: 9.6, 64: 15.0 OOM | - | ? | ? |
| classifier | convnext_small | 64 | 32: 7.1, 64: 12.8, 128: 14.9 OOM | 182 | 64 | 112 |
| classifier | convnext_tiny | 64 | 32: 4.7, 64: 7.8, 128: 14.8 | 99 | 128 | 200 |
| classifier | densenet121 | 64 | 32: 4.8, 64: 9.1, 128: 15.0 OOM | 138 | 96 | 152 |
| classifier | densenet161 | 64 | 32: 8.5, 64: 15.0 OOM | - | ? | ? |
| classifier | densenet201 | 64 | 32: 7.3, 64: 13.9, 128: 14.9 OOM | 211 | 64 | 96 |
| classifier | geneticcnn | 64 | 128: 0.4, 256: 0.5, 512: 0.6 | ~0 | >512 | >512 |
| classifier | resnet101 | 64 | 32: 5.1, 64: 10.0, 128: 15.0 OOM | 157 | 88 | 136 |
| classifier | resnet152 | 48 | 32: 6.8, 64: 13.7, 128: 15.0 OOM | 221 | 64 | 96 |
| classifier | resnet18 | 64 | 32: 1.6, 64: 2.4, 128: 4.8 | 26 | >512 | >512 |
| classifier | resnet34 | 64 | 32: 2.0, 64: 3.1, 128: 6.2 | 35 | 384 | >512 |
| classifier | resnet50 | 64 | 32: 3.7, 64: 6.8, 128: 12.8 | 99 | 136 | 208 |
| classifier | vgg13_bn | 64 | 32: 6.3, 64: 12.0, 128: 15.0 | 182 | 72 | 112 |
| classifier | vgg16_bn | 64 | 32: 6.5, 64: 12.9, 128: 14.8 OOM | 205 | 64 | 104 |
| classifier | vgg19_bn | 64 | 32: 7.0, 64: 13.3, 128: 14.8 OOM | 202 | 64 | 104 |
| protopnet | densenet161 | 32 | 16: 4.7, 32: 8.7, 64: 15.0 OOM | 256 | 48 | 80 |
| protopnet | geneticcnn | 64 | 16: 0.4, 32: 0.4, 64: 0.5 | ~0 | >512 | >512 |
| protopnet | resnet101 | 16 | 16: 3.2, 32: 5.2, 64: 9.8 | 128 | 104 | 160 |
| protopnet | resnet152 | 8 | 16: 4.2, 32: 7.0, 64: 13.2 | 179 | 72 | 112 |
| protopnet | resnet18 | 16 | 16: 1.0, 32: 1.6, 64: 2.4 | 38 | 360 | >512 |
| protopnet | resnet34 | 32 | 16: 1.3, 32: 2.0, 64: 3.1 | 45 | 304 | 472 |
| protopnet | resnet50 | 32 | 16: 2.3, 32: 3.8, 64: 7.0 | 96 | 136 | 216 |
| protopnet | vgg16_bn | 32 | 16: 3.6, 32: 6.6, 64: 12.6 | 192 | 72 | 104 |
| tesnet | resnet50 | 32 | 16: 2.3, 32: 3.8, 64: 7.0 | 96 | 136 | 216 |
| deformable | resnet50 | 32 | 16: 2.4, 32: 3.8, 64: 7.1 | 90 | 144 | 232 |
| prototree | densenet161 | 64 | 32: 9.2, 64: 15.0 OOM | - | ? | ? |
| prototree | geneticcnn | 128 | 128: 1.5, 256: 2.6, 512: 4.8 | 9 | >512 | >512 |
| prototree | resnet101 | 64 | 32: 6.0, 64: 10.8, 128: 15.0 OOM | 154 | 80 | 128 |
| prototree | resnet152 | 64 | 32: 7.7, 64: 14.9, 128: 15.0 OOM | - | ? | ? |
| prototree | resnet18 | 128 | 32: 1.9, 64: 3.0, 128: 6.0 | 35 | 384 | >512 |
| prototree | resnet34 | 128 | 32: 2.5, 64: 3.7, 128: 7.3 | 38 | 336 | >512 |
| prototree | resnet50 | 128 | 32: 4.4, 64: 7.9, 128: 14.7 | 112 | 120 | 184 |
| prototree | vgg16_bn | 64 | 32: 7.2, 64: 13.3, 128: 14.8 OOM | 195 | 64 | 104 |

**`fits 23.6` is a projection, not a measurement**, and rests on two assumptions this card cannot test: that the curve stays linear above 15.4 GB, and that an A5000 carries the same allocator overhead. Treat it as a starting point for a dry run on the node, not as a budget. A `?` means fewer than two uncensored points -- the trunk OOMs at the second rung here, so there is no slope.

Points at 14.7-15.0 GB are **capacity-limited, not demand-limited**: the allocator compresses and cuDNN picks frugal algorithms as the card fills, so the curve bends. vgg13_bn reads 6.3 / 12.0 / 15.0 at 32 / 64 / 128 and genuinely trains at 128, where the 32-to-64 slope predicts 23 GB. That is why the slope column uses only the two smallest clean points, and why a ceiling-pinned reading must never be extrapolated from.

### Memory is set by the trunk and the batch; the prototype head is free

At batch 64, every family on one trunk lands within a gigabyte:

| trunk | classifier | ProtoPNet | ProtoTree |
|---|---|---|---|
| resnet18 | 2.4 | 2.4 | 3.0 |
| resnet34 | 3.1 | 3.1 | 3.7 |
| resnet50 | 6.8 | 7.0 | 7.9 |
| resnet101 | 10.0 | 9.8 | 10.8 |
| resnet152 | 13.7 | 13.2 | 14.9 |
| vgg16_bn | 12.9 | 12.6 | 13.3 |
| densenet161 (b=32) | 8.5 | 8.7 | 9.2 |

ProtoPNet costs what the bare classifier costs; ProtoTree adds 0.4-1.2 GB for the 1023-prototype routing layer. **TesNet and Deformable are indistinguishable from ProtoPNet** -- 7.0 / 7.0 / 7.1 GB on resnet50 at batch 64 -- so neither family needs its own memory budget, and the 2x2 parts and the offset predictor cost nothing measurable. So a new config's batch can be read off its trunk's row; only a new *trunk* needs measuring.

### The ProtoPNet batch sizes are arbitrary, and several are far too small

| trunk | cfg batch | fits on an A5000 (projected) |
|---|---|---|
| resnet152 | **8** | ~112 |
| resnet101 | **16** | ~160 |
| resnet18 | **16** | >512 |
| resnet34 | 32 | ~472 |
| resnet50 | 32 | ~216 |
| vgg16_bn | 32 | ~104 |
| densenet161 | 32 | ~80 |

Nothing in the configs explains the ordering -- resnet18 runs at half resnet34's batch while needing a third of the memory, and resnet152 runs at 8 where its own measurement says a hundred-odd fits. **This is confirmed, not suspected**, and it is the finding this file previously carried as an open question about resnet18-at-16 versus resnet50-at-32; the r152 and r101 cases are much larger than that one.

**Raising them does not require touching the learning rates.** The reduction trap recorded under **ResNet** -- sum-reduced `CrossEntropy`, so the gradient scales with batch and an lr range is only valid at one batch size -- is a *classifier* property. `SupervisedTrainer` builds its loss with `init_loss`, whose `CrossEntropy` defaults to `reduction='sum'`; `ProtoPNetTrainer` calls `torch.nn.functional.cross_entropy` directly, which is mean-reduced, and TesNet and Deformable inherit that call. So the ProtoPNet-family lr ranges are batch-independent and a larger batch changes gradient noise and wall clock, not scale. It does make the result a different draw, so a raised batch is a re-run, not a continuation.

## Staging backbones

ProtoPNet and ProtoTree both start from a swept resnet. Copy (don't symlink — sweep dirs get pruned) the winning checkpoint to a stable path with provenance:

```
saved/backbones/<dataset>_<arch>/model.pt
saved/backbones/<dataset>_<arch>/cfg.yml
saved/backbones/<dataset>_<arch>/source.json   # sweep, trial, epoch, score, dataset, arch
```

**Provenance has two valid shapes, and demanding the first of everything is a bug.** A sweep trial is identified by `sweep` + `trial` + `epoch`; a hand-trained model has none of those and is identified by a `source` path. `audit_backbones.py` first required the sweep form of every artifact and so warned about three models for lacking ids they can never have.

**Use `scripts/stage_backbone.py`; it is the only thing that should write `source.json`.** Writing it by hand let three schemas into `saved/backbones/` — the resnets carried the full set, the `*_506` dirs said `run` instead of `trial` and omitted `dataset`/`arch`, and the densenet161/vgg16_bn dirs recorded only a source path. All are normalised now, and `scripts/audit_backbones.py` loads every staged trunk through both models to keep it that way.

Fourteen trunks are staged: `{bioscan1m,caninv}_resnet{18,34,50,101,152}`, `bioscan1m_{densenet161,vgg16_bn,geneticcnn}`, plus five unreferenced legacy `resnet*_506` copies. `resnet50_caninv_494_v3` has no provenance at all and nothing points at it.

**Every trunk loads by one mechanism**: the flat classifier `state_dict` is re-prefixed onto `backbone.`, keys matching `HEAD_PREFIXES` are dropped, and the remaining key set must match exactly. `geneticcnn` was the exception until `fc1.` was added to those prefixes — its head is not called `fc`, so it had to be stripped by hand at staging.

## The model registry

Every trained model's best numbers, with the machine and path. Regenerate with `python scripts/model_registry.py --root saved --classes 506`, which reads `metrics.json` rather than this table. Paths are relative to the repo root on the machine named: **dcc** is `dcc-cs-01:~/xt/ripe/`, **local** is `~/Research/ripe/`.

Five things to know before reading a row:

- **val and test are the same epoch.** The trainer evaluates on test once, at the end of training, so a peak-val epoch usually has no test number at all. Pairing a peak val against a final test invents a val/test gap -- read naively, one ALP run looks like 0.9159 val against 0.7344 test. `peak` is the best val epoch, reported separately so the two are never confused.
- **ProtoTree rows are hard-routed balanced accuracy**, everything else plain balanced accuracy. ProtoTree sweeps *rank* by `postpush_val.hard_balanced_accuracy`, which tracks `val` to within a point (0.7681 against 0.7694 on the staged tree). There is no `postpush_test`, so every ProtoTree test number here is the **unpushed** tree.
- **Scores compare only within one class count.** Everything is bioscan1m at 506 species unless the row says caninv (494). A `min_samples=400` resnet18 scoring 0.9677 exists and is not comparable to anything here.
- **A staged checkpoint's score is its own epoch's**, not the run's. `bioscan1m_resnet34` is staged at epoch 45 (val 0.8324) out of a trial whose final epoch read 0.8265, and `prototree_gen_bioscan1m_1024` is staged at epoch 480, which has **no test pass at all** -- its 0.9029 comes from `D_t0.0`, the ALP at t=0 that reproduces the base tree, measured through `train_alp`'s own evaluate.
- **A multimodal row without a success rate says nothing.** `cal_ce_only` posts the highest test accuracy in the whole file (0.9184) at a 0% success rate: it is the genetic model, queried on every specimen.

### Classifier trunks (bioscan1m, 506 species)

Fourteen architectures swept; the staged eight are marked. `staged` is the epoch copied into `saved/backbones/`, and its val is that epoch's.

| trunk | val | test | peak | staged | sweep/trial | where |
|---|---|---|---|---|---|---|
| **densenet161** | 0.8604 | 0.8583 | **0.8647** | ep 45 ✓ | `saved/sweep-k03jfrpr/3l9ksido` | dcc |
| resnet152 | - | - | 0.8612 | ep 35 ✓ | `saved/sweep-zc2pzm7i/gzy25wsq` | dcc |
| densenet121 | 0.8499 | 0.8520 | 0.8566 | | `saved/sweep-bun23ckw/f1ayjqlm` | dcc |
| resnet50 | 0.8553 | 0.8512 | 0.8553 | ep 49 ✓ | `saved/sweep-vrqytzep/tli3q81e` | dcc |
| densenet201 | 0.8540 | 0.8528 | 0.8540 | | `saved/sweep-wn70hdo7/cf0p2te9` | dcc |
| resnet101 | 0.8509 | 0.8487 | 0.8540 | ep 40 ✓ | `saved/sweep-umftnxqm/ch185x0r` | dcc |
| vgg16_bn | 0.8398 | 0.8386 | 0.8420 | ep 48 ✓ | `saved/sweep-tq4d7yo6/8o0jria6` | dcc |
| vgg13_bn | 0.8305 | 0.8352 | 0.8390 | | `saved/sweep-8etqcngn/k903n5oi` | dcc |
| vgg19_bn | 0.8349 | 0.8291 | 0.8349 | | `saved/sweep-tqjcu6mr/d504mzte` | dcc |
| resnet34 | 0.8265 | 0.8344 | 0.8324 | ep 45 ✓ | `saved/sweep-b6w5kgz5/sbz5q6zv` | dcc |
| convnext_tiny | 0.8310 | 0.8289 | 0.8319 | | `saved/sweep-idhdey27/3cvcqa7i` | dcc |
| convnext_small | 0.8281 | 0.8347 | 0.8302 | | `saved/sweep-zk1nnj2r/x9smqyd1` | dcc |
| resnet18 | 0.8258 | 0.8214 | 0.8258 | ep 49 ✓ | `saved/sweep-bvsbits6/wwbop7p0` | dcc |
| **geneticcnn** (dna) | - | - | **0.9889** | ep 96 ✓ | sweep `g3swq76r/ds0artho`, **pruned** | dcc |

**Correction (2026-12-28):** `sweep-h7jtbqvc` was listed here as a second bioscan1m densenet161 sweep. It is `densenet161_caninv` -- its `sweep.yml` names that config and its trials carry `num_classes: 494` -- so it was a 494-class row sitting in a 506-class table, exactly the comparison the third caveat above forbids. Moved to the caninv line below (best val 0.8641).

caninv (494 classes), staged trunks only: densenet161 0.8641 (sweep `h7jtbqvc`), resnet152 0.8598 (ep 48), resnet50 0.8451 (ep 81), resnet101 0.8371 (ep 80, trial peak 0.8397), resnet34 0.8200 (ep 117), resnet18 0.8112 (ep 100, trial peak 0.8147), geneticcnn 0.9945 (ep 64).

### ProtoPNet (balanced accuracy)

| trunk | val | test | peak | path | where |
|---|---|---|---|---|---|
| **geneticcnn** (dna) | **0.9620** | **0.9648** | 0.9620 | `saved/protopnet_geneticcnn_bioscan1m/0095`, staged `saved/backbones/protopnet_gen_bioscan1m` | dcc |
| densenet161 | 0.8555 | 0.8524 | **0.8596** | `saved/sweep-vno759la/xv4q2y0w` | dcc |
| **resnet50** (the staged image model) | 0.8520 | 0.8511 | 0.8559 | `saved/sweep-fvf0r70j/4podkxnx`, staged `saved/backbones/protopnet_img_resnet50_bioscan1m` | dcc |
| resnet50 (2026-12-21 sweep) | 0.8468 | 0.8510 | 0.8503 | `saved/sweep-a16a81im/2rp8gk16` | dcc |
| resnet101 | 0.8407 | 0.8439 | 0.8471 | `saved/sweep-1kr00vdg/8ynywik6` | dcc |
| resnet34 | 0.8329 | 0.8372 | 0.8379 | `saved/sweep-ycm0ffpc/27dd9qgf` | dcc |
| vgg16_bn | 0.7869 | 0.7944 | 0.7928 | `saved/sweep-m2kn7mhu/51qhz88x` | dcc |

### ProtoTree (hard-routed balanced accuracy, depth 10 unless noted)

| trunk | val | test | peak | path | where |
|---|---|---|---|---|---|
| **geneticcnn** (dna, `proto_channels: 1024`) | 0.8916 | **0.8999** | 0.8969 | `saved/gpt_bio_I_1024` (ep 499) | local |
| geneticcnn, staged ep 480 | 0.8958 | 0.9029 | - | `saved/backbones/prototree_gen_bioscan1m_1024` | both |
| geneticcnn, depth 11 | 0.7989 | 0.8068 | 0.8246 | `saved/prototree_gen_d11` | local |
| resnet34, depth 11 | 0.7733 | 0.7744 | **0.7808** | `saved/prototree_img_r34_d11` | local |
| **resnet34** (the staged image tree) | 0.7694 | 0.7759 | 0.7766 | `saved/sweep-sqhsmpo5/wu8uisfw`, staged `saved/backbones/prototree_img_resnet34_bioscan1m` | dcc / local |
| resnet101 | 0.7740 | 0.7685 | 0.7768 | `saved/sweep-q333tkv1/yihacz5b` | dcc |
| resnet34 (2026-12-21 sweep) | 0.7672 | 0.7647 | 0.7709 | `saved/sweep-lncyvzgf/5mk1myfj` | dcc |
| densenet161 | 0.7599 | 0.7584 | 0.7677 | `saved/sweep-7qearxdp/jcitzamn` | dcc |
| resnet152 | - | - | 0.7578 | `saved/sweep-i2s9sibz/s115t73u` | dcc |
| resnet50 | 0.7488 | 0.7550 | 0.7505 | `saved/sweep-7zg2m7o5/ctm3sws5` | dcc |
| resnet18 | 0.6919 | 0.7065 | 0.7066 | `saved/sweep-c0n3g1n0/e8zhlvtu` | dcc |
| vgg16_bn | 0.5116 | 0.5086 | 0.5248 | `saved/sweep-by3193nt/fi6n8tup` | dcc |

### Multimodal (bioscan1m)

Success rate is the fraction of **samples** classified with no genetic node on their hard path, measured on val for ALP and on test for CAL. Accuracy without it is not a result.

| model | success | val | test | peak val | path | where |
|---|---|---|---|---|---|---|
| **ALP `alpY_hilr_s2`** (K=35, proto lr 0.01) | 6.6% | 0.8499 | **0.8484** | 0.8585 | `saved/alpY_hilr_s2` | local |
| ALP `alpW_top35_hilr` | 4.9% | 0.8490 | 0.8478 | 0.8525 | `saved/alpW_top35_hilr` | local |
| ALP `alpT_top35` (K=35) | 5.2% | 0.8404 | 0.8400 | 0.8437 | `saved/alpT_top35` | local |
| ALP `alpN_t0.9_balleaf` | 16.0% | 0.8054 | 0.8053 | 0.8077 | `saved/alpN_t0.9_balleaf` | local |
| ALP `alpR_t0.9_d11_balleaf` (depth 11) | 13.9% | 0.8068 | 0.8047 | 0.8089 | `saved/alpR_t0.9_d11_balleaf` | local |
| ALP `alpK_t0.9_reg` | 55.3% | 0.7951 | 0.7946 | 0.7987 | `saved/alpK_t0.9_reg` | local |
| CAL `cal_g1e4` | 92.1% | - | 0.8532 | - | `saved/cal_g1e4` | dcc |
| **CAL `cal_bioscan1m`** | **100.0%** | - | **0.8523** | - | `saved/cal_bioscan1m` | dcc |
| CAL `cal_ce_only` -- **degenerate** | **0.0%** | - | 0.9184 | - | `saved/cal_ce_only` | dcc |
| ALP t=1.0 / t=0.0 -- **degenerate** | 0% image | 0.8965 | 0.9035 | - | `saved/alp2_t1.0`, `saved/D_t0.0` | local |

The two degenerate rows are the genetic model under another name and must never be quoted as multimodal results. The deferral frontiers are not checkpoints -- they are post-hoc evaluations of an (image, genetic) pair -- so their curves live in their own sections above rather than here.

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

### Every full-budget sweep, with spread

All 55 sweeps that ran a full schedule, with the best trial and the spread among the trials that survived pruning. Regenerate with `scripts/sweep_stats.py` (on the cluster: `python3 scripts/sweep_stats.py saved`), which reads `metrics.json` and each sweep's own `metric.name`.

**The three `*_wide` sweeps are deliberately absent from this table.** They were still running when it was regenerated, and `sweep_stats.py` cannot tell a trial that finished from one that is mid-schedule -- it read in-flight trials as final and reported `2ng2ejoi` as `0.6396 +- 0.1427, worst 0.4748`, where the worst figure was a trial that had simply not got there yet. A running sweep has no place in a table of finished ones; **In flight** below carries their live numbers instead.

**`n kept` is not the number of trials run.** `clean-runs` keeps the top 3 by the sweep's metric, so the spread below is among the *survivors* and is a lower bound on the search's true spread -- it says how peaked the top of the search was, not how variable the config is. For that, use the replicate table above. Sweeps whose trials all died early (13 of them, 2-8 epochs: OOMs, bad lr ranges, the `run.optimizer.lr` key bug) are omitted.

| config | sweep | n kept | best | top-3 mean ± sd | worst kept | median ep |
|---|---|---|---|---|---|---|
| `convnext_small_bioscan1m` | `zk1nnj2r` | 3 | **0.8398** | 0.8326 ± 0.0064 | 0.8278 | 50 |
| `convnext_small_caninv` | `was7yql4` | 3 | **0.8533** | 0.8432 ± 0.0088 | 0.8371 | 120 |
| `convnext_tiny_bioscan1m` | `xcm9oohq` | 3 | **0.8236** | 0.8215 ± 0.0018 | 0.8202 | 50 |
| `convnext_tiny_caninv` | `idhdey27` | 3 | **0.8347** | 0.8329 ± 0.0016 | 0.8319 | 120 |
| `densenet121_bioscan1m` | `bun23ckw` | 3 | **0.8566** | 0.8546 ± 0.0018 | 0.8532 | 50 |
| `densenet121_caninv` | `v9mew5it` | 3 | **0.8486** | 0.8480 ± 0.0007 | 0.8473 | 120 |
| `densenet161_bioscan1m` | `k03jfrpr` | 3 | **0.8647** | 0.8636 ± 0.0011 | 0.8624 | 50 |
| `densenet161_caninv` | `h7jtbqvc` | 3 | **0.8641** | 0.8635 ± 0.0007 | 0.8627 | 120 |
| `densenet201_bioscan1m` | `wn70hdo7` | 4 | **0.8573** | 0.8570 ± 0.0003 | 0.8540 | 50 |
| `densenet201_caninv` | `lgvismdp` | 3 | **0.8532** | 0.8491 ± 0.0047 | 0.8440 | 120 |
| `resnet101_bioscan1m` | `umftnxqm` | 3 | **0.8540** | 0.8502 ± 0.0036 | 0.8468 | 50 |
| `resnet101_caninv` | `o9xerypc` | 3 | **0.8397** | 0.8371 ± 0.0023 | 0.8355 | 120 |
| `resnet152_bioscan1m` | `zc2pzm7i` | 3 | **0.8612** | 0.8484 ± 0.0110 | 0.8418 | 48 |
| `resnet152_caninv` | `56chxbas` | 3 | **0.8598** | 0.8498 ± 0.0089 | 0.8426 | 84 |
| `resnet18_bioscan1m` | `bvsbits6` | 3 | **0.8258** | 0.8251 ± 0.0012 | 0.8237 | 50 |
| `resnet18_caninv` | `p66tskdg` | 3 | **0.8147** | 0.8136 ± 0.0010 | 0.8128 | 120 |
| `resnet34_bioscan1m` | `b6w5kgz5` | 3 | **0.8324** | 0.8317 ± 0.0011 | 0.8305 | 50 |
| `resnet34_caninv` | `zv6y2za0` | 3 | **0.8200** | 0.8172 ± 0.0037 | 0.8130 | 120 |
| `resnet50_bioscan1m` | `vrqytzep` | 3 | **0.8553** | 0.8542 ± 0.0011 | 0.8532 | 50 |
| `resnet50_caninv` | `7ugw1cmw` | 3 | **0.8490** | 0.8481 ± 0.0008 | 0.8474 | 120 |
| `vgg13_bn_bioscan1m` | `8etqcngn` | 3 | **0.8390** | 0.8368 ± 0.0022 | 0.8347 | 50 |
| `vgg13_bn_caninv` | `gfveg885` | 3 | **0.8216** | 0.8184 ± 0.0047 | 0.8129 | 120 |
| `vgg16_bn_bioscan1m` | `tq4d7yo6` | 3 | **0.8420** | 0.8397 ± 0.0022 | 0.8377 | 50 |
| `vgg16_bn_caninv` | `szcxbbrg` | 3 | **0.8435** | 0.8383 ± 0.0045 | 0.8356 | 120 |
| `vgg19_bn_bioscan1m` | `tqjcu6mr` | 3 | **0.8349** | 0.8309 ± 0.0041 | 0.8267 | 50 |
| `vgg19_bn_caninv` | `o8uu3mjw` | 3 | **0.8244** | 0.8220 ± 0.0027 | 0.8190 | 120 |
| `protopnet_densenet161_bioscan1m` | `vno759la` | 3 | **0.8596** | 0.8523 ± 0.0064 | 0.8472 | 104 |
| `protopnet_resnet101_bioscan1m` | `1kr00vdg` | 3 | **0.8471** | 0.8441 ± 0.0027 | 0.8418 | 115 |
| `protopnet_resnet101_caninv` | `p3k22mpe` | 3 | **0.8305** | 0.8281 ± 0.0023 | 0.8260 | 115 |
| `protopnet_resnet152_caninv` | `e1gtj50b` | 3 | **0.8222** | 0.8201 ± 0.0023 | 0.8177 | 115 |
| `protopnet_resnet18_bioscan1m` | `f651doxx` | 3 | **0.8124** | 0.8102 ± 0.0021 | 0.8082 | 110 |
| `protopnet_resnet18_caninv` | `jiy466fi` | 3 | **0.7919** | 0.7909 ± 0.0011 | 0.7897 | 115 |
| `protopnet_resnet34_bioscan1m` | `ycm0ffpc` | 3 | **0.8379** | 0.8368 ± 0.0011 | 0.8357 | 115 |
| `protopnet_resnet34_bioscan1m` | `whcp7733` | 3 | **0.8375** | 0.8367 ± 0.0013 | 0.8352 | 115 |
| `protopnet_resnet34_caninv` | `qvs4h2qx` | 3 | **0.8132** | 0.8109 ± 0.0025 | 0.8083 | 115 |
| `protopnet_resnet50_bioscan1m` | `fvf0r70j` | 4 | **0.8597** | 0.8582 ± 0.0015 | 0.8559 | 115 |
| `protopnet_resnet50_bioscan1m` | `a16a81im` | 4 | **0.8565** | 0.8542 ± 0.0028 | 0.8503 | 115 |
| `protopnet_resnet50_caninv` | `f147pild` | 3 | **0.8299** | 0.8294 ± 0.0004 | 0.8291 | 115 |
| `protopnet_vgg16_bn_bioscan1m` | `m2kn7mhu` | 3 | **0.7971** | 0.7944 ± 0.0024 | 0.7928 | 115 |
| `prototree_densenet161_bioscan1m` | `7qearxdp` | 3 | **0.7659** | 0.7479 ± 0.0170 | 0.7321 | 76 |
| `prototree_resnet101_bioscan1m` | `q333tkv1` | 3 | **0.7768** | 0.7733 ± 0.0047 | 0.7680 | 76 |
| `prototree_resnet101_caninv` | `zyxjshz3` | 3 | **0.7183** | 0.7155 ± 0.0026 | 0.7130 | 76 |
| `prototree_resnet152_caninv` | `5q04z1rq` | 3 | **0.7179** | 0.7150 ± 0.0033 | 0.7114 | 76 |
| `prototree_resnet18_bioscan1m` | `c0n3g1n0` | 3 | **0.7084** | 0.7043 ± 0.0035 | 0.7018 | 76 |
| `prototree_resnet18_caninv` | `9nxsdwry` | 3 | **0.6318** | 0.6313 ± 0.0006 | 0.6306 | 76 |
| `prototree_resnet34_bioscan1m` | `sqhsmpo5` | 3 | **0.7769** | 0.7741 ± 0.0027 | 0.7717 | 76 |
| `prototree_resnet34_bioscan1m` | `lncyvzgf` | 3 | **0.7689** | 0.7675 ± 0.0022 | 0.7650 | 76 |
| `prototree_resnet34_caninv` | `j3xf9fc1` | 3 | **0.7135** | 0.7046 ± 0.0084 | 0.6968 | 76 |
| `prototree_resnet50_bioscan1m` | `7zg2m7o5` | 4 | **0.7567** | 0.7547 ± 0.0030 | 0.7477 | 76 |
| `prototree_resnet50_bioscan1m` | `i7h4i6n1` | 3 | **0.7470** | 0.7293 ± 0.0153 | 0.7200 | 76 |
| `prototree_resnet50_caninv` | `t5pl80vb` | 3 | **0.7055** | 0.7019 ± 0.0031 | 0.6997 | 76 |
| `prototree_resnet50_caninv` | `i4pt05cg` | 3 | **0.6997** | 0.6695 ± 0.0433 | 0.6199 | 76 |
| `prototree_vgg16_bn_bioscan1m` | `by3193nt` | 3 | **0.5081** | 0.5034 ± 0.0068 | 0.4956 | 76 |

## Monitoring and teardown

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

## Bugs to check for, every time

1. **Does every swept path actually exist in the base config?** `sweep.py` prints a warning at sweep creation listing parameters that *create* a key rather than override one (`report_new_keys`). Read it. `run.optimizer.lr` was written as a sibling of the `all` block for 333 trials across five sweeps — wandb recorded the sampled lr, the optimizer never saw it, and everything trained at the base `1e-5`. Creating keys is legitimate (`log.abandon.*` does it), so the warning is advisory; you have to judge each line.
2. **Is `--trialtime` sized off the slowest config, not the mean?** Two separate batches were guillotined mid-training this way. Size it from a measurement -- batches-per-epoch × the first epoch's `it/s` on the *slowest* configuration -- not from a sibling trunk's number. Over-budgeting costs too, in search rather than in trials. On 2026-12-21 the wide ProtoTree trunks ran 547 batches at batch 64 against resnet34's 274 at 128, and the 12 h given to `pt_v16` turned out to be right: six of its seven trials finished all 76 epochs at ~11.8 h each. The 18 h given to `pt_d161` on the same reasoning bought 6 trials where resnet34 got 16. A budget that is twice what a trial needs halves the sweep.
3. **Is the metric name right?** `Logger.save` flattens to `<split>.<name>`; `metric.name` must match a flat key exactly. `log.abandon.metric` raises `KeyError` listing the valid keys if it doesn't.
4. **Coupled fields.** `run.dataset.shape` must agree with `model.in_size`; `rank`/`min_samples` change the class count that `num_classes` and `prototype_shape[0]` encode. Nothing validates this and the run dies partway.
5. **Never run `pkill -f` or `pgrep -f` over ssh with a pattern that can match your own command line.** `pkill` has killed the controlling session repeatedly. `pgrep` fails more quietly: `while pgrep -f clean_runs.py; do sleep 60; done` matches the very shell running the loop, so it waits on itself forever -- that one sat for 30 minutes after the job it was watching had finished. Kill and poll **by PID**, or bracket a character so the pattern cannot match itself (`pgrep -af "[c]lean_runs.py"`).
6. **Is one GPU running two trials?** An orphaned trial from a killed agent will happily share a GPU with its replacement; the symptom is per-epoch time roughly tripling (26 min/epoch on a job that should take 8), or -- when the two together exceed the card -- a run of trials dying at epoch 1 with `torch.OutOfMemoryError`. The message names the other process: `Process <pid> has 12.21 GiB in use ... this process has 9.82 GiB in use`. Two numbers summing to the card's capacity means a squatter, not a trial that is genuinely too big. See **Monitoring and teardown** for how to avoid making one.
7. **Never size a trunk by scanning for its last `nn.Conv2d`.** Right for a resnet, wrong for a densenet, whose final conv emits `growth_rate` (32) channels while the block it sits in outputs the concatenation of every layer before it (1024 for densenet121). Trunks expose `out_channels`; ask them.
8. **Neither budget flag can stop a sweep hung inside `wandb.agent`.** `--trialtime` is enforced by `run_trial` against the `main.py` subprocess, and `--walltime` is only checked *between* `wandb.agent` calls, so a hang in the call itself is unbounded by both. Symptom: the agent process is alive, its log ends at `wandb.wandb_agent - INFO - Running runs: []`, and `pgrep -af main.py` shows no child. Both local GeneticCNN sweeps did this and idled for 2 h 15 m past their 2 h budget. Check progress by counting trial directories on disk, not by trusting that the agent is still running.
9. **Node failures are silent in wandb.** An I/O failure on `fitz-02` killed two sweeps and they simply stopped reporting. Cross-check `squeue` against the wandb run list, not just the UI.

## Multimodal (ALP)

`train_alp.py` fuses a trained image ProtoTree and a trained genetic ProtoTree into one tree whose every internal node routes on `σ(m_n)·s_n^(G) + (1 − σ(m_n))·s_n^(I)`.

- **`σ(m)` weights genetic here**, the opposite of `../protopnext-image-genetic`, whose `get_modality_weights` returns `img_weights = sigmoid(m)`. Same model under `m → −m`, but every initialisation sign flips: image is `−τ` here and `+10` there. Do not copy signs across without flipping them.
- **Measure leaf accuracy on val, not train.** The image tree scores 0.997 on the split it was fitted on against 0.777 on val, so a train-based threshold marks nearly every path image-sufficient (736/1023 image nodes vs 588/1023) and leaves the genetic modality nothing to do. The reference uses `val_loader`.
- The polarization loss must go through `logsigmoid`. The reference's clamp-and-log form returns `nan` once the weights are clipped, because in float32 `sigmoid(20)` rounds to exactly 1.0.
- The dataset runs in **image** mode, not dna: its batches already carry the paired barcode under `"gen"`, which is the pair ALP consumes.
- Both trees must share depth and class count -- the modality weight is per internal node, so the node sets have to correspond.

### Why the node-level threshold sweep is a step function

Sweeping `t` over {0, 0.2, 0.4, 0.6, 0.8, 1.0} on bioscan1m gives test hard balanced accuracy 0.7777 / 0.7780 / 0.7793 / 0.7791 / 0.7794 / 0.9035 -- flat at the image tree's level for every *trained* threshold, then a 12.6-point jump at the all-genetic endpoint. Four things were ruled out and one confirmed:

- **Not a bimodal `acc_l`.** 410 of 519 reached leaves have per-leaf accuracy strictly between 0 and 1, cleanly unimodal. The threshold sweeps smoothly.
- **Not the depth regulariser.** It works exactly as designed -- genetic nodes scale 0.6 / 1.9 / 4.4 / 8.7% with t, expected barcode queries stay at 0.001-0.039, image-only leaves rise to 1010/1024 -- and buys zero accuracy.
- **The endpoints were never trained.** t=0 and t=1 were run at `epochs: 0` as sanity checks, so they are initialisations; the interiors are 30-epoch runs that collapsed. Comparing them directly overstates the step.
- **Training overrides the initialisation.** t=0.8 *initialises* with more genetic nodes than t=0.2 yet *ends* with fewer (8.7% vs 20.0%).
- **`tau=10` saturates the modality weights.** `dσ/dm` is 4.5e-5 at m=10 against 4.5e-2 at m=3 -- a thousandfold -- so the weights barely move off whatever the threshold assigned, and `routing`/`modality_depth` gradients are scaled by the same factor. Initialise nearer the decision boundary (τ 2-3) if the weights are meant to be learned rather than assigned.

Two causes, one of which is fixable:

**The modality weight is per node, so one choice serves every sample.** With the top levels image (emergent from the threshold init -- a node is image if it lies on *any* high-accuracy path, and the root lies on all of them), every sample is image-routed through the consequential splits and no mixture helps.

**The modality weights drift off the threshold's assignment, and the assignment is where the accuracy lives.** ALP does not make either modality better; it *selects* which samples image can handle. The all-image paths are exactly the leaves whose val accuracy already cleared `t`, so routing those samples on image and everything else on genetic lifts accuracy without image improving at all. Anything that moves `m_n` away from the initial assignment destroys that selection. Ours moved for a reason that turned out to be a bug, found later and recorded under **The paper's loss** below: the polarization term had the wrong sign and ran at 0.1-1.0 with a modality lr of 1e-2, so it was actively pulling every weight to σ = 0.5 rather than holding it at the poles. The reference leaves polarization at 0.0 (click default) and trains only 50 epochs, so at σ(±10) -- gradient 4.5e-5 -- its weights are nominally trainable but practically frozen. Freezing them outright reproduces that regime. **The step-function numbers above were all measured with the broken term and are due a re-run.**

An earlier version of this note blamed "the frozen branch wins by default". That is wrong: groups A-C and D both collapse toward *image*, which is frozen in A-C and trainable in D, so frozenness is not the discriminator.

**Do not explain this by topology.** An earlier version of this note claimed the genetic prototypes could not reproduce "the image tree's splits" because the structure encoded image-derived decisions. That is false and was checked: two ProtoTrees of the same depth have *identical* structure -- same leaf set, same root-to-leaf paths, same `_out_map` -- because `_init_tree` is deterministic given depth. There is only one topology. The asymmetry is entirely about which branch is frozen and what the threshold measures.

**`base_modality: genetic` is NOT the method -- do not use it.** It exists, and it posts high accuracy (0.8993 val hard at t=0.9), but the headline number is meaningless: its **success rate is 0%**. Measured on all of t in {0, 0.5, 0.9, 0.95, 0.98, 0.99}, *not one test sample* is classified without genetic data. With genetic as the base the threshold keeps genetic where genetic is good, and since the root lies on all 1024 paths the root is always genetic, so every sample queries the barcode at depth 0. t=0.5 scoring exactly 0.9029 is the giveaway -- it *is* the genetic tree. Counting image-only *leaves* (552/1024 there) hides this; always report the fraction of **samples** whose hard path contains no genetic node.

The real method is image-base: σ(m) weights image, and the threshold measures the **image** tree's per-leaf val accuracy.

`base_modality` is a real flag, not just a config swap: `MultiModalProtoTree. forward` routes its first argument through `img_tree`, so exchanging the trees alone feeds a 3-channel image into the 4-channel DNA trunk. The flag swaps the batch tensors with them, and `leaf_accuracy` takes a matching `key`.

Endpoints still behave: because the topology is shared, `t=0` reproduces the base tree exactly and `t=1` the substituting tree exactly, in either direction.

### The reference ALP recipe (audited against protopnext-image-genetic)

`protopnet/train_multi_prototree.py`. Verified against the code, not the paper:

- **Only three things train**: the genetic add-on layers, the genetic prototype tensors, and the 1023 modality weights. **No backbone trains at all** -- `backbone_layers_override_lr=([], ...)` leaves the backbone param group empty (`models/prototree.py:646`), so even the genetic trunk is never updated. This is a bug in their code, not a choice, but it is what produced the results.
- **50 epochs total** (15 warm + 35 joint, `phase_multiplier` 1). No last-only, prune or project phase -- they are constructed and commented out of the list. LR milestones are disabled, so `lr_step_gamma` does nothing.
- `k_for_topk: 1`, batch size hard-coded 128 (`--batch-size` is ignored).
- Per-branch architecture is hard-coded and ignores the CLI: image `latent_dim_multiplier_exp 0` + **0** add-on layers; genetic `exp 2` (256 ch)
  + **3** add-on layers. Backbones `resnet50[pretraining=inaturalist]` and `genconv`.
- Coefficients, **click defaults** (these win for CLI runs and differ from the python signature): cluster -0.8, variability **-0.1**, orthogonality **1.0**, modality_polarization **0.0**. The sweep driver calls `run(**params)` directly and so gets the python defaults instead (0.0 / 0.0 / 0.01) -- check which path a number came from before trusting it.
- **Success rate** is computed post hoc, not during training: the fraction of test samples whose hard-routed path has **all 10** nodes with σ(m) > 0.5 (`analysis/leaf_accuracies.py:270-273`). The in-training `all_image_path_ratio` is dead code -- its guard tests a dict key that `ProtoPNet.forward` has already flattened away.
- `analysis/filter.py` reports a variable named `balanced_accuracy` that is **plain** accuracy (`total_correct / total_samples`), while `analysis/leaf_accuracies.py` uses sklearn's balanced accuracy. Numbers from the two are not comparable.

Two paper claims the code does not support: the split file `full_species_6_2_2_516_42` encodes *minimum per-species counts* 6/2/2 and reuses BIOSCAN-1M's own `split` column, so it is not a 60/20/20 re-split; and `analysis/leaf_accuracies.py:272` comments that the test set is 4478 samples, against the paper's 8,200.

### The paper's loss, where the code diverged from it (`Multimodal_ProtoTree.pdf`)

`ℓ_total = ℓ_CE + k₁ℓ_cluster + k₂ℓ_ortho + k₃ℓ_var + k₄ℓ_wd + k₅ℓ_routing`. `σ(m_n)` weights **genetic** in ALP (the paper's `s^(I+G)_n` equation), which is this repo's convention; the paper's *CAL* section uses the opposite (`σ(m_j)` weights image), which is where the reference code's `img_weights = sigmoid(m)` comes from. The `m_n = τ … m_n = τ` typo in the threshold rule is in the published paper. There is **no depth-dependent regulariser** in the paper -- `DepthWeightedModalityCost` was an idea of ours, it works exactly as designed, it buys zero accuracy, coefficient now 0.

**The loss functions compute the paper's equations verbatim. Their coefficient signs therefore do NOT match Table 10, and must not be copied from it.** The paper is internally inconsistent on exactly two terms: its equations for `ℓ_var` and `ℓ_routing` each carry a leading minus that the reference implementation does not have, while Table 10's ranges are written for the reference. Equation and table together point both terms the wrong way. We keep the equations and take the *intent* from the prose, which is unambiguous ("encourage diversity", "polarize towards ±∞"). Table 10's magnitudes still carry over; only the signs do not.

- **`ℓ_routing` was backwards, and this one was live.** `ℓ_routing = (1/P) Σ_n [σ log σ + (1 − σ) log(1 − σ)]` is *negative* entropy: -log 2 at σ = 0.5, rising to 0 at the poles. It is minimised at an even mixture, so **k₅ must be negative** to polarize. Table 10 fixes k₅ = +0.01, which anti-polarizes; the reference computes the same expression and its own comment ("lower, more negative entropy = more polarized") has the direction backwards. It never bit them -- their CLI default is 0. **Ours ran at +1.0**: a hundred times the magnitude, pointing the wrong way, pulling every modality weight toward σ = 0.5 and erasing the threshold assignment that is where ALP's accuracy comes from. Now -0.01. Verified by gradient: descent grows `|m|` at every m.
- **`ℓ_var` was the wrong quantity, and its sign is a trap.** The paper's variance is over the **P prototypes at one spatial location**, averaged over locations; this repo's trainer and the reference's `VariabilityLoss` both take variance across the **batch** per prototype. We now compute the paper's. Its equation is already negated, so **k₃ must be positive** (+0.414) to encourage diversity; Table 10's `[-1.5, 0]` would double-negate and suppress it. On the trained bioscan trees the un-negated variance is 2.9e-2 (image) and 8.9e-3 (genetic); a near-zero reading on an *untrained* tree is dead relu, not a bug.
- **Success rate was never computed during training.** It is the paper's headline number and the thing the method exists for. What was logged instead was a count of image-only *leaves*, which flatters the result -- a leaf can be image-only while sitting behind a genetic ancestor, so nothing reaches it without a barcode query. It now rides on `evaluate`'s existing forward pass and prints every epoch. Cross-check: init reports "all-image paths cover 75.54% of samples" and the measured val success rate comes out 74.7%, by different code paths.
- **Prototype projection was missing.** The paper projects at the end of training. `project_prototypes` pins the trained branch's prototypes to their strongest real patch; the run reports val/test before and after and writes `model_projected.pt` beside `model.pt`.

Table 10's other values, whose signs are not in dispute: cluster `[-1.5, 0]` (ours -0.8, and our `+max sim` convention matches), orthogonality `1e-5 .. 0.1`, weight decay `1e-5 .. 1.0` (searched, not off), backbone lr `1e-5 .. 1e-2`, prototype lr `1e-3 .. 0.1`, add-on lr `1e-4 .. 0.1`. No modality-weight lr is listed. Our orthogonality 0.16 sits just above their range and our weight decay is 0; both are our own trees' swept values, kept deliberately.

Also: `tau` defaults to 3, not 10, for the saturation reason in the step-function note above; and `k_for_topk` must stay at whatever the two trees were trained with (3 here) -- it is not an ALP-time knob.

### t=0.9 cannot reach 85%, and why (measured, not argued)

Target was ≥0.85 val hard balanced at t=0.9. Best achieved is **0.7951 val / 0.7946 test** hard balanced at 56.1% test success rate (`alpK_t0.9_reg`; 0.7987 at its best epoch, and projection costs nothing: 0.7949 / 0.7945). The limit is structural and the bound is tight enough to stop tuning against:

| | balanced |
|---|---|
| ALP as trained (fresh genetic, ortho 300, modality frozen) | 0.7919 |
| + optimal leaf relabelling, actual routing | 0.7988 |
| + perfect genetic routing, image frozen | **0.8371** ← ceiling |
| target | 0.8500 |

**The bottleneck is routing, not the leaves.** Relabelling every leaf optimally against the trained model's own routing buys 0.7 points. 536 leaves are reached covering 499 of 506 classes, so leaf capacity is not being wasted either.

**Why the ceiling exists.** Success rate counts samples whose whole path is image, so a nonzero success rate forces the root to be image -- the root lies on all 1024 paths. Image nodes therefore confine every sample to a subtree before any genetic node is consulted, and a subtree with L leaves can emit at most L classes. Walking each sample with image routing to its first genetic node, granting perfect genetic routing below and an optimal leaf assignment, caps t=0.9 at 0.8371. The confinement nodes form an antichain, so the subtrees are disjoint and that accounting is sound. By the same computation the ceiling is 0.8190 at t=0.8, 0.8439 at t=0.95, and only reaches 0.8500 at t=0.99, where success has fallen to 22.8%.

**A bound that looks much better is wrong.** Giving every genetic-touching sample its true label yields 0.9452, but that implicitly lets one leaf emit many classes. A leaf emits exactly one. Do not use it.

What was tried, all at t=0.9:

- **Fresh genetic branch** (random prototypes + add-on over the pretrained GeneticCNN trunk): 0.7928, against 0.7865 for the pretrained branch under the old config. Helps slightly. Flat from epoch 13 to 119 -- the full 120-epoch run moved 0.7928 → 0.7902 -- while train NLL kept falling 0.247 → 0.165. That is overfitting, not slow convergence: more epochs do not help, despite the standalone genetic tree having needed 480. Do not spend another long run on epochs here.
- **Pretrained genetic branch**, same everything else: 0.7875. Slightly worse.
- **Trainable image branch** (the only thing that can exceed 0.8371): 0.7800. Worse. Note the first attempt at this was invalid -- it applied the genetic tree's orthogonality coefficient of 300 to the image prototypes, which were trained at 0.163, roughly 1800× too strong. The 0.7800 is from the rerun with per-branch coefficients.
- **Freezing the modality weights** is worth ~1.4 points and should be the default when the threshold assignment is what you want to keep: released at epoch 20, genetic nodes drained 57.3% → 43.8%, success rose 55.3% → 71.3% and accuracy fell 0.7927 → 0.7789.
- **Weight decay + barcode augmentation**: 0.7951, the best of the lot. Both were simply absent -- `weight_decay` was 0 against the paper's 1e-5..1.0 search, and **this repo had no genetic augmentation at all**, so barcodes reached the prototype layer through a deterministic `encode_dna` and were memorised. `augment_dna` (insertion/deletion/substitution, a no-op when unconfigured) plus `weight_decay: 1e-3` raised accuracy while *raising* train NLL, which is what a genuine regularisation fix looks like. Pass rates via `gen_augmentation` in the ALP config; it merges into the dataset's augmentation dict rather than replacing it.
- **The image ProtoTree cannot be improved locally, by any of three routes.** It is overfit, not undertrained (train 0.955 / val 0.719 on resume), despite having had only 15 + 60 epochs against the genetic tree's 480. (a) *Resuming at full lr* drops it to 0.719. (b) *Fine-tuning with the missing regularisation* -- weight decay 1e-4, crop 0.8→0.7, jitter 0.1→0.2, lrs at a tenth -- degrades it monotonically, 0.7759 → 0.7704 → 0.7669. It sits at a local optimum; gentle training only walks away from it. (c) *Retraining the prototype layer from scratch* over the trunk collapses: `cluster` reaches 0.9999 and NLL pins at 6.2266 = ln(506), exactly uniform. The cluster term (coefficient -0.8) maximises max-similarity, and over a trunk whose geometry was already adapted to the old prototype layer it drives every prototype to match every patch. The `log.abandon` gate firing at epoch 14 is a symptom; the run is dead at epoch 1. The two failure modes box each other in: fixing the overfitting needs regularisation present from the start of prototype training, and that is the configuration that collapses. Improving the image tree therefore means a proper sweep on the cluster, not local tinkering.

**The trunk is recoverable from the tree.** `saved/backbones/bioscan1m_resnet34` was missing on this machine, but the 432 resnet34 tensors are inside the staged ProtoTree under the `backbone.` prefix; strip it and they load as a `backbone_checkpoint`. Extracted and staged with provenance in `source.json`.

**How good does the base tree have to be, and does such a tree exist?** Substituting the genetic tree (0.8965) into the frozen base role gives a t=0.9 ceiling of 0.9035, against 0.8371 for the image tree at 0.7759. (That row is a scaling probe, not a usable config -- its "success" is base-only path coverage, which for a genetic base means 0% *image* success.) Interpolating, the base tree needs roughly **0.81**, about 3 points, for 0.85 to become reachable.

**No such image tree exists.** Scanning every `prototree_resnet*_bioscan1m` sweep on the cluster, the best hard balanced accuracy ever reached is **0.7769** (resnet34), then 0.7768 (r101), 0.7578 (r152), 0.7483 (r50), 0.7097 (r18). The staged tree at 0.7759 is already within 0.001 of the best the project has produced, across five backbones and a full sweep budget. So the gap to 0.81 is not a tuning gap that another sweep would close -- that experiment has been run. 0.85 at t=0.9 needs a better image ProtoTree *recipe*, not more search.

- **Trainable image branch, tested twice.** 0.7800 without weight decay or barcode augmentation, 0.7947 with them -- against 0.7951 for the same recipe with image frozen. It is the only configuration not bound by 0.8371, and it does not exceed it; with small lrs the branch barely moves and with larger ones it degrades.

**Orthogonality is per branch and must match the branch.** The genetic tree was trained at 300 (1023 prototypes in 1024 dims, which collapse without it) and the image tree at 0.163 (1023 in 512). The ALP configs had been running the genetic branch at 0.16. `loss.orthogonality` applies to genetic, `loss.orthogonality_image` to image.

To actually reach 0.85 the image tree has to route better -- its own balanced accuracy on the samples it keeps is 0.5841. That means a stronger image ProtoTree, not more ALP tuning. Only the resnet34 one (0.7777) is staged.

### The leaf-keep rule does not rescue t=0.9 either

The threshold compares *plain* per-leaf accuracy against t while we report *balanced* accuracy, which looked like a real mismatch worth exploiting. Measured, with the capacity-respecting bound, it is not:

| leaf-keep rule | success | ceiling |
|---|---|---|
| `acc_l > 0.9` (the method) | 55.2% | 0.8371 |
| `acc_l > 0.95` | 39.4% | 0.8439 |
| image ≥ genetic at same leaf | 58.2% | 0.8224 |
| **balanced `acc_l` > anything in 0.5..0.9** | 15.9% | **0.8515** |
| `acc_l == 1.0` | 15.9% | 0.8515 |

Balanced per-leaf accuracy is degenerate as a selector: a leaf emits one class, so it scores 1.0 on a pure leaf and under 0.5 on any mixed one, with nothing in between. Every threshold from 0.5 to 0.9 therefore picks exactly the pure leaves and collapses onto `acc_l == 1.0`. Its 0.8515 is the best ceiling any rule reaches, clears 0.85 by 0.0015, and costs almost all image-only classification. Runs land ~4 points under their ceiling, so it delivers ~0.81.

### Best t=0.9 results, and the ~4.4-point gap that bounds them

Two operating points, both at t=0.9, differing only in how `acc_l` is measured:

| config | acc_l | success | val hard | test hard | ceiling |
|---|---|---|---|---|---|
| `alpK_t0.9_reg` | plain | 55.2% | 0.7951 | 0.7946 | 0.8371 |
| **`alpN_t0.9_balleaf`** | **balanced** | **17.0%** | **0.8077** | **0.8053** | 0.8515 |

A **fresh** genetic branch wins at both operating points: pretrained scores 0.7875 at the plain selector and 0.7850 at the balanced one, against 0.7946 and 0.8053 fresh. The plausible-sounding argument that pretrained prototypes should transfer better once genetic owns 69% of the nodes was tested and is wrong -- they stay anchored to the splits they made in their own tree regardless of how much of the fused tree is genetic. Always `random_init: true`.

`leaf_accuracy_metric: balanced` measures acc_l as mean per-class recall at the leaf -- the metric we actually report -- instead of plain accuracy. It keeps only near-pure leaves (97 of 519 reached), which puts 69.3% of nodes on the genetic branch and lets the strong modality do most of the routing. Worth +1.3 points, bought by dropping success from 55% to 17%.

**The genetic branch is not capacity-limited either.** On N's recipe, widening it to `proto_channels: 2048` gives test 0.8049 and adding a third add-on layer gives 0.8005, against 0.8053 unchanged. Capacity was decisive for the standalone genetic tree (0.3151 → 0.90), so this is worth knowing: inside the ALP it buys nothing.

**The cluster term is not gradient-starved**, though it looks like it should be. It is computed on the *combined* similarity, and at an image node that entry is pure frozen image with no gradient, so with 314 of 1023 nodes frozen the per-sample argmax might often land somewhere that teaches the genetic prototypes nothing. Measured: it lands on a frozen node for **0.1%** of samples. Not a defect; do not "fix" it.

**Depth 11 does not shrink the gap either, measured end to end.** The one cell previously argued from a bound rather than run: depth-11 trees with the balanced selector (`alpR_t0.9_d11_balleaf`) gives 0.8068 val / **0.8047 test** at 14.5% success, against a 0.8513 ceiling -- a 4.2-point gap, indistinguishable from the 4.4 at depth 10. Doubling the leaves moved neither the ceiling (0.8515 → 0.8513) nor the gap, so the gap is not leaf-capacity-bound. It also costs success rate (17.0% → 14.5%) for no accuracy, so depth 10 is the better operating point.

**A warm phase for the genetic trunk does not help, and the trunk was never being damaged.** The standalone genetic tree trained 30 warm + 470 joint, while the ALP trains backbone, add-on and prototypes jointly from epoch 0 -- so with `random_init` a random prototype layer backpropagates into a pretrained trunk from the first step. Plausible, and wrong: `genetic_warm_epochs: 20` gives 0.8035 test against N's 0.8053, and releasing the trunk at epoch 20 produces no jump at all (0.8004 → 0.7985 → 0.7999 → 0.8012). If joint training had been damaging the trunk, unfreezing would have shown it. The flag exists if needed; leave it at 0.

**Thirteen configurations converge to 0.800-0.809 test.** Across k_for_topk {1,3,5}, fresh and pretrained genetic init, frozen and trainable image branch, plain and balanced leaf selectors, two genetic widths, two add-on depths, both tree depths, with and without a genetic warm phase, and with and without weight decay and barcode augmentation. That is a plateau, not an unlucky search. The ~4.4-point gap to the ceiling is a property of fusing a 0.78 image tree with a 0.90 genetic tree under a per-node modality weight, not of any hyperparameter.

**`k_for_topk` does not matter for the ALP's genetic branch**, which is worth knowing because it is the decisive knob when training a ProtoTree standalone. On N's recipe with the branch freshly initialised, k = 1 / 3 / 5 give test 0.8035 / 0.8053 / 0.8039. The epoch-0 spread is enormous -- 0.7138 / 0.6122 / 0.5751 -- and converges away entirely by epoch 70. Use `model_override` on a `random_init` branch if you want to try architecture changes there; it refuses to apply to a loaded checkpoint, whose prototypes were trained under the original shape.

**Trained ALPs land ~4.4 points under their ceiling, at both operating points** (0.7951 vs 0.8371; 0.8077 vs 0.8515). That gap is stable across configurations that differ wildly in success rate and genetic-node fraction, so treat it as the planning constant: a configuration needs a ceiling near **0.89** to deliver 0.85, and the highest ceiling that exists anywhere in this design is 0.8515.

### In flight: does the image ProtoTree have the genetic tree's capacity bottleneck?

Launched 2026-12-28, three sweeps, 72 h allocations: `prototree_{resnet34,resnet50,densenet161}_bioscan1m_wide`, sweep ids `2ng2ejoi` / `mm6gxsfa` / `89nbgmpw`, manifest `setup/batch/wide_prototree.tsv`.

**The hypothesis.** Every attempt to improve the image ProtoTree so far re-tuned one architecture. That architecture has `proto_channels: 0` -- 1023 prototypes living in the trunk's own width, 512 for resnet34 -- pinned in the base config *and* in the sweep spec, so the search could never leave it. On the genetic side that exact knob was the whole story: `proto_channels` at the trunk width scored **0.3151**, and at 1024 it scored **0.8958**. Its orthogonality had to rise to 300 to match, because 1023 prototypes in 1024 dims collapse without it, while the image spec searches 0.05-1.5. So the configuration that fixed the genetic tree has never been reachable from the image spec at all, which is consistent with eight backbones agreeing at ~0.77: the trunk is not the lever and neither is the learning rate.

Searching `proto_channels {512, 1024, 2048}`, `orthogonality` log-uniform `0.05 .. 1000` (spanning both trees' values) and `num_addon_layers {1, 2}`, everything else as the narrow sweeps.

**Controls, from the narrow sweeps** (peak val hard): resnet34 0.7709, densenet161 0.7677, resnet50 0.7505.

**What would falsify it:** the wide trials landing at or below those, with the best orthogonality not clustering high. Widening is nearly free in memory -- dry-run peaks of 6.8 GB (r34 @128), 13.7 GB (r50 @128) and 8.8 GB (d161 @32) -- so a null result here costs only the allocation, and would say the 1023-prototype routing layer is not capacity-bound on image features the way it is on barcodes.

#### Correction, 2026-12-29: only the resnet34 arm tests the hypothesis

`proto_channels: 0` means D = the trunk's `backbone.out_channels`, and that number is **not the same across the three trunks**: resnet34 emits 512, resnet50 **2048**, densenet161 **2208**. One grid of `{512, 1024, 2048}` therefore means three different experiments:

| trunk | narrow D | wide searches | what it actually tests |
|---|---|---|---|
| resnet34 | **512** | 512, 1024, 2048 | genuinely widens (2x, 4x) -- **the only real test** |
| resnet50 | **2048** | 512, 1024, 2048 | max *equals* the control; the rest narrow it 2-4x |
| densenet161 | **2208** | 512, 1024, 2048 | every option is **below** the control |

Worse, the analogy does not even apply to the latter two. The genetic fix was 1023 prototypes in a **64**-dim trunk -- 16x over-complete, where near-orthogonality is geometrically impossible, which is why it needed `orthogonality: 300`. At 1023 prototypes in 2048 or 2208 dims those trunks are **under-complete**, so the bottleneck cannot exist there by construction. The resnet50 and densenet161 allocations were uninformative before they started, and their deficits below are the expected consequence of narrowing, not evidence about capacity. The spec was written by copying one grid across three trunks without resolving what the sentinel `0` meant for each -- see `check-sweep-spec`.

#### Results so far (2026-12-29, ~18 h in, sweeps still running)

Peak `val.hard_balanced_accuracy`, every trial, read off the epoch metrics:

| sweep | trunk | best | proto_channels | addon | k | orthogonality |
|---|---|---|---|---|---|---|
| `2ng2ejoi` | r34 | **0.7253** | 1024 | 1 | 3 | 46.0 |
| | | 0.7238 | 2048 | 1 | 3 | 31.0 |
| | | 0.6985 | 2048 | 2 | 1 | 5.1 |
| | | 0.6912 | 2048 | 2 | 3 | 38.9 |
| | | abandoned ep 4 | 2048 | 1 | 3 | 0.066 |
| `mm6gxsfa` | r50 | **0.6945** | 1024 | 2 | 5 | 839 |
| `89nbgmpw` | d161 | **0.7154** | 1024 | 2 | 3 | 0.20 |

**Compare best-of-first-5 against best-of-first-5, not against a finished sweep.** The controls ran 13-16 trials each, so quoting their final best against a 5-trial search measures budget, not architecture. Matched:

| trunk | narrow best-of-5 | wide best-of-5 | gap |
|---|---|---|---|
| r34 `sqhsmpo5` | 0.7693 | **0.7253** (5 trials) | -4.4 |
| r34 `lncyvzgf` | 0.7496 | | -2.4 |
| r50 `7zg2m7o5` | 0.7570 | **0.6945** (4) | -6.3 |
| r50 `i7h4i6n1` | 0.7243 | | -3.0 |
| d161 `7qearxdp` | 0.7528 | **0.7154** (2) | -3.7 |

The wide arm is below in all five pairings, so the budget objection shrinks the gap but does not remove it. **It does remove the claim that the gap is many times the noise floor.** The ~1-point figure under **What a difference has to be to be real** is the spread between two *finished* sweeps' best trials -- the variance of best-of-many -- and it does not bound best-of-5. The right yardstick is the two narrow r34 replicates at five trials: 0.7693 against 0.7496, a **2.0-point** spread. Against that, r34's 2.4-4.4 is 1.2-2.2x noise. Suggestive; not a result.

**The orthogonality half of the falsification criterion came out the other way.** The best trials chose 46 and 839 against a narrow ceiling of 1.5 -- **31x and 559x** above anything the narrow sweeps could reach, with 839 near the 1000 bound. By the ConvNeXt lesson under **VGG / DenseNet / ConvNeXt** (best trials clustering at an edge means widen the range), that argues the range is still too narrow, not that the knob is inert. The one low value, 0.20, is from the densenet161 sweep, which never widened anything.

**Status: do not conclude yet.** resnet34 needs ~10 more trials to match its control's budget and has time for roughly that. Nothing here should be written up as a null until it gets there.

**Why it matters:** the image tree needs ~0.81 for 0.85 at t=0.9 to be reachable, against a best-ever 0.7808. Nothing else in **Every way of improving the image ProtoTree** moved it more than 0.5 points.

### Every way of improving the image ProtoTree, measured

The image tree's routing quality is the binding constraint on t=0.9, and it needs ~0.81. Six attempts, including from the genuine cluster classifier backbone:

**The two headline numbers in this section are not the same quantity**, which is worth stating once because they get quoted side by side everywhere below. 0.7759 is the staged depth-10 tree's **test** hard balanced accuracy at its final epoch (its val there is 0.7694, its peak val 0.7766); 0.7808 is the depth-11 tree's **peak val** (its final epoch is 0.7733 val / 0.7744 test). The gap between them is inside run-to-run spread either way, and the ceilings below were computed from each tree's actual routing rather than from these labels, so nothing downstream changes -- but do not read the column as one metric. **The model registry** has the paired numbers.

| attempt | best reported |
|---|---|
| depth 11, genuine backbone, original recipe | **0.7808** (peak val) |
| staged tree (original recipe, depth 10) | 0.7759 (test) |
| fine-tune staged + weight decay & stronger aug | 0.7669 |
| depth 10, genuine backbone + weight decay & stronger aug | 0.7503 |
| resume staged at full lr | 0.7190 |
| fresh prototypes over a trunk extracted from a ProtoTree | never learned |

**Regularisation does not fix this tree.** Weight decay 1e-4 with crop 0.6 / jitter 0.3 left train at 0.9934 and took val *down* to 0.7503. It is overfit, but not in a way more decay or augmentation reaches -- the capacity is in the 1023-prototype routing layer, not the trunk. The one thing that did help was depth 11, worth +0.5 points.

Best image tree obtainable is 0.7808 against the ~0.81 needed, and that tree's own t=0.9 ceiling is 0.8481. Combined with the cluster sweeps topping out at 0.7769 across five backbones, the conclusion is that **0.85 at t=0.9 needs a different ProtoTree recipe, not a better-tuned one.**

### The complete t=0.9 grid: every ceiling converges on ~0.85

Both levers that raise the ceiling -- tree depth and the leaf-keep rule -- were measured against each other. They do not compose; the bound is an asymptote.

| leaf-keep rule | depth 10 | depth 11 |
|---|---|---|
| `acc_l > 0.9` (the method) | 0.8371 | 0.8481 |
| `acc_l > 0.95` | 0.8439 | 0.8508 |
| image ≥ genetic at same leaf | 0.8224 | 0.8295 |
| `acc_l == 1.0`, and balanced `acc_l` at any t | **0.8515** | 0.8513 |

The best ceiling anywhere is 0.8515, which beats the 0.85 target by 0.0015 and costs almost all image-only classification (13.8-15.9% success). Trained ALPs land about 4 points under their ceiling -- 0.7951 against 0.8371 -- so no cell in this grid delivers 0.85 in practice. Stop looking for a configuration; the limit is the image tree's routing quality, and that needs a better ProtoTree recipe, not a better ALP setting.

### Depth does not rescue t=0.9 either (depth 11 measured)

Depth is the one ProtoTree knob this file records as pinned (10) and never swept, and leaf capacity is genuinely part of the t=0.9 ceiling -- a sample confined to a subtree with L leaves can be given at most L classes. Holding the depth-10 confinement fixed and doubling L predicts a ceiling of 0.9367. **That prediction is wrong and the error is instructive.**

Trained both trees at depth 11 (they must share depth) and measured:

| | depth 10 | depth 11 |
|---|---|---|
| image tree, best reported | 0.7759 (test) | 0.7808 (peak val) |
| genetic tree val hard | 0.8958 (staged ep 480) | **0.8246** (peak val) |
| t=0.9 ceiling | 0.8371 | **0.8481** |

The ceiling rises only 1.1 points, not 10, because a deeper tree also puts *more image nodes on every path* before the first genetic one. Tighter confinement cancels most of the extra leaf capacity. The real trend is about +0.011 per level, so even depth 13 would only reach ~0.87 as a *bound*, while achieved accuracy runs ~4 points under the bound.

Worse, **the genetic tree degrades badly with depth**: 0.8958 → 0.8246. At 2047 prototypes in a 1024-dim latent it is over-complete, which is the same collapse pressure `orthogonality: 300` was tuned against at 1023.

Since 0.8481 is an *upper* bound granting perfect genetic routing and optimal leaf assignment, a depth-11 ALP cannot reach 0.85 at t=0.9. No run required.

Two diagnostic corrections worth keeping:

- **`cluster` → 1.0 within a few epochs is normal, not prototype collapse.** The genetic tree that reached 0.8916 hits 0.9989 by epoch 3; the image tree that reached 0.7072 hits 0.998 by epoch 1. The real "not learning" signature is `nll` pinned at **ln(506) = 6.2266**, i.e. still uniform. A healthy image tree is under 6 by epoch 1 and ~4.5 by epoch 3; the genetic tree legitimately sits at 6.22 for 10+ epochs, so do not apply the test to it.
- **A trunk extracted from a trained ProtoTree is not a usable backbone.** Prototypes trained fresh over it never learn (nll flat at ln(506) for 14 epochs). The genuine classifier checkpoints live on the cluster under `~/xt/ripe/saved/backbones/bioscan1m_resnet*`; fetch those instead.

### Training the ALP from scratch does not help (`train_alp_scratch.py`)

The thirteen plateaued runs all *inherit* a trained image ProtoTree and freeze it, which is what caps t=0.9 at 0.8515. Training both prototype layers inside the ALP removes that bound in principle, so it was worth one end-to-end run: both add-on stacks, both prototype layers, the leaves and the modality weights fresh, trunks loaded from the classifier checkpoints.

Result, three ways:

| from-scratch variant | test | success |
|---|---|---|
| genetic loss coefficients | 0.7771 | 14.4% |
| image-tree loss coefficients in phase A | 0.7679 | 13.7% |
| trunks frozen throughout (the literal "load and freeze") | 0.3626 | 2.5% |

against 0.8053 test for the inherited-and-frozen `alpN_t0.9_balleaf`. Removing the ceiling did not help, because what replaces the frozen branch is a *worse* image branch -- phase A caps at 0.750-0.755 against the reference tree's 0.7759. This is the third, fourth and fifth independent test of a trainable image side (0.7800 G, 0.7947 L), all below the frozen result.

**Phase A's loss coefficients do not matter**, which is worth recording because the mismatch looked exactly like the learning-rate one that did. Phase A is an image ProtoTree but was running the genetic tree's coefficients (variability 0.1 against 0.414) and weight decay 1e-3 against the image tree's 0. Giving it the image tree's own recipe moved phase A 0.7550 → 0.7504 and the final result 0.7771 → 0.7679. The learning rates mattered enormously (0.186 → 0.75); the loss coefficients do not.

**The trunks cannot be frozen, run end to end both ways.**

| from-scratch variant | test hard | success |
|---|---|---|
| trunks trained after a 15-epoch warm phase | 0.7771 | 14.4% |
| **trunks frozen throughout** | **0.3626** | **2.5%** |

Frozen throughout (`freeze_backbones: true`), phase A caps at 0.2086, only 2.06% of samples keep an all-image path, and the tree ends 85% genetic. Note `val_soft` reaches 0.70 while `val_hard` is 0.36 -- the soft mixture still classifies but hard routing collapses, because frozen-trunk image nodes make bad splits. Projection makes it worse again (0.3236), as prototypes not anchored in adapted features have nothing real to project onto.

A prototype layer over a frozen resnet34 caps at val_hard **0.195** and plateaus by epoch 6 (0.1816 → 0.1953 across epochs 6-24, NLL stuck at 3.48). Releasing the trunk takes the same run to 0.7491 within thirty epochs. The classifier trunk was trained for linear separability through `fc`, not for cosine- prototype routing, so ProtoTree's fine-tuning of it is most of where the accuracy comes from -- it is not a refinement. Any "freeze the backbone" plan for a ProtoTree should be costed against this.

Two things the driver needs that `train_alp.py` does not. The threshold has no trained image tree to read `acc_l` from, so training is two-phase: pin the modality weights to image (σ(-20) ~ 0 makes the model exactly an image-only ProtoTree), train, measure `acc_l`, apply the threshold, then train both branches. And each branch needs its own learning rates -- using the genetic tree's rates for the image warm phase left it at 0.186 by epoch 14, where the image tree's own warm rates (prototype 0.0101, 3× higher) reach 0.0387 by epoch 1 against 0.0083.

### The accuracy / success-rate frontier (`keep_top_leaves`)

Pinning t=0.9 pins the success rate near 17%, and *that* is what produced the 0.800-0.809 plateau across thirteen configurations -- not a limit of the method. Releasing it moves the result immediately. `keep_top_leaves: K` hands image only the K best leaves by `acc_l` instead of every leaf clearing a threshold, which is necessary because balanced `acc_l` is degenerate (1.0 on a pure leaf, under 0.5 on any mixed one) so no threshold selects a subset of the pure ones.

| configuration | test hard | success | test soft |
|---|---|---|---|
| K=97 (the t=0.9 balanced selector) | 0.8053 | 17.0% | 0.8262 |
| K=50 | 0.8180 | 8.7% | 0.8398 |
| **K=35** | **0.8400** | **5.5%** | 0.8622 |
| K=25 | 0.8241 | 5.4% | 0.8513 |
| K=15 | 0.8325 | 4.3% | 0.8527 |
| K=35, 260 epochs | 0.8256 | 7.1% | 0.8508 |
| K=35, pretrained genetic | 0.7939 | 6.6% | 0.8112 |

for reference: genetic tree alone 0.9029 at 0% success, image tree 0.7777 at 100%.

**The frontier peaks at K=35 and the lever is exhausted there.** Below 35 you give up almost no further success rate (5.5% → 4.3%) and gain no accuracy; K=25 and K=15 both land *under* K=35.

**More epochs do not help, and 0.8437 was partly luck.** K=35 at 260 epochs reaches 0.8256 test against 0.8400 for the same configuration at 80, while train NLL keeps falling 0.480 → 0.367. Overfitting, not undertraining, even with the genetic branch owning 85-87% of the nodes. Note also that the 260-epoch run peaked at 0.8332 val against its 80-epoch predecessor's 0.8437 on identical settings -- run-to-run spread at this operating point is worth about a point, so treat 0.84 as the value, not 0.8437.

**Pretrained genetic loses a third time** (0.7939). It has now been tested at 17%, 5.5% and the balanced-selector operating points; the prototypes stay anchored to the splits they made in their own tree no matter how much of the fused tree is genetic. Always `random_init: true`.

What still bounds this: the fused genetic branch reaches ~0.83 even owning 87% of the nodes, against 0.9029 for the same tree standing alone. Closing *that* gap is what another point of accuracy would require.

### Per-sample deferral: a frontier, but not ALP

Deferring *per sample* -- run the image tree, send the least-confident fraction to the genetic tree -- gives the smooth frontier the node-level sweep cannot: 0.7775 / 0.8498 / 0.8895 / 0.9256 / 0.9029 at query rates 0 / 10 / 20 / 50 / 100%. The peak **exceeds both unimodal models**, because the image tree beats genetic on specimens it is confident about.

Recorded as a negative result for ALP, not a solution: it is a two-model cascade, not a multimodal tree, and it abandons the property ALP exists for -- one tree whose per-node modality you can read off -- since a deferred specimen is explained by the genetic tree alone and a kept one by the image tree alone. (An earlier version of this note said `base_modality: genetic` superseded it. It does not -- that configuration has a 0% success rate, as the section above records. Nothing supersedes this; it remains the frontier we have not matched inside a single ALP tree.)

A learned gate does **not** beat plain `maxprob` here: logistic regression and gradient boosting over routing margins, per-leaf historical accuracy, entropy and margin all matched it and were worse at 50%. The oracle reaches 0.9687 at a 20% query rate, so ~7.8 points sit in the deferral decision, but the image tree's errors are confidently wrong and nothing in its internal state separates them.

## CAL (Conformal Abstention Learning)

`train_cal.py` + `src/model/cal.py`. Ensembles an image and a genetic *ProtoPNet* by a class-wise weighted average of logits, and uses split conformal prediction on a learned genetic-logit predictor to decide per sample whether genetics could change the image model's answer. If it could not, the model abstains and the sample counts as a success.

**`σ(m)` weights IMAGE here**, the opposite of ALP, and `m` is per *class* rather than per tree node. The paper uses both conventions in its two sections; flipping signs between them is required, not optional.

### Results on bioscan1m (test balanced accuracy)

| margin coeff | deployed | success | coverage @ a=0.05 |
|---|---|---|---|
| **0.01** | **0.8523** | **100.0%** | 0.9469 |
| 0.001 | 0.8497 | 99.8% | 0.9464 |
| 0 (modality 0 too) | 0.8501 | 99.8% | 0.9464 |
| CE only (margin 0, modality 0) | ~0.92 | 0.0% | - |

Inputs, both trained for this: image ProtoPNet resnet50 **0.8597** val, genetic ProtoPNet geneticcnn **0.9620** val. Both beat their ProtoTree counterparts (0.7777, 0.8958), so CAL starts from a stronger base than ALP -- and CAL at 0.8523/100% dominates ALP's best of 0.8442 at ~5% success.

**Conformal coverage is correct**: 0.9908 / 0.9469 / 0.8955 / 0.7948 against nominal 0.99 / 0.95 / 0.90 / 0.80, so the guarantee the abstention rests on holds even though the per-logit intervals are uncorrected for multiple testing, exactly as the paper predicts.

**CAL collapses to image-only, and `ℓ_margin` is why -- not `ℓ_modality`.** The obvious suspect is the modality term, which explicitly pushes σ(m) up. It is not: with λ₁ = 0, σ(m) still runs 0.51 → 0.97. Maximising the worst-case margin *is* achieved by sending σ(m) → 1, because that zeroes the genetic weight (1 - σ) and the perturbation with it. The margin loss and the abstention objective are the same quantity, so the method's own training signal drives it to the trivial solution where the fused model is the image model. Turning both off leaves CE, which prefers genetics (the stronger branch) and gives ~0.92 at 0% success. The frontier is traced by λ₂.

### The multimodal ProtoPNet frontier that actually works: confidence deferral

CAL asks whether the image model can *bound what the genetic model would say*. That is unanswerable here, so it has no dial. Asking instead whether the image model is confident *on this sample* is answerable from image features alone, and gives a smooth frontier that dominates CAL by ~8 points in the middle.

Success rate = fraction of specimens classified without querying the barcode. Deferred samples are answered by the **fused** ensemble at σ=0.35, which beats answering with the genetic model alone at every point.

| success | 100% | 95% | 90% | 85% | 80% | 70% | 50% | 0% |
|---|---|---|---|---|---|---|---|---|
| **deferral (maxprob → fused)** | 0.8513 | 0.8880 | 0.9132 | **0.9357** | 0.9506 | 0.9686 | 0.9765 | **0.9815** |
| CAL, best available | 0.8513 | - | - | 0.8588 | - | - | - | 0.9815 |
| oracle (defer exactly image's errors) | 0.8513 | 0.9060 | 0.9579 | 0.9862 | 0.9856 | 0.9854 | 0.9848 | 0.9815 |

Reference points (test): image ProtoPNet 0.8513, genetic ProtoPNet 0.9648, **fused σ=0.35 0.9815** -- the ensemble beats both unimodal models, and everything ALP produced (best 0.8442).

**Deferral rules, all measured at ~85% success:**

| rule | accuracy | note |
|---|---|---|
| maxprob | 0.9357 | |
| margin (top1-top2) | 0.9360 | |
| entropy | 0.9355 | |
| **conformal set size** | **0.9392** @ 84.1% | best, *and* carries a coverage guarantee |
| learned gate, 7 logit features | 0.9367 | no better than maxprob |
| MLP gate, 2530 prototype activations | 0.9207 | **worse** than maxprob |
| oracle | 0.9862 | |

**Conformal set-size deferral is the one to use.** Split-conformal on the image model alone (LAC score), defer when the prediction set at level α is not a singleton. α is the dial, coverage is nominal (0.9495 / 0.8991 / 0.7957 against 0.95 / 0.90 / 0.80), and it edges out maxprob. This is the question CAL should have asked.

**The oracle gap is irreducible from image features.** Seven hand-picked confidence statistics and a 64-unit MLP over the full 2530-dim prototype activation vector both fail to beat plain maxprob -- the MLP is 1.5 points worse. The image model's errors are confidently wrong and nothing in its internal state separates them, which reproduces the same finding from the ProtoTree deferral work.

Caveat, the same one that applies to per-sample deferral for ALP: this is a two-model cascade, not one multimodal model whose per-node modality you can read off. If interpretability of the modality choice is the point, CAL and ALP are the architectures; if the accuracy/cost frontier is the point, this dominates both by a wide margin.

### Which trunk to build the deferral frontier on (eight sweeps, 2026-12-21)

Both deferral frontiers sit on top of an *image* model, so its quality is the binding input. Eight 72 h sweeps -- ProtoPNet and ProtoTree over resnet34, resnet50, densenet161 and vgg16_bn on bioscan1m -- measured how much that input can be improved by changing the trunk. Best val, with trial counts:

| trunk | ProtoPNet | trials | ProtoTree | trials |
|---|---|---|---|---|
| **densenet161** | **0.8596** | 15 | 0.7659 | 6 |
| resnet50 | 0.8565 | 36 | 0.7567 | 13 |
| resnet34 | 0.8379 | 38 | **0.7689** | 16 |
| vgg16_bn | 0.7971 | 14 | 0.5081 | 7 |

**Changing the trunk buys nothing.** densenet161's 0.8596 ProtoPNet ties the 0.8597 resnet50 model the CAL and deferral work already used, so the best trunk of three families reproduces the number we had. The ProtoTrees top out at 0.7689, against the 0.7769 the resnet sweeps had already reached -- eight backbones now agree with the five in **Every way of improving the image ProtoTree**: the ProtoTree recipe, not the trunk, is the limit.

**vgg16_bn is genuinely the weak trunk, in both models.** 0.5081 looks like a guillotined sweep and is not: six of `pt_v16`'s seven trials completed all 76 epochs, and the 0.7971 in the ProtoPNet column is the worst of the four there as well. Two independent models agree, so this is the trunk, not the budget. (An earlier version of this note called the 0.5081 a budget artifact, on the strength of a `--trialtime` risk flagged at launch. Counting the epoch directories refuted it.)

One caveat does stand: trial counts differ by 2.5×, so densenet161's win over resnet50 in the ProtoPNet column is 15 trials against 36 and is not a meaningful gap.

### The same deferral frontier for ProtoTree -- and the signal it needs

Confidence deferral works for ProtoTrees too, but **only with a per-sample confidence signal**, and getting that right is the whole exercise.

| success | 100% | 95% | 90% | 85% | 80% | 70% | 50% | 0% |
|---|---|---|---|---|---|---|---|---|
| **soft maxprob → genetic** | 0.7777 | 0.8187 | 0.8494 | 0.8711 | 0.8894 | 0.9121 | **0.9256** | 0.9035 |
| leaf maxprob (hard-routed) | 0.7777 | 0.7843 | 0.7899 | 0.7985 | 0.8048 | 0.8142 | 0.8376 | 0.9035 |
| oracle | 0.7777 | 0.8284 | 0.8756 | 0.9221 | 0.9688 | 0.9620 | 0.9452 | 0.9035 |

The curve **peaks at 0.9256 at 50% success, above both unimodal models** (image 0.7777, genetic 0.9035) -- the image tree is better than genetic on the specimens it is confident about. This reproduces the earlier per-sample deferral numbers recorded further down.

**The confidence must come from soft routing, not the reached leaf.** A hard-routed ProtoTree answers from one leaf's distribution, and those distributions are nearly one-hot: across 11,651 test samples the leaf maxprob takes only **8 distinct values**. Every sample landing in a given leaf is therefore indistinguishable, maxprob and margin rank identically, and the frontier is almost flat (0.8376 at 50% success against 0.9256). The soft output -- the path-probability-weighted mixture the tree is *not* scored on -- takes 11,607 distinct values and is what makes deferral work. Use soft routing for the decision, hard routing for the prediction.

Path certainty (the product of the winning branch probability along the path) is a genuine per-sample signal but a much weaker one: 0.8698 at 50% success.

**Conformal set-size deferral does not transfer from ProtoPNet, and the reason is the soft output.** It was the best rule there -- 0.9392 at 84.1% success, with a coverage guarantee -- so it was worth testing here. Split-conformal LAC on the image tree's soft output, calibrated on val, deferring whenever the prediction set is not a singleton:

| α | 0.01 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| success | 0.0% | 0.3% | **46.2%** | 91.9% | 76.6% | 52.0% |
| accuracy | 0.9035 | 0.9049 | **0.9219** | 0.8362 | 0.8976 | 0.9250 |
| coverage | 0.9901 | 0.9494 | 0.9023 | 0.7971 | 0.7027 | 0.5018 |
| mean \|set\| | 335.1 | 28.1 | 3.1 | 1.0 | 0.8 | 0.5 |

**Coverage is nominal at every α**, so the conformal machinery is right; the rule is simply worse than soft maxprob, which gives 0.9256 at 50% success against 0.9219 at 46.2%. Two things make it unusable rather than merely worse. The mean set size collapses from 335 of 506 classes to 1.0 between α = 0.05 and 0.2, so there is no α with useful resolution -- the dial is not a dial. And past α = 0.2 the sets go **empty** (mean 0.8, then 0.5), which the rule counts as "not a singleton" and defers, so the apparently respectable 0.8976 at 76.6% is an artifact of empty sets rather than a confidence judgement.

The cause is that a ProtoTree's soft output is a path-probability-weighted mixture over 1024 leaves, not a calibrated posterior; ProtoPNet's logits go through a softmax and behave. **Use soft maxprob for ProtoTree deferral and conformal set size for ProtoPNet** -- the rules do not swap.

**No ensemble gain, unlike ProtoPNet.** Sweeping the leaf-distribution mixture on val picks σ = 0.0, i.e. pure genetic -- the image tree adds nothing to the genetic tree's answer, so "defer to fused" and "defer to genetic" are the same curve. For ProtoPNet the ensemble at σ=0.35 reached 0.9815, well above either branch. That difference, not the deferral rule, is why the ProtoPNet frontier is ~6 points higher everywhere.

### Why the CAL frontier is not smooth: δ, not the loss coefficients

A 49-trial Bayes sweep produced two clusters, not a curve -- 135 of 196 (trial, α) points at the extremes, 8 in the 5-40% success band. Three things were wrong, and the third is the real one.

**The sweep optimised the wrong knob.** `loss.margin` was swept as "the frontier knob". It is not: σ(m) does not determine the success rate (at σ 0.50-0.70, success ranges 0.0-94.9%), and α cannot trade accuracy for abstention either -- at σ 0.35, success is **0% at every α from 0.001 to 0.5**.

**Training destroys the ensemble.** The *untrained* fusion is far better than anything the sweep found:

| σ (weights image) | 0.20 | **0.35** | 0.50 | 0.70 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| fused accuracy | 0.9782 | **0.9815** | 0.9782 | 0.9260 | 0.8687 | 0.8513 |

σ=0 reproduces the genetic ProtoPNet exactly (0.9620) and σ=1 the image one (0.8597), so the fusion arithmetic is right -- and the midpoint beats both. The sweep's best was 0.8957, because training drives σ to 0.7-1.0 past the optimum. Note the logit scales differ sharply (image [-80, 79] std 4.3, genetic [-263, -130] std 15.4), so σ = 0.5 is already genetic-dominated.

**The real blocker is the conformal radius.** Abstention needs the fused top-2 margin to exceed the worst-case perturbation `(1 − σ)·δ`. Measured δ at α=0.05 is **49.8**, because h_hat plateaus at rmse ~19 against a genetic-logit std of 15.4 -- it barely beats predicting the mean. So nothing abstains until `(1 − σ) ≤ 0.05`, which is why all 44 grid points with any abstention sit in σ 0.95-1.00, and why the Pareto front jumps straight from 0.9815 at 0% success to 0.8588 at 85.7%.

Scaling δ down simulates a better h_hat and shows exactly what is needed:

| effective δ | σ=0.35 | σ=0.50 | σ=0.70 |
|---|---|---|---|
| 49.8 (measured) | 0% | 0% | 0% |
| 5.0 | 0% | 0% | **0.9242 @ 80.0%** |
| 1.5 | **0.9618 @ 41.5%** | **0.9242 @ 87.2%** | 0.8893 @ 93.6% |

**δ must fall ~10×, to about 5, before a useful frontier exists**, and ~33× for a smooth one. That means h_hat rmse ~2 against a logit std of 15.4, i.e. predicting the genetic model's output from image features with R^2 ~ 0.98 -- which is close to saying the genetic data is redundant. On this dataset it is not, so **CAL's abstention test is too conservative to trade off smoothly here**. The architecture is fine; the predictor is the bottleneck.

**The activation route does not rescue it either -- tested.** The reference's other mode predicts the genetic *prototype activations*, which are cosine similarities in [0, 1], so the interval can be clamped and the induced logit bound is tight by construction. Implemented (`ConformalAbstention.activation_bounds_to_logit_margins`, the reference's `v_star_all_with_logits` written out) and measured: activation h_hat reaches rmse 0.189, giving delta_act 0.24-0.56 on a target that lives in [0, 1]. The interval covers most of the range, so the clamp buys nothing, and the result is identical -- **0% success at every σ < 1.0 and every α in {0.01, 0.05, 0.1, 0.2}**.

So both parameterisations fail the same way, for the same reason: the genetic model's output is not predictable from image features (logits rmse 19 against std 15.4; activations rmse 0.19 on [0, 1]). The conformal bound is therefore vacuous and the only abstention available is the degenerate one, σ → 1, which discards genetics and returns the image model.

**Conclusion: CAL cannot produce a smooth accuracy/success frontier on this dataset.** Not a bug in the implementation -- the fusion is exact at both endpoints, coverage is nominal at every α, and the same result appears in two independent parameterisations. It is a property of the data: CAL's abstention test asks whether the image model can *bound what the genetic model would say*, and here it cannot. The useful operating points are the two endpoints -- 0.9815 fused at 0% success (σ 0.35), or 0.8513 at 100% (σ 1.0) -- with nothing in between.

### Two deviations from protopnext-image-genetic's `cal/`

- It copies `h^(I)`'s weights into the genetic-logit predictor as the paper specifies, then **immediately overwrites them with `kaiming_uniform_`** -- the copy is dead code and the init is random. We follow the paper.
- It calibrates once, but `h_hat` trains throughout, so the radius describes a predictor that no longer exists. We recalibrate every epoch, and calibrate on val while reporting coverage on test so the coverage check is honest rather than a restatement of the quantile.

### Harness gotchas found while setting this up

- **`Logger` reads top-level `cfg["log"]`, not `cfg["run"]["log"]`.** Anything set under `run.log` is silently ignored. This cost three retrains: `checkpoint.every` of 5 and then 1 both still wrote only epochs 0 and 50, because the top-level block said 50. `log.abandon` lives in the same place, so a config setting it under `run.log` has **no abandon gate at all**.
- **ProtoPNet needs `conv_info()`**, which `GeneticCNN2D` lacked (ProtoTree only needs `out_channels`). Added, along with `num_layers()`.
- **Prototype visualisation crashes on DNA**: `_displayable` denormalises with 3-channel ImageNet statistics against a (4, 1, L) tensor. Set `push_visualize_every: 0` -- a barcode prototype is a sequence motif, not a patch.
- **`cfg["augmentation"]` is required even in dna mode.** `_bioscan` builds the image transform pipeline unconditionally; removing the block raises KeyError.
- **ProtoPNet accuracy arrives in the last-only phase.** The genetic model went 0.4522 at epoch 50 to 0.9620 at 95, so a coarse checkpoint interval loses the model entirely.
- **The cluster's oh-my-zsh now prompts to update at login** and swallows the `srun` typed behind it. The allocation still succeeded, so the pane looked idle while actually sitting on the compute node -- `squeue -u mb625` is the check, not the pane.

## Resuming

`python main.py --cfg saved/<name>/cfg.yml --resume`. `Config._prepare_cfg_from_checkpoint` picks the newest epoch dir holding `model.pt` *and* every optimizer file the run's shape needs — one `optimizer.pt` for single-phase, three named files for ProtoPNet/ProtoTree — and raises if no epoch qualifies. It requires both `log.checkpoint.model` and `log.checkpoint.optimizer` to have been true.
