# The forward pass of each model

What ProtoPNet, ProtoTree, ALP and CAL compute, read off `src/model/`.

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
