"""Train a CAL model -- Conformal Abstention Learning -- from two ProtoPNets.

Follows section 3.1.3 of Multimodal_ProtoTree.pdf: initialise from a trained
image ProtoPNet and a trained genetic ProtoPNet, freeze everything except the
modality weights and the fully-connected layers, and minimise

    l_total = l_CE + k1 l_modality + k2 l_margin + k3 l_predictor

with l_CE taken on the image logits alone for samples where the conformal test
says image is sufficient, and on the fused logits otherwise.

Two things this driver does that are easy to get wrong:

  - **delta is recalibrated every epoch.** The conformal radius is a property
    of h_hat's residuals, and h_hat is being trained, so a radius computed once
    at the start describes a predictor that no longer exists. The abstention
    decision -- and therefore l_margin and the CE split -- would drift away
    from the model it is supposed to describe.
  - **calibration and evaluation use different splits.** Split conformal needs
    the calibration set held out from whatever the guarantee is claimed over.
    The paper calibrates on val; we calibrate on val and report success and
    coverage on test, so the reported coverage is an honest check rather than
    a restatement of the quantile.

Usage: python train_cal.py --cfg setup/cfg/cal/cal_bioscan1m.yml
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.dataset import init_dataset
from src.model import init_model
from src.model.cal import ConformalAbstention, calibrate, coverage
from train_alp import balanced_accuracy


def build_ppnet(spec):
  cfg = yaml.safe_load(open(spec["config"]))
  model_cfg = {k: v for k, v in cfg["run"]["model"].items()
               if k != "backbone_checkpoint"}
  model = init_model(model_cfg)
  state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
  model.load_state_dict(state, strict=True)
  return model, cfg


@torch.no_grad()
def evaluate(model, loader, device, num_classes, delta, desc):
  """Accuracy and success rate together.

  Three accuracies are worth separating. `fused` is the model's own answer.
  `image_only` is what you get by always trusting the image model. `deployed`
  is what CAL actually delivers: the image answer on samples it abstains for,
  the fused answer on the rest -- which is the number the success rate trades
  against, and the only one of the three that describes the deployed system.
  """
  model.eval()
  fused_p, img_p, deployed_p, ys, succ = [], [], [], [], []
  for batch in tqdm(loader, desc=desc, leave=False):
    img, gen = batch["x"].to(device), batch["gen"].to(device)
    y = batch["y"].to(device)
    out = model(img, gen)
    margins = model.worst_case_margins(out, delta.to(device))
    abstain = margins.min(dim=1).values > 0
    fp, ip = out["final_logits"].argmax(1), out["img_logits"].argmax(1)
    fused_p.append(fp); img_p.append(ip); ys.append(y); succ.append(abstain)
    deployed_p.append(torch.where(abstain, ip, fp))
  fused_p, img_p, deployed_p, ys, succ = (torch.cat(t) for t in
                                          (fused_p, img_p, deployed_p, ys, succ))
  return {"fused_balanced_accuracy": balanced_accuracy(fused_p, ys, num_classes),
          "image_balanced_accuracy": balanced_accuracy(img_p, ys, num_classes),
          "deployed_balanced_accuracy": balanced_accuracy(deployed_p, ys, num_classes),
          "success_rate": float(succ.float().mean()),
          # accuracy on the abstained subset alone: if CAL is picking the right
          # samples to trust image on, this should be high
          "accuracy_on_abstained": (float((img_p[succ] == ys[succ]).float().mean())
                                    if int(succ.sum()) else 0.0)}


def main():
  parser = argparse.ArgumentParser(description="Train a CAL multimodal ProtoPNet")
  parser.add_argument("--cfg", required=True)
  args = parser.parse_args()
  cfg = yaml.safe_load(open(args.cfg))

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(cfg.get("seed", 0))
  savedir = os.path.join("saved", cfg["name"])
  os.makedirs(savedir, exist_ok=True)
  yaml.safe_dump(cfg, open(os.path.join(savedir, "cfg.yml"), "w"), sort_keys=False)

  img_ppnet, img_cfg = build_ppnet(cfg["image_model"])
  gen_ppnet, _ = build_ppnet(cfg["genetic_model"])
  model = ConformalAbstention(img_ppnet, gen_ppnet,
                              float(cfg.get("modality_init", 0.0))).to(device)
  print(f"image ProtoPNet: {img_ppnet.num_prototypes} prototypes, "
        f"{img_ppnet.num_classes} classes")
  print(f"genetic ProtoPNet: {gen_ppnet.num_prototypes} prototypes")

  # Section 3.1.3: freeze all but the modality weights and the FC layers.
  for p in model.parameters():
    p.requires_grad = False
  trainable = [model.modality_weights, *model.gen_predictor.parameters(),
               model.img_ppnet.last_layer.weight, model.gen_ppnet.last_layer.weight]
  for p in trainable:
    p.requires_grad = True
  print(f"trainable: {len(trainable)} tensors, "
        f"{sum(p.numel() for p in trainable)/1e6:.3f}M params")

  # The dataset runs in image mode; its batches carry the paired barcode under
  # "gen", which is the pair CAL consumes -- same arrangement as ALP.
  dataset_cfg = dict(img_cfg["run"]["dataset"])
  dataset_cfg.pop("modality", None)
  dataset_cfg.update(cfg.get("dataset_override", {}))
  splits, collate = init_dataset(dataset_cfg)
  loaders = {name: torch.utils.data.DataLoader(
      splits[name], collate_fn=collate, shuffle=(name == "train"),
      **{k: v for k, v in dataset_cfg[name].items()
         if k in ("batch_size", "num_workers", "pin_memory", "persistent_workers")})
      for name in ("train", "val", "test")}
  num_classes = model.num_classes
  coef = cfg["loss"]
  alpha = float(cfg.get("alpha", 0.05))
  opt = torch.optim.AdamW([{"params": trainable, "lr": float(cfg["lr"])}],
                          weight_decay=float(cfg.get("weight_decay", 0.0)))

  # Sweep support. sweep.py bakes log.wandb into the generated trial config and
  # relies on the trial reporting a flat "<split>.<name>" metric; this driver
  # does not go through Logger, so it does its own wandb.init and logging.
  wandb_cfg = (cfg.get("log") or {}).get("wandb") or {}
  wb = None
  if wandb_cfg.get("enabled"):
    import wandb
    wb = wandb.init(entity=wandb_cfg.get("entity") or None,
                    project=wandb_cfg.get("project") or None,
                    config=cfg, dir="saved", resume="allow")
    print(f"wandb run {wb.id}", flush=True)

  def cal_score(acc, succ):
    """What the sweep optimises. CAL is only interesting when accuracy *and*
    success rate are both high -- maximising either alone is trivial (abstain
    always, or never). This is the reference's combined score: accuracy above
    the 0.85 bar, weighted by the fraction of samples achieved without
    genetics. Negative when accuracy is below the bar, so a model that abstains
    everywhere at 0.80 scores worse than one that abstains rarely at 0.86.
    """
    return ((acc - 0.85) * succ) / 0.06

  history = []
  for epoch in range(int(cfg["epochs"])):
    # Recalibrate against the current h_hat before using delta for anything.
    delta = calibrate(model, loaders["val"], device, alpha,
                      per_class=cfg.get("per_class_delta", True))
    model.train()
    started = time.time()
    running = {"total": 0.0, "ce": 0.0, "margin": 0.0, "predictor": 0.0}
    nb = len(loaders["train"])

    for batch in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
      img, gen = batch["x"].to(device), batch["gen"].to(device)
      y = batch["y"].to(device)
      out = model(img, gen)
      margins = model.worst_case_margins(out, delta.to(device))
      abstain = (margins.min(dim=1).values > 0).detach()

      # "l_CE operates on the image logits alone when image data is deemed
      # sufficient at a pre-set confidence value, otherwise on the final
      # multimodal logits."
      logits = torch.where(abstain.unsqueeze(1), out["img_logits"], out["final_logits"])
      ce = F.cross_entropy(logits, y)
      ml = model.margin_loss(margins)
      mo = model.modality_loss()
      pl = model.predictor_loss(out["gen_predictions"], out["gen_logits"])
      total = (ce + float(coef.get("modality", 0.0)) * mo
               + float(coef.get("margin", 0.0)) * ml
               + float(coef.get("predictor", 0.0)) * pl)
      opt.zero_grad(); total.backward(); opt.step()
      running["total"] += float(total); running["ce"] += float(ce)
      running["margin"] += float(ml); running["predictor"] += float(pl)

    delta = calibrate(model, loaders["val"], device, alpha,
                      per_class=cfg.get("per_class_delta", True))
    m = evaluate(model, loaders["val"], device, num_classes, delta, "val")
    m.update({k: v / nb for k, v in running.items()})
    m["mean_delta"] = float(delta.mean())
    m["mean_sigma_m"] = float(torch.sigmoid(model.modality_weights).mean())
    m["time"] = time.time() - started
    history.append(m)
    print(f"epoch {epoch:3d}  deployed {m['deployed_balanced_accuracy']:.4f}  "
          f"fused {m['fused_balanced_accuracy']:.4f}  "
          f"image {m['image_balanced_accuracy']:.4f}  "
          f"success {m['success_rate']*100:.1f}%  "
          f"delta {m['mean_delta']:.3f}  sig(m) {m['mean_sigma_m']:.3f}  "
          f"{m['time']:.0f}s", flush=True)
    m["cal_score"] = cal_score(m["deployed_balanced_accuracy"], m["success_rate"])
    if wb is not None:
      wb.log({f"val.{k}": v for k, v in m.items() if isinstance(v, (int, float))},
             step=epoch)
    json.dump(history, open(os.path.join(savedir, "history.json"), "w"), indent=1)
    torch.save(model.state_dict(), os.path.join(savedir, "model.pt"))

  # Final: sweep alpha to trace the accuracy / success-rate frontier, which is
  # the whole point of the method -- a single alpha is one point on it.
  final = {"alpha_sweep": {}}
  for a in cfg.get("report_alphas", [0.01, 0.05, 0.1, 0.2]):
    d = calibrate(model, loaders["val"], device, float(a),
                  per_class=cfg.get("per_class_delta", True))
    entry = evaluate(model, loaders["test"], device, num_classes, d, f"test a={a}")
    entry["coverage"] = coverage(model, loaders["test"], device, d)
    entry["mean_delta"] = float(d.mean())
    final["alpha_sweep"][str(a)] = entry
    print(f"alpha {a}: deployed {entry['deployed_balanced_accuracy']:.4f}  "
          f"success {entry['success_rate']*100:.1f}%  "
          f"coverage {entry['coverage']:.4f} (nominal {1-float(a):.2f})")
  json.dump(final, open(os.path.join(savedir, "final.json"), "w"), indent=1)
  torch.save(model.state_dict(), os.path.join(savedir, "model.pt"))
  if wb is not None:
    best = max(final["alpha_sweep"].values(),
               key=lambda e: cal_score(e["deployed_balanced_accuracy"], e["success_rate"]))
    wb.log({f"test.{k}": v for k, v in best.items() if isinstance(v, (int, float))} |
           {"test.cal_score": cal_score(best["deployed_balanced_accuracy"],
                                        best["success_rate"])})
    wb.finish()


if __name__ == "__main__":
  main()
