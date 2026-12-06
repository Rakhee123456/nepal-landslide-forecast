"""Train the ConvLSTM, keep the best epoch by validation PR-AUC, and set alert thresholds."""
import argparse
import time
import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import (Normalizer, PatchDataset, Prepared, full_grid_batches,
                     load_data, road_buffer)
from model import LandslideNet, focal_loss


@torch.no_grad()
def predict_grid(model, prep, years, batch=8, day_step=1):
    model.eval()
    probs, labs, keys = [], [], []
    for dyn, stat, lab, chunk in full_grid_batches(prep, years, batch, day_step):
        probs.append(torch.sigmoid(model(dyn, stat))[:, 0].numpy())
        labs.append(lab[:, 0].numpy())
        keys += chunk
    return np.concatenate(probs), np.concatenate(labs), keys


def scores(p, y):
    p, y = p.ravel(), y.ravel()
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                base_rate=float(y.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = load_data(cfg)
    norm = Normalizer(d, cfg["season"]["train_years"])
    prep = Prepared(d, cfg, norm)
    tc, mc = cfg["train"], cfg["model"]

    model = LandslideNet(mc["dyn_channels"], mc["static_channels"], mc["hidden"], mc["layers"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=1e-4)
    total = tc["epochs"] * tc["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=total)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    best, best_state = -1, None
    for ep in range(tc["epochs"]):
        ds = PatchDataset(prep, cfg["season"]["train_years"], cfg,
                          tc["steps_per_epoch"] * tc["batch_size"], seed=cfg["seed"] + ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=tc["batch_size"])
        model.train()
        t0, losses = time.time(), []
        for dyn, stat, lab in dl:
            loss = focal_loss(model(dyn, stat), lab, tc["focal_alpha"], tc["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        p, y, _ = predict_grid(model, prep, cfg["season"]["val_years"], day_step=3)
        s = scores(p, y)
        print(f"epoch {ep + 1}/{tc['epochs']}  loss {np.mean(losses):.4f}  "
              f"val ROC-AUC {s['roc_auc']:.3f}  PR-AUC {s['pr_auc']:.3f} "
              f"(chance {s['base_rate']:.4f})  {time.time() - t0:.0f}s", flush=True)
        if s["pr_auc"] > best:
            best, best_state = s["pr_auc"], {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    # Alert thresholds: flag the riskiest X% of road-side cell-days in the validation season
    p, _, _ = predict_grid(model, prep, cfg["season"]["val_years"])
    rb = road_buffer(d["road_cells"], prep.H, prep.W)
    road_p = p[:, rb].ravel()
    ac = cfg["alerts"]
    thresholds = {
        "VERY HIGH": float(np.percentile(road_p, 100 - ac["very_high_top_pct"])),
        "HIGH": float(np.percentile(road_p, 100 - ac["high_top_pct"])),
        "MODERATE": float(np.percentile(road_p, 100 - ac["moderate_top_pct"])),
    }
    print("Alert thresholds:", {k: round(v, 4) for k, v in thresholds.items()})
    torch.save(dict(state=best_state, cfg=cfg, norm=norm.state(), thresholds=thresholds),
               tc["checkpoint"])
    print(f"Saved best model (val PR-AUC {best:.3f}) to {tc['checkpoint']}")


if __name__ == "__main__":
    main()
