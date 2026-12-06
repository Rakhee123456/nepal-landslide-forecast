"""
Compare the ConvLSTM with simpler methods on the held-out test season.

Baselines (always beat these before claiming deep learning helps):
  1. Rainfall threshold   - antecedent rain + forecast only (how many warning systems work today)
  2. Susceptibility map   - terrain/soil only, no weather (a static hazard map)
  3. Logistic regression  - terrain + hand-made rainfall features
  4. Gradient boosting    - same features, non-linear (a strong tabular baseline)
"""
import argparse
import json
import sys
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import Normalizer, Prepared, load_data, make_labels, road_buffer
from model import LandslideNet
from train import predict_grid


def tabular_features(d, cfg):
    """Per cell-day features -> (Y, D, H, W, F)."""
    rain = d["rain"]
    Y, D, H, W = rain.shape
    cs = np.concatenate([np.zeros((Y, 1, H, W), np.float32), np.cumsum(rain, 1)], 1)
    win = lambda k: cs[:, 1:] - cs[:, np.maximum(np.arange(D) + 1 - k, 0)]
    api = np.zeros_like(rain)
    for t in range(D):
        api[:, t] = rain[:, t] + (0.9 * api[:, t - 1] if t else 0)
    dyn = [np.log1p(x) for x in (rain, win(3), win(7), win(14), api, d["fc_rain"])]
    dyn += [d["vv"], d["vh"]]
    stat = np.broadcast_to(d["static"].transpose(1, 2, 0), (Y, D, H, W, d["static"].shape[0]))
    names = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "api", "forecast_72h", "vv", "vh"] + \
        list(d["static_names"])
    return np.concatenate([np.stack(dyn, -1), stat], -1).astype(np.float32), names


def recall_at_top(p, y, pct):
    k = max(1, int(len(p) * pct / 100))
    top = np.argpartition(-p, k)[:k]
    return float(y[top].sum() / max(1, y.sum()))


def metric_row(p, y):
    return dict(roc_auc=round(float(roc_auc_score(y, p)), 3),
                pr_auc=round(float(average_precision_score(y, p)), 3),
                recall_top3pct=round(recall_at_top(p, y, 3), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ck = torch.load(cfg["train"]["checkpoint"], weights_only=False)
    d = load_data(cfg)
    L, hz = cfg["data"]["seq_len"], cfg["data"]["horizon"]
    D = d["rain"].shape[1]
    days = np.arange(L - 1, D - hz)
    tr, te = cfg["season"]["train_years"], cfg["season"]["test_years"]
    rng = np.random.default_rng(0)

    X, names = tabular_features(d, cfg)
    lab = make_labels(d["events"], hz)
    rb = road_buffer(d["road_cells"], *lab.shape[2:])

    # Training rows for tabular baselines: all positives + 400k random negatives
    Xtr = X[tr][:, days].reshape(-1, X.shape[-1])
    ytr = lab[tr][:, days].ravel()
    pos = np.flatnonzero(ytr)
    neg = rng.choice(np.flatnonzero(ytr == 0), 400_000, replace=False)
    idx = np.concatenate([pos, neg])
    Xs, ys = Xtr[idx], ytr[idx]

    Xte = X[te][:, days].reshape(-1, X.shape[-1])
    yte = lab[te][:, days].ravel()
    road_te = np.broadcast_to(rb, lab[te][:, days].shape).ravel()

    preds = {}
    rain_cols = [names.index("api"), names.index("forecast_72h")]
    preds["Rainfall threshold"] = Xte[:, rain_cols].sum(1)
    stat_cols = [i for i, n in enumerate(names) if n in d["static_names"]]
    preds["Susceptibility map"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)) \
        .fit(Xs[:, stat_cols], ys).predict_proba(Xte[:, stat_cols])[:, 1]
    preds["Logistic regression"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)) \
        .fit(Xs, ys).predict_proba(Xte)[:, 1]
    preds["Gradient boosting"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                                random_state=0) \
        .fit(Xs, ys).predict_proba(Xte)[:, 1]

    mc = cfg["model"]
    model = LandslideNet(mc["dyn_channels"], mc["static_channels"], mc["hidden"], mc["layers"])
    model.load_state_dict(ck["state"])
    prep = Prepared(d, cfg, Normalizer.from_state(ck["norm"]))
    p, y, _ = predict_grid(model, prep, te)
    assert np.array_equal(y.ravel(), yte), "label alignment"
    preds["ConvLSTM (ours)"] = p.ravel()

    if "true_prob" in d:  # simulation only: the best any model could possibly do
        tp = d["true_prob"].astype(np.float32)
        ceil = np.ones_like(tp)
        for k in range(1, hz + 1):
            ceil[:, :-k] *= 1 - tp[:, k:]
        preds["Ceiling (true physics)"] = (1 - ceil)[te][:, days].ravel()

    results = {}
    print(f"\nTest season (year {te}): {int(yte.sum())} positive cell-days, "
          f"base rate {yte.mean():.4f}\n")
    print(f"{'Method':22s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'Recall@top3%':>13s}  |  road corridor PR-AUC")
    for k, v in preds.items():
        r_all, r_road = metric_row(v, yte), metric_row(v[road_te], yte[road_te])
        results[k] = dict(all_cells=r_all, road_corridor=r_road)
        print(f"{k:22s} {r_all['roc_auc']:8.3f} {r_all['pr_auc']:8.3f} {r_all['recall_top3pct']:13.3f}"
              f"  |  {r_road['pr_auc']:.3f}")
    results["_info"] = dict(test_years=te, positives=int(yte.sum()), base_rate=float(yte.mean()),
                            note="Simulated data unless data/dataset.npz was built from real sources")
    json.dump(results, open("outputs/metrics.json", "w"), indent=2)

    # Chart: PR-AUC per method (single series; ours highlighted)
    keys = list(preds)
    vals = [results[k]["all_cells"]["pr_auc"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    colors = ["#257de0" if "ours" in k else "#b5b5b5" for k in keys]
    bars = ax.barh(keys, vals, color=colors, height=0.6)
    for b, k in zip(bars, keys):
        if k.startswith("Ceiling"):
            b.set_facecolor("#ffffff"); b.set_edgecolor("#9c9c9c"); b.set_hatch("///")
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center",
                fontsize=9, color="#191919")
    ax.axvline(yte.mean(), color="#666666", lw=1, ls="--")
    ax.text(yte.mean() + max(vals) * 0.012, len(keys) - 0.45, "random guess", fontsize=8,
            color="#666666")
    ax.invert_yaxis()
    ax.set_xlabel("PR-AUC on test season (higher is better)", color="#666666", fontsize=9)
    ax.set_title("72-hour landslide forecast: ConvLSTM vs baselines (simulated data)",
                 fontsize=10, color="#191919", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig("outputs/model_comparison.png")
    print("\nSaved outputs/metrics.json and outputs/model_comparison.png")


if __name__ == "__main__":
    main()
