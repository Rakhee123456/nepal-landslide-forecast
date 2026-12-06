"""Picture of what the model sees (terrain + recent rain + soil wetness) and its prediction.
   python src/show_inputs.py            # default: year 4, day 77
   python src/show_inputs.py 4 60       # another day
"""
import sys, numpy as np, yaml, torch, datetime as dt
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from dataset import load_data, Normalizer, Prepared
from model import LandslideNet
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
d = load_data(cfg); ck = torch.load(cfg["train"]["checkpoint"], weights_only=False)
y = int(sys.argv[1]) if len(sys.argv) > 1 else 4
t = int(sys.argv[2]) if len(sys.argv) > 2 else 77
L = cfg["data"]["seq_len"]
date = dt.date(2021 + y, 5, 15) + dt.timedelta(days=t)
prep = Prepared(d, cfg, Normalizer.from_state(ck["norm"]))
m = LandslideNet(); m.load_state_dict(ck["state"]); m.eval()
dyn, stat, lab = prep.sample(y, t)
with torch.no_grad():
    risk = torch.sigmoid(m(torch.from_numpy(dyn)[None], torch.from_numpy(stat)[None]))[0, 0].numpy()
s = d["static"]; rc = d["road_cells"]
rain14 = d["rain"][y, t - L + 1:t + 1]
fig = plt.figure(figsize=(14, 7.6), dpi=110)
gs = fig.add_gridspec(2, 4, hspace=0.32, wspace=0.18)
def mp(ax, img, title, sub, cmap, **kw):
    im = ax.imshow(img, cmap=cmap, **kw); ax.plot(rc[:, 1], rc[:, 0], color="#191919", lw=1.2)
    ax.set_title(title, fontsize=11, loc="left", color="#191919"); ax.text(0, -0.06, sub, transform=ax.transAxes, fontsize=8.5, color="#666666", va="top")
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)
fig.text(0.02, 0.965, "WHERE it is  (terrain: does not change)", fontsize=13, color="#191919", )
mp(fig.add_subplot(gs[0, 0]), s[1], "Slope (degrees)", "Steeper = more dangerous", "Greys")
mp(fig.add_subplot(gs[0, 1]), s[5] * 100, "Clay in soil (%)", "More clay = weaker when wet", "Oranges")
mp(fig.add_subplot(gs[0, 2]), s[6], "Forest (1 = trees)", "Tree roots hold soil", "Greens", vmin=0, vmax=1)
mp(fig.add_subplot(gs[0, 3]), s[9], "Road cut (1 = cut slope)", "Black line = the highway", "Purples", vmin=0, vmax=1)
fig.text(0.02, 0.495, f"WHAT has happened recently  (changes every day)  +  model output for {date}", fontsize=13, color="#191919")
ax = fig.add_subplot(gs[1, 0])
days = [(date - dt.timedelta(days=L - 1 - k)).strftime("%d %b") for k in range(L)]
ax.bar(range(L), rain14.mean((1, 2)), color="#257de0", width=0.7)
ax.set_xticks(range(0, L, 3)); ax.set_xticklabels(days[::3], fontsize=8, rotation=0)
ax.set_title("Rain, last 14 days (mm/day)", fontsize=11, loc="left"); ax.tick_params(labelsize=8, colors="#666666")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.text(0, -0.17, f"Total: {rain14.mean((1,2)).sum():.0f} mm in 14 days (area average)", transform=ax.transAxes, fontsize=8.5, color="#666666")
mp(fig.add_subplot(gs[1, 1]), rain14.sum(0), "Total rain, 14 days (mm)", "More rain on higher hills", "Blues")
mp(fig.add_subplot(gs[1, 2]), d["vv"][y, t], "Soil wetness (radar VV, dB)", "Sentinel-1: darker blue = wetter soil", "YlGnBu")
ax = fig.add_subplot(gs[1, 3]); mp(ax, risk, "PREDICTED risk, next 72 h", "Circles = landslides that happened", "Reds")
ii, jj = np.nonzero(lab[0]); ax.scatter(jj, ii, s=12, facecolors="none", edgecolors="#191919", lw=0.7)
fig.suptitle("What the model sees, and what it predicts  (simulated Narayangadh–Mugling corridor)", fontsize=12, x=0.98, ha="right", y=0.995, color="#666666")
fig.savefig("outputs/model_inputs_explained.png", bbox_inches="tight")
print("ok", date, "risk max", risk.max().round(2), "landslides next 72h:", lab.sum())