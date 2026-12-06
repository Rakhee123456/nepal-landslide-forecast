"""
Daily forecast: risk map for the whole corridor, risk per road segment, SMS alerts.

  python src/predict.py                       # demo: wettest forecast day of the test season
  python src/predict.py --year 4 --day 75     # a specific day
  python src/predict.py --send                # actually send SMS (provider set in config.yaml)
"""
import argparse
import os
import datetime as dt
import json
import sys
import numpy as np
import torch
import yaml
import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from branca.element import Element

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from alerts import dispatch, level_for
from dataset import Normalizer, Prepared, load_data
from model import LandslideNet

STATUS = {"LOW": "#0aac23", "MODERATE": "#fbb315", "HIGH": "#f18a59", "VERY HIGH": "#dc3c3d"}


def cell_latlon(i, j, cfg):
    r, (H, W) = cfg["region"], (cfg["grid"]["H"], cfg["grid"]["W"])
    lat = r["lat_max"] - (i + 0.5) / H * (r["lat_max"] - r["lat_min"])
    lon = r["lon_min"] + (j + 0.5) / W * (r["lon_max"] - r["lon_min"])
    return float(lat), float(lon)


def road_segments(road_cells, risk, truth, cfg, thresholds, buf=2):
    cell_km = cfg["region"]["cell_m"] / 1000
    step = np.r_[0, np.hypot(*np.diff(road_cells, axis=0).T)] * cell_km
    km = np.cumsum(step)
    seg_id = (km // cfg["alerts"]["segment_km"]).astype(int)
    segs = []
    for s in np.unique(seg_id):
        cells = road_cells[seg_id == s]
        win = lambda a: max(a[i, max(0, j - buf):j + buf + 1].max() for i, j in cells)
        p = float(win(risk))
        segs.append(dict(
            id=int(s) + 1, km_start=float(km[seg_id == s][0]), km_end=float(km[seg_id == s][-1]),
            risk=round(p, 4), level=level_for(p, thresholds),
            observed_landslide=bool(win(truth)), cells=cells,
            path=[cell_latlon(i, j, cfg) for i, j in cells]))
    return segs


def main():
    try:  # Windows terminals may not print Nepali text by default
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--year", type=int)
    ap.add_argument("--day", type=int)
    ap.add_argument("--send", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    os.makedirs("outputs", exist_ok=True)
    ck = torch.load(cfg["train"]["checkpoint"], weights_only=False)
    mc = cfg["model"]
    model = LandslideNet(mc["dyn_channels"], mc["static_channels"], mc["hidden"], mc["layers"])
    model.load_state_dict(ck["state"])
    model.eval()

    d = load_data(cfg)
    prep = Prepared(d, cfg, Normalizer.from_state(ck["norm"]))
    y = args.year if args.year is not None else cfg["season"]["test_years"][0]
    days = list(prep.valid_days())
    t = args.day if args.day is not None else max(days, key=lambda k: d["fc_rain"][y, k].mean())

    dyn, stat, lab = prep.sample(y, t)
    with torch.no_grad():
        risk = torch.sigmoid(model(torch.from_numpy(dyn)[None], torch.from_numpy(stat)[None]))[0, 0].numpy()
    truth = lab[0]
    date = dt.date(2021 + y, 5, 15) + dt.timedelta(days=int(t))
    date_str = date.isoformat()
    road = cfg["region"]["name"]
    segs = road_segments(d["road_cells"], risk, truth, cfg, ck["thresholds"])

    # --- Static PNG risk map
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=140)
    im = ax.imshow(risk, cmap="Reds", vmin=0, vmax=max(ck["thresholds"]["VERY HIGH"] * 1.5, risk.max()))
    ii, jj = np.nonzero(truth)
    ax.scatter(jj, ii, s=14, facecolors="none", edgecolors="#191919", lw=0.8,
               label="Landslides that actually happened (next 72 h)")
    for s in segs:
        ax.plot(s["cells"][:, 1], s["cells"][:, 0], color=STATUS[s["level"]], lw=3,
                solid_capstyle="round")
    ax.set_title(f"72 h landslide risk from {date_str} (simulated data)", fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Probability of landslide per 150 m cell", fontsize=8)
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig("outputs/risk_map.png")

    # --- Interactive web map
    r = cfg["region"]
    m = folium.Map(location=[(r["lat_min"] + r["lat_max"]) / 2, (r["lon_min"] + r["lon_max"]) / 2],
                   zoom_start=12, tiles=None)
    # OpenStreetMap's own tile servers block maps opened from a local file, so use Esri tiles
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors", name="Topographic map (Esri)").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, Maxar, Earthstar Geographics", name="Satellite (Esri)").add_to(m)
    vmax = max(ck["thresholds"]["VERY HIGH"] * 1.5, float(risk.max()))
    rgba = (plt.get_cmap("Reds")(np.clip(risk / vmax, 0, 1)) * 255).astype(np.uint8)
    rgba[..., 3] = (np.clip(risk / vmax, 0, 1) ** 0.6 * 200).astype(np.uint8)
    folium.raster_layers.ImageOverlay(rgba, bounds=[[r["lat_min"], r["lon_min"]], [r["lat_max"], r["lon_max"]]],
                                      name="Risk (72 h)", mercator_project=True).add_to(m)
    for s in segs:
        folium.PolyLine(s["path"], color=STATUS[s["level"]], weight=7, opacity=0.95,
                        tooltip=(f"Segment {s['id']} · km {s['km_start']:.1f}–{s['km_end']:.1f} · "
                                 f"{s['level']} · p={s['risk']:.3f}"
                                 + (" · landslide occurred" if s["observed_landslide"] else ""))).add_to(m)
    for i, j in zip(ii, jj):
        folium.CircleMarker(cell_latlon(i, j, cfg), radius=3, color="#191919", weight=1,
                            fill=False, tooltip="Observed landslide (ground truth)").add_to(m)
    counts = {lv: sum(s["level"] == lv for s in segs) for lv in STATUS}
    legend = "".join(f"<div><span style='display:inline-block;width:14px;height:4px;background:{c};"
                     f"margin-right:6px;vertical-align:middle'></span>{lv} ({counts[lv]} segments)</div>"
                     for lv, c in STATUS.items())
    m.get_root().html.add_child(Element(
        f"<div style='position:fixed;top:12px;left:56px;z-index:9999;background:#fff;padding:10px 12px;"
        f"border-radius:8px;font:12px system-ui;color:#191919;box-shadow:0 1px 4px rgba(0,0,0,.25)'>"
        f"<b>{road}: landslide risk, next 72 h</b><br>Forecast issued {date_str}<br>"
        f"<span style='color:#666'>Simulated demo data · circles = landslides that happened</span>"
        f"<div style='margin-top:6px'>{legend}</div></div>"))
    folium.LayerControl().add_to(m)
    m.save("outputs/risk_map.html")

    log = dispatch(segs, road, date_str, cfg["alerts"]["provider"] if args.send else "dryrun",
                   cfg["alerts"]["subscribers_csv"], cfg["region"].get("name_ne"))
    out = dict(date=date_str, year=y, day=int(t),
               segments=[{k: v for k, v in s.items() if k not in ("path", "cells")} for s in segs], sms=log)
    json.dump(out, open("outputs/alerts.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print(f"Forecast for {road}, issued {date_str} (year {y}, day {t})")
    print(f"{'Seg':>3} {'km':>11} {'risk':>7}  {'level':10} landslide happened?")
    for s in segs:
        print(f"{s['id']:>3} {s['km_start']:5.1f}-{s['km_end']:<5.1f} {s['risk']:7.3f}  "
              f"{s['level']:10} {'YES' if s['observed_landslide'] else ''}")
    print(f"\n{len(log)} SMS prepared ({'sent' if args.send else 'dry run'}). Example:")
    for entry in log[:2]:
        print(" ", entry["to"], "→", entry["text"])
    print("\nSaved outputs/risk_map.png, outputs/risk_map.html, outputs/alerts.json")


if __name__ == "__main__":
    main()