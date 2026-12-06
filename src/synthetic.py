"""
Simulated landslide dataset for a Himalayan highway corridor.

Use it to develop and test the full pipeline before the real satellite data is
ready. The physics is simplified but grounded in the infinite-slope stability
model used in landslide engineering:

    FS = c / (gamma*z*sin(b)*cos(b)) + (1 - m*gamma_w/gamma) * tan(phi)/tan(b)

  b   = slope angle         phi = soil friction angle (lower for clay soils)
  c   = cohesion (roots add strength, road cuts remove it)
  m   = saturation of the soil, driven by antecedent monsoon rain

A slope fails when FS < 1. Daily failure probability rises sharply as FS
drops, with an extra kick from intense rain on the day itself.

The output has exactly the same format as data_pipeline/build_dataset.py, so
training and prediction code does not care which one you use.
"""
import argparse
import numpy as np
import yaml


def smooth_noise(rng, H, W, scale):
    """Gaussian-filtered white noise, standardised (spatially correlated field)."""
    noise = rng.standard_normal((H, W))
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    filt = np.exp(-2 * (np.pi * scale) ** 2 * (kx ** 2 + ky ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    return (out - out.mean()) / (out.std() + 1e-9)


def make_terrain(rng, H, W, cell_m):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # River winds down the valley; the highway hugs its bank (like the Trishuli road)
    river_x = W * 0.5 + 12 * np.sin(yy[:, 0] / 15.0)
    road_x = river_x + 3.0 + 1.5 * np.sin(yy[:, 0] / 7.0)
    dist_river = np.abs(xx - river_x[:, None])
    dist_road = np.abs(xx - road_x[:, None])

    elev = (200 + 60 * dist_river + 160 * smooth_noise(rng, H, W, 8)
            + 40 * smooth_noise(rng, H, W, 2))
    gy, gx = np.gradient(elev, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, gy)
    curv = (np.roll(elev, 1, 0) + np.roll(elev, -1, 0) + np.roll(elev, 1, 1)
            + np.roll(elev, -1, 1) - 4 * elev) / cell_m ** 2
    curv_z = (curv - curv.mean()) / curv.std()

    clay = np.clip(0.30 + 0.10 * smooth_noise(rng, H, W, 6), 0.05, 0.6)
    forest_p = 1 / (1 + np.exp(-(0.8 * smooth_noise(rng, H, W, 5) + 0.02 * (dist_road - 6))))
    forest = (rng.random((H, W)) < forest_p).astype(np.float32)
    road_cut = (dist_road <= 2.0).astype(np.float32)

    # Geotechnical parameters the model never sees directly
    phi = np.radians(36 - 25 * (clay - 0.3) + 1.5 * smooth_noise(rng, H, W, 3))
    cohesion = 0.25 * (1 + 0.8 * forest) * (1 - 0.6 * road_cut)
    wetness = np.clip(1 + 0.4 * curv_z + 0.5 * np.exp(-dist_river / 6), 0.4, 2.2)

    static = np.stack([
        elev, slope, np.sin(aspect), np.cos(aspect), curv_z, clay, forest,
        dist_road * cell_m, dist_river * cell_m, road_cut,
    ]).astype(np.float32)
    names = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "curvature_z",
             "clay_frac", "forest", "dist_road_m", "dist_river_m", "road_cut"]
    road_rows = np.arange(H)
    road_cols = np.clip(np.round(road_x).astype(int), 0, W - 1)
    geo = dict(phi=phi, cohesion=cohesion, wetness=wetness, slope=slope)
    return static, names, np.stack([road_rows, road_cols], 1), geo


def simulate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    H, W = cfg["grid"]["H"], cfg["grid"]["W"]
    Y, D = cfg["season"]["years"], cfg["season"]["days"]
    cell_m = cfg["region"]["cell_m"]
    revisit = cfg["data"]["s1_revisit_days"]
    hz = cfg["data"]["horizon"]

    static, names, road_cells, geo = make_terrain(rng, H, W, cell_m)
    elev_n = (static[0] - static[0].min()) / np.ptp(static[0])
    beta = np.radians(np.clip(geo["slope"], 3, 65))

    rain = np.zeros((Y, D, H, W), np.float32)
    vv = np.zeros_like(rain)
    vh = np.zeros_like(rain)
    events = np.zeros((Y, D, H, W), np.uint8)
    true_prob = np.zeros((Y, D, H, W), np.float16)

    days = np.arange(D)
    for y in range(Y):
        intensity = rng.uniform(0.8, 1.25)  # wet / dry monsoon years
        seasonal = 1.5 + 20 * intensity * np.exp(-((days - 80) / 38.0) ** 2)
        api = np.zeros((H, W), np.float32)
        s1_vv = s1_vh = None
        for d in range(D):
            regional = rng.gamma(0.9, seasonal[d] / 0.9)
            if rng.random() < 0.035:      # cloudburst / monsoon depression
                regional *= rng.uniform(3, 6)
            storm = np.clip(1 + 0.7 * smooth_noise(rng, H, W, 10), 0.1, None)
            r = regional * (0.8 + 0.5 * elev_n) * storm
            rain[y, d] = r
            api = 0.9 * api + r          # antecedent precipitation index

            # Infinite-slope factor of safety
            m = np.clip(api * geo["wetness"] / 220.0, 0, 1)
            fs = (geo["cohesion"] / (np.sin(beta) * np.cos(beta) + 1e-3) * 0.35
                  + (1 - 0.5 * m) * np.tan(geo["phi"]) / np.tan(beta))
            logit = 7.0 * (1 - fs) + 0.012 * np.minimum(r, 200) - 7.2
            p = 1 / (1 + np.exp(-logit))
            true_prob[y, d] = p
            events[y, d] = rng.random((H, W)) < p

            # Sentinel-1 backscatter: wetter soil -> brighter VV; only every `revisit` days
            if d % revisit == 0 or s1_vv is None:
                s1_vv = (-13 + 4.0 * m + 2.0 * static[6] + 0.08 * (static[1] - 25)
                         + rng.normal(0, 1.0, (H, W)))
                s1_vh = (-20 + 3.0 * m + 3.0 * static[6] + rng.normal(0, 1.2, (H, W)))
            vv[y, d], vh[y, d] = s1_vv, s1_vh

    # 72-hour rainfall forecast issued on each day (true future rain x forecast error)
    fc = np.zeros_like(rain)
    for d in range(D):
        fut = rain[:, d + 1:d + 1 + hz].sum(1)
        fc[:, d] = fut * rng.lognormal(0, 0.45, size=(Y, 1, 1))

    return dict(static=static, static_names=np.array(names), rain=rain, vv=vv, vh=vh,
                fc_rain=fc, events=events, road_cells=road_cells,
                true_prob=true_prob)  # only known in simulation: used for the evaluation ceiling


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    data = simulate(cfg)
    np.savez_compressed(cfg["data"]["path"], **data)
    ev = data["events"]
    print(f"Saved {cfg['data']['path']}")
    print(f"Landslide cells per season: {ev.reshape(ev.shape[0], -1).sum(1)}")
    print(f"Event rate per cell-day: {ev.mean():.2e}")
    rc = data["road_cells"]
    near = np.zeros(ev.shape[2:], bool)
    for i, j in rc:
        near[i, max(0, j - 2):j + 3] = True
    print(f"Share of landslides within 300 m of the road: {ev[..., near].sum() / ev.sum():.1%}")
