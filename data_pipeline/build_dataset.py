"""
Build data/dataset.npz from real exports - same format as src/synthetic.py.

  pip install rasterio shapely pyproj scipy
  python data_pipeline/build_dataset.py --years 2019 2020 2021 2022 2023 2024 \
      --inventory data/raw/landslides.csv

Inputs in data/raw/:
  static.tif, rain_<year>.tif, vv_<year>.tif, vh_<year>.tif   (from gee_export.py)
  roads.geojson, rivers.geojson                               (from fetch_osm.py)
  landslides.csv  with columns: date (YYYY-MM-DD), lat, lon   (see README: label sources)
Optional:
  fc_<year>.tif   archived 72 h rainfall forecasts (one band per day). Without it the
                  observed rain of the next 3 days is used ("perfect forecast" - optimistic;
                  say so in your report).

After building, set season.years / train / val / test in config.yaml to match
(e.g. 6 seasons: train [0,1,2,3], val [4], test [5]).
"""
import argparse
import csv
import datetime as dt
import json
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, shape
from shapely.ops import linemerge, transform as shp_transform

RAW = "data/raw"
DAYS = 184


def read(path):
    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.transform, src.crs


def lines(path, to_crs):
    tr = Transformer.from_crs("EPSG:4326", to_crs, always_xy=True).transform
    return [shp_transform(tr, shape(f["geometry"])) for f in json.load(open(path))["features"]]


def ordered_road_cells(road_lines, transform, H, W, step):
    merged = linemerge(road_lines)
    main = max(getattr(merged, "geoms", [merged]), key=lambda g: g.length)  # longest highway
    cells = []
    for dist in np.arange(0, main.length, step):
        p = main.interpolate(dist)
        r, c = rasterio.transform.rowcol(transform, p.x, p.y)
        if 0 <= r < H and 0 <= c < W and (not cells or cells[-1] != (r, c)):
            cells.append((r, c))
    return np.array(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--inventory", default=f"{RAW}/landslides.csv")
    ap.add_argument("--out", default="data/dataset.npz")
    args = ap.parse_args()

    st, transform, crs = read(f"{RAW}/static.tif")
    elev, slope, aspect, clay, forest = st
    H, W = elev.shape
    cell_m = abs(transform.a)

    curv = (np.roll(elev, 1, 0) + np.roll(elev, -1, 0) + np.roll(elev, 1, 1)
            + np.roll(elev, -1, 1) - 4 * elev) / cell_m ** 2
    curv_z = (curv - curv.mean()) / curv.std()

    roads = lines(f"{RAW}/roads.geojson", crs)
    rivers = lines(f"{RAW}/rivers.geojson", crs)
    road_r = rasterize([(g, 1) for g in roads], (H, W), transform=transform, all_touched=True)
    river_r = rasterize([(g, 1) for g in rivers], (H, W), transform=transform, all_touched=True)
    dist_road = distance_transform_edt(road_r == 0) * cell_m
    dist_river = distance_transform_edt(river_r == 0) * cell_m
    road_cut = (dist_road <= 2 * cell_m).astype(np.float32)

    asp = np.radians(aspect)
    static = np.stack([elev, slope, np.sin(asp), np.cos(asp), curv_z, clay, forest,
                       dist_road, dist_river, road_cut]).astype(np.float32)
    names = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "curvature_z",
             "clay_frac", "forest", "dist_road_m", "dist_river_m", "road_cut"]

    rain, vv, vh, fc = [], [], [], []
    for y in args.years:
        r = read(f"{RAW}/rain_{y}.tif")[0][:DAYS]
        rain.append(np.nan_to_num(r))
        vv.append(np.nan_to_num(read(f"{RAW}/vv_{y}.tif")[0][:DAYS], nan=-15))
        vh.append(np.nan_to_num(read(f"{RAW}/vh_{y}.tif")[0][:DAYS], nan=-22))
        try:
            fc.append(np.nan_to_num(read(f"{RAW}/fc_{y}.tif")[0][:DAYS]))
        except rasterio.errors.RasterioIOError:
            f = np.zeros_like(r)
            for t in range(DAYS):
                f[t] = r[t + 1:t + 4].sum(0)
            fc.append(f)
    rain, vv, vh, fc = map(np.stack, (rain, vv, vh, fc))

    # Landslide inventory -> events grid
    events = np.zeros(rain.shape, np.uint8)
    to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    used = 0
    for row in csv.DictReader(open(args.inventory)):
        date = dt.date.fromisoformat(row["date"][:10])
        if date.year not in args.years:
            continue
        t = (date - dt.date(date.year, 5, 15)).days
        if not 0 <= t < DAYS:
            continue
        x, yv = to_xy.transform(float(row["lon"]), float(row["lat"]))
        i, j = rasterio.transform.rowcol(transform, x, yv)
        if 0 <= i < H and 0 <= j < W:
            events[args.years.index(date.year), t, i, j] = 1
            used += 1
    print(f"Landslide records placed on grid: {used}")

    road_cells = ordered_road_cells(roads, transform, H, W, cell_m)
    np.savez_compressed(args.out, static=static, static_names=np.array(names), rain=rain, vv=vv,
                        vh=vh, fc_rain=fc, events=events, road_cells=road_cells)
    print(f"Saved {args.out}: grid {H}x{W}, {len(args.years)} seasons, {len(road_cells)} road cells")
    print("Update config.yaml: grid.H/W, region.cell_m, season.years and the year splits.")


if __name__ == "__main__":
    main()
