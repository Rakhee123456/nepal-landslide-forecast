"""
Download highway and river lines for the corridor from OpenStreetMap (Overpass API).

  python data_pipeline/fetch_osm.py
  -> data/raw/roads.geojson, data/raw/rivers.geojson
"""
import argparse
import json
import os
import requests
import yaml

OVERPASS = "https://overpass-api.de/api/interpreter"


def query(bbox, selector):
    s, w, n, e = bbox
    q = f"[out:json][timeout:120];({selector}({s},{w},{n},{e}););out geom;"
    r = requests.post(OVERPASS, data={"data": q}, timeout=180)
    r.raise_for_status()
    feats = []
    for el in r.json()["elements"]:
        if "geometry" not in el:
            continue
        feats.append({"type": "Feature", "properties": el.get("tags", {}),
                      "geometry": {"type": "LineString",
                                   "coordinates": [[p["lon"], p["lat"]] for p in el["geometry"]]}})
    return {"type": "FeatureCollection", "features": feats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    r = yaml.safe_load(open(args.config))["region"]
    bbox = (r["lat_min"], r["lon_min"], r["lat_max"], r["lon_max"])
    os.makedirs("data/raw", exist_ok=True)
    roads = query(bbox, 'way["highway"~"^(trunk|primary)$"]')
    rivers = query(bbox, 'way["waterway"="river"]')
    json.dump(roads, open("data/raw/roads.geojson", "w"))
    json.dump(rivers, open("data/raw/rivers.geojson", "w"))
    print(f"roads: {len(roads['features'])} ways, rivers: {len(rivers['features'])} ways")


if __name__ == "__main__":
    main()
