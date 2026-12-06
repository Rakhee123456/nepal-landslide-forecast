"""
Export real input layers for the corridor from Google Earth Engine (free for students/research).

  pip install earthengine-api && earthengine authenticate
  python data_pipeline/gee_export.py --project YOUR_GEE_PROJECT --years 2019 2020 2021 2022 2023 2024

Exports GeoTIFFs to Google Drive folder "nepal_landslide":
  static.tif           elevation, slope, aspect, clay fraction, forest (5 bands)
  rain_<year>.tif      daily rainfall, one band per day (15 May - 15 Nov)
  vv_<year>.tif        Sentinel-1 VV (dB), latest acquisition up to each day
  vh_<year>.tif        Sentinel-1 VH (dB), latest acquisition up to each day

Download them into data/raw/ and run data_pipeline/build_dataset.py.
"""
import argparse
import ee
import yaml

CRS = "EPSG:32645"  # UTM 45N - change to EPSG:32644 for areas west of 84°E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--project", required=True)
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--rain", choices=["chirps", "imerg"], default="chirps")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ee.Initialize(project=args.project)

    r = cfg["region"]
    region = ee.Geometry.Rectangle([r["lon_min"], r["lat_min"], r["lon_max"], r["lat_max"]])
    scale = r["cell_m"]

    def export(img, name):
        task = ee.batch.Export.image.toDrive(
            image=img.toFloat(), description=name, folder="nepal_landslide", fileNamePrefix=name,
            region=region, scale=scale, crs=CRS, maxPixels=1e10)
        task.start()
        print("started export:", name)

    # ---- Static layers
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    terrain = ee.Terrain.products(dem)
    clay = ee.Image("projects/soilgrids-isric/clay_mean").select("clay_0-5cm_mean").divide(1000)
    forest = ee.ImageCollection("ESA/WorldCover/v200").first().eq(10)
    static = (dem.rename("elevation").addBands(terrain.select("slope")).addBands(terrain.select("aspect"))
              .addBands(clay.rename("clay")).addBands(forest.rename("forest")))
    export(static, "static")

    # ---- Dynamic layers, per monsoon season
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))

    for year in args.years:
        start = ee.Date.fromYMD(year, 5, 15)
        n_days = 184
        days = ee.List.sequence(0, n_days - 1)

        def daily_rain(k):
            d0 = start.advance(k, "day")
            if args.rain == "chirps":
                col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
                return col.filterDate(d0, d0.advance(1, "day")).sum().rename("rain")
            col = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")  # mm/h, 30 min
            return col.filterDate(d0, d0.advance(1, "day")).sum().multiply(0.5).rename("rain")

        def s1_latest(k, band):
            d1 = start.advance(ee.Number(k).add(1), "day")
            img = (s1.filterDate(d1.advance(-24, "day"), d1).sort("system:time_start")
                   .select(band).mosaic())                     # newest image on top
            return img.focalMedian(30, "circle", "meters").rename(band)

        rain = ee.ImageCollection(days.map(daily_rain)).toBands()
        vv = ee.ImageCollection(days.map(lambda k: s1_latest(k, "VV"))).toBands()
        vh = ee.ImageCollection(days.map(lambda k: s1_latest(k, "VH"))).toBands()
        export(rain, f"rain_{year}")
        export(vv, f"vv_{year}")
        export(vh, f"vh_{year}")

    print("Track progress at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
