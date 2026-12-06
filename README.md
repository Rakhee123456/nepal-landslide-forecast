# Highway Landslide Forecasting for Nepal (ConvLSTM)

Forecast the chance of a landslide on each 1.5 km segment of a Nepali highway for the next **72 hours**. When the risk is high, send bilingual **SMS alerts** to traffic police, bus operators and drivers.

Demo corridor: **Narayangadh–Mugling road** (Trishuli valley). Change `region` in `config.yaml` to cover the Prithvi Highway, BP Highway, or any other road.

```
 Daily rain (CHIRPS/GPM) ─┐
 Sentinel-1 radar VV/VH ──┼─► ConvLSTM (14-day memory) ─┐
                          │                             ├─► risk per 150 m cell ─► risk per road segment ─► SMS + web map
 DEM slope, soil, forest, ┘                             │
 road cut, river, 72 h rain forecast ─► CNN encoder ────┘
```

## Quick start (runs in ~10 minutes on a laptop CPU, no GPU needed)

```bash
pip install torch numpy scikit-learn pyyaml matplotlib folium requests
bash run_all.sh
```

| Step | Script | Output |
|---|---|---|
| 1. Simulated data | `src/synthetic.py` | `data/dataset.npz`: 5 monsoon seasons, 96×96 grid |
| 2. Train | `src/train.py` | `outputs/model.pt`, alert thresholds |
| 3. Evaluate | `src/evaluate.py` | `outputs/metrics.json`, `outputs/model_comparison.png` |
| 4. Forecast and alert | `src/predict.py [--year 4 --day 77] [--send]` | `outputs/risk_map.html` (interactive), `risk_map.png`, `alerts.json` |

## Why simulated data first?
Real landslide inventories for Nepal are small and messy. The simulator lets you build and debug the whole pipeline before the real data is ready. It is based on the **infinite-slope factor-of-safety model** used by geotechnical engineers. Monsoon rain wets the soil, pore pressure rises, and steep, cut, clay-rich slopes fail first. Because the true failure probability is known in the simulation, we can also compute a **ceiling**: the best score any model could possibly reach. The data is still a stand-in, and every chart is labelled "simulated".

## Results (held-out 5th season, simulated data)

| Method | ROC-AUC | PR-AUC | Landslides caught when flagging the riskiest 3% of cell-days | PR-AUC, road corridor only |
|---|---|---|---|---|
| Rainfall threshold (rain only) | 0.797 | 0.008 | 16% | 0.036 |
| Susceptibility map (terrain only) | 0.842 | 0.013 | 23% | 0.024 |
| Logistic regression (hand-made features) | **0.914** | **0.029** | **40%** | 0.054 |
| Gradient boosting (hand-made features) | 0.909 | 0.027 | 39% | 0.050 |
| **ConvLSTM (this project)** | 0.895 | **0.029** | 36% | **0.058** |
| Ceiling (true physics, unreachable) | 0.928 | 0.042 | 47% | 0.072 |

Random guessing gives PR-AUC 0.002, the base rate.

**Honest reading of the results**
- Combining weather and terrain catches about 2–3× more landslides than using rain alone or terrain alone. That is the main finding.
- The ConvLSTM learns its rainfall features straight from raw daily data and scores best along the road corridor. However, it does **not** clearly beat a well-built logistic regression here. The hand-made "antecedent rain index" happens to match how the simulator works. On real data, where the physics is unknown, learning features is expected to matter more. That is the hypothesis to test.
- Extending the model's memory from 14 to 30 days did **not** help (PR-AUC 0.029 both times), so 14 days is the default.
- Even the ceiling has a low PR-AUC, because landslides are partly random. The useful framing is **ranking and triage**: tell road crews where to watch tonight, not exactly where a slope will fail.

## Moving to real data

1. **Earth Engine exports.** Sign up for Google Earth Engine (free for students and research), then run:
   `python data_pipeline/gee_export.py --project <id> --years 2019 2020 2021 2022 2023 2024`
   This exports CHIRPS or GPM IMERG daily rainfall, Sentinel-1 VV/VH radar, SRTM elevation and slope, SoilGrids clay, and ESA WorldCover forest.
2. **Roads and rivers:** `python data_pipeline/fetch_osm.py` (OpenStreetMap).
3. **Landslide labels** go in `data/raw/landslides.csv` (`date,lat,lon`). Combine these sources:
   - BIPAD Portal (Government of Nepal disaster information system): landslide incidents with location and date
   - NASA Global Landslide Catalog (COOLR)
   - ICIMOD landslide inventories
   - Department of Roads and news reports of road blockages: for highway events, these are often the richest source
   - Your own mapping: compare Sentinel-2 images before and after the monsoon. Fresh scars show up as sudden NDVI loss on steep slopes.
4. **Build the dataset:** `python data_pipeline/build_dataset.py --years 2019 ... 2024`, then update `grid`, `cell_m` and the year splits in `config.yaml`. Run `train.py` → `evaluate.py` → `predict.py` as before.
5. **Rain forecast:** for real operations, feed in a 72-hour rainfall forecast, for example from the Department of Hydrology and Meteorology (DHM) or from ECMWF/GFS. Without archived forecasts, the builder uses the rain that actually fell, which makes the results optimistic. State that in your report.

The real-data scripts are written against the documented APIs but have **not been run** in this environment, because there was no Earth Engine account and no internet access to those services. Expect to fix small details, such as band names or file paths, on the first run.

## Daily operation
Run the following each morning with cron or GitHub Actions. Expect IMERG Early rainfall about 4 hours after real time.
1. Download yesterday's rain and the latest Sentinel-1 image.
2. Run `python src/predict.py --send` (set `alerts.provider` to `sparrow` or `twilio` and put the API keys in environment variables).

Only HIGH and VERY HIGH segments trigger an SMS. MODERATE shows on the map only, to avoid alert fatigue. Subscribers in `subscribers.csv` can pick which segments they want.

## Project structure
```
config.yaml               region, grid, training and alert settings
src/synthetic.py          physics-based simulated corridor
src/dataset.py            normalisation, patch sampling, labels (landslide in next 72 h)
src/model.py              ConvLSTM + static encoder, focal loss
src/train.py              training, early model selection, alert thresholds
src/evaluate.py           4 baselines + ceiling, metrics, chart
src/predict.py            risk map (PNG + interactive HTML), road segments, alerts
src/alerts.py             Nepali/English SMS, Sparrow SMS / Twilio / dry-run
data_pipeline/            Earth Engine export, OSM roads, real dataset builder
```

## Ideas to extend (good for a thesis)
- Add **InSAR ground deformation** from Sentinel-1 (slow slope movement before a failure)
- Replace ConvLSTM with a **U-Net + temporal attention** or a Transformer, and compare against the same baselines
- **Calibrated probabilities** (Platt or isotonic scaling) so "0.4" really means 40%
- **Explainability:** show which inputs (rain or slope) drove each alert, so road crews trust it
- Work with the **Department of Roads and Nepal Police** on real alert thresholds and message wording
# nepal-landslide-forecast
