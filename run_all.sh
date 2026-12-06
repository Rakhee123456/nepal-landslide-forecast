#!/usr/bin/env bash
# End-to-end demo on simulated data (about 10 minutes on a laptop CPU)
set -e
mkdir -p data outputs
python src/synthetic.py      # 1. simulated corridor: terrain, 5 monsoons, landslides
python src/train.py          # 2. train the ConvLSTM
python src/evaluate.py       # 3. compare with baselines on the held-out season
python src/predict.py        # 4. risk map + road segments + SMS (dry run)
