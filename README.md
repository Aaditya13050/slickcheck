# Slick Check — SIH26143

Detecting oil spills in Sentinel-1 SAR imagery and identifying the ship
responsible, by bridging the slick to historical AIS with drift physics.

See [CLAUDE.md](CLAUDE.md) for the locked design, dataset notes, and the
non-negotiable rules. Current stage: **the detector only**.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
git clone https://github.com/yi-jie-yang/dataset_DARTIS_2019 external/dataset_DARTIS_2019
```

Then download DARTIS_2019 from https://doi.pangaea.de/10.1594/PANGAEA.980773
into `data/raw/` (read-only once written).

## Build order

1. Download data, sort it, view labelled patches by eye
2. Split by scene and date, prove no leak
3. Convert to YOLO format
4. Train smallest baseline, get a number
5. Score with the authors' `calculate_perform.py`, compare to published baseline
6. Improve
