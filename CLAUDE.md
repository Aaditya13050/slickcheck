# Slick Check — SIH26143

## The problem
Ships illegally discharge oily waste at sea. Radar satellites (Sentinel-1) can
see the resulting slicks because oil smooths the water and smooth water appears
dark to radar. AIS transponders record every ship's position continuously. Nobody
joins the two records. We do, using drift physics as the bridge.

## Full pipeline (locked design)
Sentinel-1 SAR scene
  -> preprocessing
  -> candidate dark regions
  -> oil probability + detectability (two separate outputs)
  -> Oil / Not oil / Can't tell
  -> slick polygon + geometry
  -> release-time window (slick age)
  -> backward drift hindcast (OpenDrift, ensemble)
  -> space-time cone (hourly probability maps)
  -> candidate vessel filtering against historical AIS
  -> behaviour + AIS-gap analysis
  -> forward replay of each suspect
  -> evidence scoring (incl. dark-vessel option)
  -> ranked suspects -> dashboard + case report

Side paths: ship visible at slick head -> direct AIS match at image time.
Forward drift -> coastline landfall forecast.
Validation harness wraps the whole chain.

## Current stage: the detector only
Everything downstream is out of scope until the detector works.

## Dataset: DARTIS_2019
- Source: https://doi.pangaea.de/10.1594/PANGAEA.980773 (CC-BY)
- Paper: https://essd.copernicus.org/articles/17/6807/2025/
- Authors' code: https://github.com/yi-jie-yang/dataset_DARTIS_2019
  Clone into external/ unmodified.
- Sentinel-1 VV, Eastern Mediterranean, 2019
- 1,365 oil patches containing 3,225 oil objects
- 2,290 no-oil patches (look-alikes: algal blooms, rain cells, low wind,
  natural films), pre-clustered into groups c0, c1, ...
- Subsets: ow (oil/water), oc (oil/coast), nw (no-oil/water), nc (no-oil/coast)
- Patches are 8-bit JPG. Labels are PASCAL VOC XML bounding boxes
  (xmin/ymin/xmax/ymax). Box coordinates are ALSO in the .tab as
  obj_patchloc_xmin etc — prefer the .tab, it's easier to parse.
- patch_name encodes acquisition: S1_YYYYMMDD_HHMMSS_HHMMSS_VV_i
- Each patch carries a Sentinel_ID and corner lat/lon, so the original
  calibrated product and ERA5 wind are both recoverable later.

## Why detection, not segmentation
The dataset has bounding boxes, no pixel masks. A U-Net cannot be trained on it.
So stage 1 is a YOLO-style detector, and the slick polygon is extracted by
classical segmentation inside each detected box (adaptive threshold + region
growing). That split is fine: the hard problem is oil vs look-alike, which the
detector solves. Finding a dark blob's edge inside a trusted box is easy.

## Tiling is shared between training prep and inference
74 patches are larger than 640 px, up to 4964x4964. Letterboxing those to the
network's 640 input would shrink a median 36 px slick below 5 px, so they are
tiled into 640x640 windows with 20% overlap and the boxes remapped to window
coordinates.

The same thing happens at inference: a full Sentinel-1 scene is tiled at 640
with overlap, each window is run through the detector, and the detections are
mapped back to scene coordinates. It is one operation, so it is one
implementation — src/detect/tile.py serves both. Do not write a second tiler
for inference; if the window geometry ever diverges between training and
inference, the detector is being evaluated on a distribution it was not
trained on.

## Non-negotiable rules

1. SPLIT BY ACQUISITION PASS, ORDERED BY DATE. Never split randomly at patch
   level. Many patches come from the same Sentinel-1 scene — same water, same
   day, same weather. A random split puts near-identical patches in train and
   test and inflates every metric invisibly. Train on earlier passes, test on
   later.

   THE ATOMIC UNIT IS THE ACQUISITION PASS, NOT THE .SAFE PRODUCT. One pass is
   sliced into several adjacent product frames: distinct Sentinel_IDs, but the
   same water at the same instant under the same weather. Grouping by product
   alone leaves frames of one pass either side of a boundary while every
   per-product check still passes. Group by connected components over products,
   with edges from (a) any patch referencing two products and (b) any two
   products sharing a start_time.

   tests/test_split.py must assert that neither a Sentinel_ID nor a start_time
   appears in two splits.

2. NO-OIL PATCHES GET EMPTY LABEL FILES. An empty .txt means "nothing here",
   which is what teaches the detector not to fire on look-alikes. Do not skip
   these images — they are 63% of the dataset and the half that teaches
   restraint.

3. data/raw is read-only. Download once, never modify. Everything derived
   goes to data/yolo and must be rebuildable by deleting and re-running.

4. Never commit data/, runs/ or outputs/.

5. The test split stays sealed until the detector is final. Tuning against it
   turns it into training data.

## Metrics
Do NOT report pixel IoU or mAP alone. The authors published a baseline detector
scored by their own external/dataset_DARTIS_2019/calculate_perform.py, which
matches detections to human boxes by IoU and returns TP/FP/FN. Use that script
unmodified so our numbers are directly comparable to a peer-reviewed result.

Headline numbers:
- precision and recall on the held-out Mediterranean test split
- false alarms per scene on the no-oil set, broken down by look-alike cluster
- the same, later, on a hand-labelled Kerala test set

## Domain shift
Training data is 2019 Mediterranean. Deployment target is the Kerala coast
(chosen because the MSC Elsa 3 wreck, May 2025, gives a real validation case
with a publicly known source). Different water, different look-alikes, monsoon.
The segmentation/detection model transfers because the physics is universal.
The oil-vs-look-alike stage is region-specific and gets retrained per sea.
data/india/ holds the hand-labelled Kerala set and must never enter training.

## Later stages (context, not current work)
- Oil probability and detectability are separate outputs. Detectability is
  computed from physics (noise floor, local contrast, incidence angle), not
  learned — there are no ground-truth labels for "could we have seen oil here".
- Wind is a feature, never a hard filter. Low wind doesn't mean no oil; it
  means we couldn't have seen it. Measure wind in a ring AROUND a candidate,
  never inside it, since oil suppresses the backscatter wind is derived from.

## Folder structure
slick-check/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .gitignore
├── configs/            dataset.yaml, train_baseline.yaml
├── data/               GITIGNORED
│   ├── raw/            DARTIS_2019.tab, patches/
│   ├── yolo/           images/{train,val,test}, labels/{train,val,test}, data.yaml
│   └── india/          scenes/, labels/   (hand-labelled, never trained on)
├── src/
│   ├── data/           fetch.py, load_tab.py, preview.py, split.py, to_yolo.py
│   ├── detect/         train.py, predict.py, tile.py
│   ├── classify/       features.py, model.py
│   ├── observe/        detectability.py
│   ├── geometry/       polygon.py
│   └── eval/           score.py, report.py
├── external/           dataset_DARTIS_2019/  (cloned, unmodified)
├── notebooks/          01_inspect_dataset.ipynb, 02_check_split.ipynb
├── runs/               GITIGNORED
├── outputs/            GITIGNORED
└── tests/              test_split.py

## Build order
1. Download data, sort it, view labelled patches by eye
2. Split by scene and date, prove no leak
3. Convert to YOLO format
4. Train smallest baseline, get a number
5. Score with their script, compare to published baseline
6. Improve
