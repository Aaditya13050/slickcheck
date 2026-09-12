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

## Inference preprocessing must match DARTIS
Real-scene inference means nothing unless our preprocessing reproduces what the
training patches went through. From ESSD 2025 Sect. 2.1, exactly:

  Sentinel-1 Level-1 GRD, IW mode, VV polarisation ONLY. VH was excluded
  because cross-polarised backscatter is noise-dominated.
    1. border noise removal
    2. thermal noise removal
    3. radiometric calibration to sigma0
    4. slice assembly, then multi-look with a factor of 2
    5. sigma0 expressed in decibels
    (steps 1-5 via the SNAP 8 Graph Processing Framework)
    6. normalise to 0-255 with a sigmoid
         I_N = 255 / (1 + exp(-(I - beta) / alpha))
       beta = median of the preprocessed scene
       alpha = 3 * standard deviation of the preprocessed scene
    7. save as 8-bit JPG

THERE IS NO SPECKLE FILTER. Multi-look x2 is the only speckle reduction in the
whole chain. Adding a Lee or refined-Lee filter would be a mismatch, not an
upgrade.

THERE IS NO TERRAIN CORRECTION. Patches are in range-azimuth (radar) geometry,
not map-projected. This rules out Google Earth Engine COPERNICUS/S1_GRD as a
faithful source: it is terrain-corrected and reprojected to EPSG:4326. Use
Level-1 GRD from the Copernicus Data Space Ecosystem instead.

Note the published baseline in Sect. 5.1 was NOT trained on this normalisation
-- the paper says those detectors used a different one from GDAL, and that
normalisation may not explain their weak numbers. Match the sigmoid because it
is what OUR training patches used, not because it is what they used.

Useful property: the sigmoid uses the scene's own median and standard
deviation. A constant dB offset moves the data and beta together and leaves
sigma unchanged, so the normalised output is invariant to any GLOBAL
calibration constant. Only the range-dependent part of the calibration LUT
changes the result, which bounds how much an approximate calibration can hurt.

Caveat to carry into every real-scene result: beta and alpha are whole-scene
statistics. A scene with a large land fraction has its median and sigma pulled
by land, which the mostly-open-sea DARTIS scenes did not suffer from. Kerala
scenes with coastline are affected and their normalisation will differ from the
training distribution for that reason alone.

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

## Operating threshold
Confidence 0.20, IoU 0.50. Chosen on VALIDATION, never on test.

Selection rule: take the highest-recall point whose false-alarm images stay
under about 5% of the no-oil images. Recall is weighted above precision because
the costs are not symmetric. A false alarm costs an analyst one look at a patch.
A missed slick is a discharge that is never attributed and a ship that is never
accused. Restraint still has to hold, which is exactly what the 5% cap enforces
-- without it the rule degenerates to "set the threshold to zero".

Validation sweep, 329 no-oil parent images, budget 16.4 images:
  conf 0.15  R 0.670  P 0.561  21 FA images = 6.38%  -> REJECTED, over budget
  conf 0.20  R 0.631  P 0.610  13 FA images = 3.95%  -> CHOSEN
  conf 0.25  R 0.603  P 0.657  13 FA images = 3.95%  -> same cost, less recall
Above 0.25 recall falls away steadily to buy precision the task does not need.

Test at conf 0.20. Reported ONCE, never tuned against (rule 5):
  precision 0.624   95% CI [0.572, 0.674]
  recall    0.670   95% CI [0.616, 0.720]
  F1        0.646
  false-alarm images 15 / 399 = 3.76%
  TP 211 (detn) / 207 (gt), FP 127, FN 102, over 309 ground-truth objects

The threshold transferred cleanly rather than overfitting the validation split:
val recall 0.631 -> test 0.670, val false alarms 3.95% -> test 3.76%. Both move
in the right direction, which is what a threshold chosen on held-out data should
do. Nothing was re-tuned after the test split was opened, and nothing may be.
Any future threshold change is selected on val; test is re-reported only when
the detector itself changes.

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
