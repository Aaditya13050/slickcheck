"""Run the detector over a split and emit detections in the authors' JSON format.

Tiles are mapped back to PARENT-patch coordinates before anything is scored.
external/dataset_DARTIS_2019/calculate_perform.py matches detections against the
.tab, whose boxes are parent-patch pixels and whose patch_width/patch_height are
the parent's. It knows nothing about our 640 px windows. So a detection found in
a window is translated by that window's origin, de-duplicated across the 20%
overlap with NMS, and only then normalised by the PARENT dimensions.

Detections are written at a deliberately low confidence floor (default 0.01) and
every score is kept, so the confidence sweep can be run afterwards by filtering
this file rather than re-running the model. calculate_perform.py applies its own
threshold (thres_score) on top.

Filename format is dictated by their loader, which does:
    filename.split("/")[-4] == "no_oil"   -> decides oil vs no-oil
    filename.split("/")[-1].split(".")[0] -> must equal patch_name
so paths are emitted as
    dataset/oil/<water|coast>/<patch_name>.jpg
    dataset/no_oil/<water|coast>/c<NN>/<patch_name>.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torchvision.ops import nms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
from load_tab import load_tab  # noqa: E402

DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "detect" / "baseline" / "weights" / "best.pt"
DEFAULT_ROOT = REPO_ROOT / "data" / "yolo"
DEFAULT_TILES = REPO_ROOT / "data" / "yolo" / "tiles.csv"
DEFAULT_SPLIT = REPO_ROOT / "data" / "yolo" / "split.csv"
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval"

SUBSET_DIR = {"ow": ("oil", "water"), "oc": ("oil", "coast"),
              "nw": ("no_oil", "water"), "nc": ("no_oil", "coast")}


def tile_index(tiles_csv: Path) -> dict[str, tuple[str, int, int]]:
    """tile filename -> (parent jpg_file, x0, y0). Empty if no tiles exist."""
    if not tiles_csv.exists():
        return {}
    t = pd.read_csv(tiles_csv)
    return {r.tile_file: (r.parent_jpg_file, int(r.x0), int(r.y0)) for r in t.itertuples()}


def predict_split(weights: Path, root: Path, split: str, conf: float, iou: float, imgsz: int):
    from ultralytics import YOLO

    images = sorted((root / "images" / split).glob("*.jpg"))
    model = YOLO(str(weights))
    out = {}
    for i in range(0, len(images), 64):
        chunk = [str(p) for p in images[i : i + 64]]
        for path, res in zip(chunk, model.predict(chunk, conf=conf, iou=iou, imgsz=imgsz, verbose=False)):
            b = res.boxes
            out[Path(path).name] = (
                b.xyxy.cpu().numpy().tolist(),
                b.conf.cpu().numpy().tolist(),
            )
    return out


def to_parent_space(per_image: dict, tiles: dict, nms_iou: float = 0.5) -> dict:
    """Translate window detections into parent coords and merge across overlaps."""
    grouped: dict[str, list] = {}
    for name, (boxes, scores) in per_image.items():
        parent, x0, y0 = tiles.get(name, (name, 0, 0))
        for (a, b, c, d), s in zip(boxes, scores):
            grouped.setdefault(parent, []).append([a + x0, b + y0, c + x0, d + y0, s])

    merged = {}
    for parent, rows in grouped.items():
        t = torch.tensor(rows, dtype=torch.float32)
        keep = nms(t[:, :4], t[:, 4], nms_iou)
        merged[parent] = t[keep].tolist()
    return merged


def to_authors_json(merged: dict, patches: pd.DataFrame, test_files: set, out_path: Path) -> int:
    meta = patches.set_index("jpg_file")
    records, n_det = [], 0
    for frame_id, jpg_file in enumerate(sorted(test_files), start=1):
        row = meta.loc[jpg_file]
        top, side = SUBSET_DIR[row["subset"]]
        if top == "no_oil":
            fname = f"dataset/{top}/{side}/c{int(row['cluster']):02d}/{row['patch_name']}.jpg"
        else:
            fname = f"dataset/{top}/{side}/{row['patch_name']}.jpg"

        w, h = float(row["patch_width"]), float(row["patch_height"])
        objs = []
        for x1, y1, x2, y2, score in merged.get(jpg_file, []):
            objs.append({
                "class_id": 0, "name": "oil",
                "relative_coordinates": {
                    "center_x": ((x1 + x2) / 2) / w, "center_y": ((y1 + y2) / 2) / h,
                    "width": (x2 - x1) / w, "height": (y2 - y1) / h,
                },
                "confidence": float(score),
            })
        n_det += len(objs)
        records.append({"frame_id": frame_id, "filename": fname, "objects": objs})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=1), encoding="utf-8")
    return n_det


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict a split and emit the authors' JSON.")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.01, help="floor; sweep filters later")
    ap.add_argument("--iou", type=float, default=0.7, help="within-image NMS (ultralytics)")
    ap.add_argument("--nms-iou", type=float, default=0.5, help="cross-window NMS in parent space")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    objects = load_tab()
    patches = objects.drop_duplicates("jpg_file")
    assign = pd.read_csv(DEFAULT_SPLIT)
    test_files = set(assign.loc[assign.split == args.split, "jpg_file"])

    tiles = tile_index(DEFAULT_TILES)
    print(f"images in {args.split}: {len(list((args.root / 'images' / args.split).glob('*.jpg')))}"
          f"  (tiles known: {sum(1 for v in tiles.values() if v)})")

    per_image = predict_split(args.weights, args.root, args.split, args.conf, args.iou, args.imgsz)
    raw = sum(len(v[1]) for v in per_image.values())
    merged = to_parent_space(per_image, tiles, args.nms_iou)
    kept = sum(len(v) for v in merged.values())
    print(f"raw detections: {raw}   after cross-window NMS in parent space: {kept}")

    out_json = args.out / f"results_{args.split}.json"
    n = to_authors_json(merged, patches, test_files, out_json)
    print(f"wrote {n} detections over {len(test_files)} parent patches -> {out_json}")

    raw_path = args.out / f"detections_{args.split}.json"
    raw_path.write_text(json.dumps({k: v for k, v in merged.items()}), encoding="utf-8")
    print(f"parent-space detections (for sweep/plots) -> {raw_path}")


if __name__ == "__main__":
    main()
