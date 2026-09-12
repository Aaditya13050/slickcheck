"""Baseline detector training for Slick Check.

By default this script does NOT train. It inspects:

  1. the fully resolved config, ours merged over ultralytics' defaults;
  2. the dataloader, to prove ultralytics is really feeding the empty-label
     background images rather than silently dropping them -- rule 2 says the
     2,734 empty .txt files are 61% of the dataset and the half that teaches
     restraint, so a loader that skips them would quietly gut the whole design;
  3. what the augmentation actually produces, written to outputs/ as images.

Training runs only with --train. Nothing here starts a run by accident.

Augmented samples are rendered here rather than via ultralytics' own
plot_images() because that helper's signature moves between releases, and a
pre-flight check that breaks on upgrade is worse than no check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "train_baseline.yaml"
DEFAULT_OUT = REPO_ROOT / "outputs" / "augmented"
SPLITS = ["train", "val", "test"]

# Paths in the yaml are written relative to configs/; make them absolute so the
# script works from any working directory.
PATH_KEYS = ("data", "project")


def load_overrides(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in PATH_KEYS:
        if key in raw and not Path(raw[key]).is_absolute():
            raw[key] = str((path.parent / raw[key]).resolve())
    return raw


def resolve_config(overrides: dict):
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG

    return get_cfg(DEFAULT_CFG, overrides)


def print_config(cfg, overrides: dict) -> None:
    print("=" * 78)
    print("RESOLVED CONFIG (ours merged over ultralytics defaults)")
    print("=" * 78)
    data = vars(cfg) if hasattr(cfg, "__dict__") else dict(cfg)
    for key in sorted(data):
        value = data[key]
        if value is None and key not in overrides:
            continue
        mark = " <-- ours" if key in overrides else ""
        print(f"  {key:<20} {value!r}{mark}")
    print(f"\n  {len(overrides)} keys set by configs/train_baseline.yaml")


def expected_counts(root: Path) -> dict:
    """Ground truth straight off disk, independent of anything ultralytics says.

    Boxes are counted UNIQUE per file. The published .tab annotates 23 objects
    twice: byte-identical corners under two different object tags. ow-0079 is
    the clearest case -- its tags 03/07, 04/08 and 06/09 are the same three
    boxes repeated. Tiling can then replicate such a pair into more than one
    overlapping window, so the dataset carries 25 duplicate rows in total.

    Ultralytics drops exact duplicate rows when it scans labels, which is
    right -- training on one object twice would double-count its loss. So
    comparing raw line counts against the loader reports a mismatch that is
    not one. Compare unique boxes, and surface the duplicate count separately.
    """
    out = {}
    for split in SPLITS:
        labels = list((root / "labels" / split).glob("*.txt"))
        empty = sum(1 for p in labels if p.stat().st_size == 0)
        boxes = dupes = 0
        for path in labels:
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            unique = set(lines)
            boxes += len(unique)
            dupes += len(lines) - len(unique)
        images = len(list((root / "images" / split).glob("*.jpg")))
        out[split] = {
            "images": images, "labels": len(labels), "empty": empty,
            "boxes": boxes, "dupes": dupes,
        }
    return out


def build_dataset(cfg, split: str, batch: int):
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(cfg.data)
    key = {"train": "train", "val": "val", "test": "test"}[split]
    if key not in data or data[key] is None:
        raise KeyError(f"data.yaml has no '{key}' entry")
    # mode='train' so the training augmentation pipeline is what we inspect.
    return build_yolo_dataset(cfg, data[key], batch, data, mode="train", rect=False, stride=32)


def check_dataloader(cfg, root: Path, batch: int) -> bool:
    print()
    print("=" * 78)
    print("DATALOADER vs ON-DISK COUNTS")
    print("=" * 78)
    expected = expected_counts(root)
    ok = True
    print(f"  {'split':<7} {'disk imgs':>10} {'loader len':>11} {'disk bg':>9} {'loader bg':>10} "
          f"{'uniq box':>9} {'loader box':>11} {'dup':>5}")
    for split in SPLITS:
        exp = expected[split]
        try:
            dataset = build_dataset(cfg, split, batch)
        except Exception as exc:  # noqa: BLE001
            print(f"  {split:<7} build failed: {type(exc).__name__}: {exc}")
            ok = False
            continue
        n = len(dataset)
        backgrounds = sum(1 for lb in dataset.labels if len(lb["cls"]) == 0)
        boxes = sum(len(lb["cls"]) for lb in dataset.labels)
        match = n == exp["images"] and backgrounds == exp["empty"] and boxes == exp["boxes"]
        ok &= match
        print(
            f"  {split:<7} {exp['images']:>10} {n:>11} {exp['empty']:>9} {backgrounds:>10} "
            f"{exp['boxes']:>9} {boxes:>11} {exp['dupes']:>5}  {'OK' if match else 'MISMATCH'}"
        )

    print()
    print("  'bg'  = background images: an empty .txt meaning 'nothing here' (rule 2).")
    print("  'dup' = exact duplicate rows the .tab publishes and ultralytics drops;")
    print("          counted out of 'uniq box' so they are not read as a mismatch.")
    if ok:
        print("  -> PASS: ultralytics feeds every background image; none are dropped.")
    else:
        print("  -> FAIL: loader disagrees with disk. Do not train until resolved.")
    return ok


def dump_augmented(cfg, out_dir: Path, n_samples: int = 12, seed: int = 0) -> Path:
    """Save augmented TRAINING samples exactly as the model will receive them."""
    print()
    print("=" * 78)
    print(f"AUGMENTED SAMPLES -> {out_dir}")
    print("=" * 78)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    dataset = build_dataset(cfg, "train", batch=n_samples)
    rng = np.random.default_rng(seed)
    # Bias toward samples that have boxes, or most tiles shown would be empty
    # water and the augmentation would be impossible to judge.
    with_boxes = [i for i, lb in enumerate(dataset.labels) if len(lb["cls"])]
    without = [i for i, lb in enumerate(dataset.labels) if not len(lb["cls"])]
    picks = list(rng.choice(with_boxes, min(n_samples - 3, len(with_boxes)), replace=False))
    picks += list(rng.choice(without, min(3, len(without)), replace=False))

    written = []
    for idx in picks:
        sample = dataset[int(idx)]
        img = sample["img"]
        arr = img.permute(1, 2, 0).numpy() if hasattr(img, "permute") else np.asarray(img)
        arr = np.ascontiguousarray(arr[..., ::-1])  # ultralytics hands back BGR
        canvas = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        h, w = canvas.height, canvas.width
        for cx, cy, bw, bh in np.asarray(sample["bboxes"], dtype=float):
            draw.rectangle(
                [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                outline=(255, 64, 64),
                width=2,
            )
        name = Path(str(sample["im_file"])).stem
        path = out_dir / f"aug_{name}_{len(np.asarray(sample['bboxes']))}box.jpg"
        canvas.save(path, quality=92)
        written.append(path)

    print(f"  wrote {len(written)} samples ({len(picks) - 3} with boxes, 3 background)")
    for p in written[:6]:
        print(f"    {p.name}")
    if len(written) > 6:
        print(f"    ... and {len(written) - 6} more")
    return out_dir


def report_batch_size(cfg) -> None:
    """What batch=-1 actually settles on, and whether the GPU is really used."""
    import torch

    print()
    print("=" * 78)
    print("DEVICE AND BATCH SIZE")
    print("=" * 78)
    available = torch.cuda.is_available()
    print(f"  torch {torch.__version__}  cuda_build={torch.version.cuda}  available={available}")
    if not available:
        print("  !! CUDA NOT AVAILABLE -- training would silently fall back to CPU.")
        print("     Do not start a run in this state.")
        return
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU: {props.name}  {props.total_memory / 1024**3:.2f} GiB  sm_{props.major}{props.minor}")

    if cfg.batch != -1:
        print(f"  batch fixed at {cfg.batch} by config")
        return
    try:
        from ultralytics import YOLO
        from ultralytics.utils.autobatch import check_train_batch_size

        model = YOLO(cfg.model).model.to("cuda")
        resolved = check_train_batch_size(model, imgsz=cfg.imgsz, amp=cfg.amp)
        print(f"  batch=-1 autobatch settled on: {resolved}")
    except Exception as exc:  # noqa: BLE001
        print(f"  autobatch probe failed ({type(exc).__name__}: {exc})")
        print("  fall back to batch: 16, drop to 8 on OOM")


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect (default) or run baseline training.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "yolo")
    ap.add_argument("--probe-batch", type=int, default=16, help="batch used for loader inspection")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--train", action="store_true", help="actually start training")
    args = ap.parse_args()

    overrides = load_overrides(args.config)
    cfg = resolve_config(overrides)

    print_config(cfg, overrides)
    report_batch_size(cfg)
    loader_ok = check_dataloader(cfg, args.root, args.probe_batch)
    dump_augmented(cfg, args.out, n_samples=args.samples)

    if not args.train:
        print("\n" + "=" * 78)
        print("NOT TRAINING. Re-run with --train to start.")
        print("=" * 78)
        return

    if not loader_ok:
        raise SystemExit("dataloader check failed -- refusing to train")

    from ultralytics import YOLO

    YOLO(overrides["model"]).train(**{k: v for k, v in overrides.items() if k != "model"})


if __name__ == "__main__":
    sys.exit(main())
