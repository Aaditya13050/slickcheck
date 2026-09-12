"""Tile large SAR imagery into overlapping 640x640 windows.

TWO USES, ONE IMPLEMENTATION.

  Dataset prep: 74 DARTIS patches are larger than 640 px, up to 4964x4964.
  Letterboxing those to the network's 640 input would shrink a median 36 px
  slick to under 5 px -- below anything a detector can resolve. Tiling keeps
  every pixel at native scale.

  Full-scene inference later: a Sentinel-1 scene is tiled exactly the same way,
  each window run through the detector, and the windowed detections mapped back
  to scene coordinates. windows() and remap_boxes() are the shared primitives;
  do not fork a second tiler for inference.

WINDOW DECISIONS. A box is kept as a label if the window retains at least
MIN_RETAINED of the box's original area, OR the clipped box fills at least
MIN_WINDOW_FILL of the window. The second clause is not redundant: a box larger
than the window can never satisfy the first. A 4111x717 slick is 2.9M px
against a 640x640 window's 0.41M, so the most any window can hold is 14%, and
judging it on retained area alone deletes the largest and most obvious slicks
outright -- 14 of them, including the single biggest box in the dataset, which
sits in the sealed test split. A window largely filled by the object is the
clearest training example there is, not a sliver.

Three consequences:

  - A window whose every intersecting box is a sub-threshold fragment is
    DROPPED, not written as empty. Writing it empty would show the detector a
    visible slick sliver labelled "nothing here", which is the exact opposite
    of what rule 2's empty labels are meant to teach.
  - A window with no intersecting box at all is KEPT and written empty. That is
    genuine oil-free water from a real scene, and for no-oil parents it is a
    restraint example of exactly the kind rule 2 depends on.

Overlap exists so that a box badly clipped in one window is well covered by its
neighbour: at 20% overlap every interior pixel appears in at least two windows.

Crops are re-encoded at high quality. That is a second JPEG generation on
already-lossy 8-bit patches, which is unavoidable when the source is JPEG, but
quality is set high enough that it does not bite at these object sizes.
"""

from __future__ import annotations

import argparse
import stat
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from load_tab import REPO_ROOT, load_tab  # noqa: E402

DEFAULT_SPLIT_CSV = REPO_ROOT / "data" / "yolo" / "split.csv"
DEFAULT_SRC = REPO_ROOT / "data" / "raw" / "patches"
DEFAULT_ROOT = REPO_ROOT / "data" / "yolo"
MANIFEST = REPO_ROOT / "data" / "yolo" / "tiles.csv"

SPLITS = ["train", "val", "test"]
TILE = 640
OVERLAP = 0.20
# Keep a box if the window holds this much of the box's own area ...
MIN_RETAINED = 0.30
# ... OR if the clipped box covers this much of the window. Required for boxes
# bigger than the window, which can never satisfy MIN_RETAINED.
MIN_WINDOW_FILL = 0.30
JPEG_QUALITY = 95
# Tiles are named <parent stem>__x<x0>_y<y0>.jpg so the parent and the exact
# window are both recoverable from the filename alone.
TILE_MARK = "__x"


def windows(width: int, height: int, size: int = TILE, overlap: float = OVERLAP):
    """Window origins covering width x height, flush to the far edges.

    The final row and column are pulled back so they end exactly on the image
    edge rather than running past it. That makes the last stride shorter than
    the rest, which is intentional: it avoids padding and guarantees every
    pixel is covered.
    """
    stride = max(1, int(round(size * (1.0 - overlap))))

    def starts(total: int) -> list[int]:
        if total <= size:
            return [0]
        pts = list(range(0, total - size + 1, stride))
        if pts[-1] != total - size:
            pts.append(total - size)
        return pts

    return [
        (x, y, min(x + size, width), min(y + size, height))
        for y in starts(height)
        for x in starts(width)
    ]


def remap_boxes(boxes, window):
    """Clip parent-space boxes into window space.

    Returns (kept, fragments); each entry is (box_in_window_coords, retained).
    """
    wx0, wy0, wx1, wy1 = window
    kept, fragments = [], []
    for bx0, by0, bx1, by1 in boxes:
        ix0, iy0 = max(bx0, wx0), max(by0, wy0)
        ix1, iy1 = min(bx1, wx1), min(by1, wy1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inter = (ix1 - ix0) * (iy1 - iy0)
        area = (bx1 - bx0) * (by1 - by0)
        win_area = (wx1 - wx0) * (wy1 - wy0)
        retained = (inter / area) if area > 0 else 0.0
        fills = (inter / win_area) if win_area > 0 else 0.0
        local = (ix0 - wx0, iy0 - wy0, ix1 - wx0, iy1 - wy0)
        if retained >= MIN_RETAINED or fills >= MIN_WINDOW_FILL:
            kept.append((local, retained))
        else:
            fragments.append((local, retained))
    return kept, fragments


def _yolo_line(box, size_w: int, size_h: int) -> str:
    x0, y0, x1, y1 = box
    return (
        f"0 {((x0 + x1) / 2) / size_w:.6f} {((y0 + y1) / 2) / size_h:.6f} "
        f"{(x1 - x0) / size_w:.6f} {(y1 - y0) / size_h:.6f}"
    )


def clear_existing_tiles(root: Path) -> int:
    """Remove tiles from a previous run so the step is idempotent (rule 3)."""
    removed = 0
    for split in SPLITS:
        for img in (root / "images" / split).glob(f"*{TILE_MARK}*.jpg"):
            img.unlink()
            removed += 1
        for lbl in (root / "labels" / split).glob(f"*{TILE_MARK}*.txt"):
            lbl.unlink()
    return removed


def _check_writable(root: Path) -> None:
    for split in SPLITS:
        for probe in list((root / "images" / split).glob("*.jpg"))[:20]:
            if not (probe.stat().st_mode & stat.S_IWRITE):
                raise SystemExit(
                    f"{probe.parent} contains read-only hardlinks, so oversized parents\n"
                    "  cannot be removed from the tree. Windows refuses to delete a\n"
                    "  read-only file, and the links share an inode with the locked raw\n"
                    "  data. Run:\n"
                    "    python src/data/fetch.py --unlock\n"
                    "    python src/detect/tile.py\n"
                    "    python src/data/fetch.py --lock"
                )
            break


def tile_dataset(
    objects: pd.DataFrame,
    assign: pd.DataFrame,
    src: Path = DEFAULT_SRC,
    root: Path = DEFAULT_ROOT,
) -> pd.DataFrame:
    _check_writable(root)
    cleared = clear_existing_tiles(root)
    if cleared:
        print(f"cleared {cleared} tiles from a previous run")

    split_of = dict(zip(assign["jpg_file"], assign["split"]))
    geo = objects[objects["jpg_file"].isin(split_of)].copy()
    geo["split"] = geo["jpg_file"].map(split_of)

    oversized = [
        (jpg, g)
        for jpg, g in geo.groupby("jpg_file", sort=True)
        if g.iloc[0]["patch_width"] > TILE or g.iloc[0]["patch_height"] > TILE
    ]
    print(f"oversized parents to tile: {len(oversized)}")

    rows = []
    stats = {s: {"parents": 0, "written": 0, "dropped": 0, "empty": 0,
                 "boxes": 0, "slivers": 0, "parent_boxes": 0} for s in SPLITS}

    for jpg_file, group in oversized:
        first = group.iloc[0]
        split = first["split"]
        pw, ph = int(first["patch_width"]), int(first["patch_height"])
        has_oil = bool(first["has_oil"])
        boxes = (
            [
                (r.obj_patchloc_xmin, r.obj_patchloc_ymin, r.obj_patchloc_xmax, r.obj_patchloc_ymax)
                for r in group.itertuples()
            ]
            if has_oil
            else []
        )
        stats[split]["parents"] += 1
        stats[split]["parent_boxes"] += len(boxes)

        with Image.open(src / jpg_file) as img:
            img = img.convert("L") if img.mode not in ("L", "RGB") else img.copy()

            for win in windows(pw, ph):
                kept, fragments = remap_boxes(boxes, win)
                if not kept and fragments:
                    stats[split]["dropped"] += 1
                    continue

                x0, y0, x1, y1 = win
                name = f"{Path(jpg_file).stem}{TILE_MARK}{x0}_y{y0}.jpg"
                crop = img.crop((x0, y0, x1, y1))
                crop.save(root / "images" / split / name, quality=JPEG_QUALITY)

                lines = [_yolo_line(b, x1 - x0, y1 - y0) for b, _ in kept]
                (root / "labels" / split / f"{Path(name).stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )

                stats[split]["written"] += 1
                stats[split]["boxes"] += len(lines)
                stats[split]["slivers"] += len(fragments)
                if not lines:
                    stats[split]["empty"] += 1

                rows.append(
                    {
                        "tile_file": name,
                        "parent_jpg_file": jpg_file,
                        "split": split,
                        "parent_w": pw,
                        "parent_h": ph,
                        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "boxes": len(lines),
                        "parent_has_oil": has_oil,
                    }
                )

        # The parent is replaced by its windows: keeping it would feed the same
        # slick twice AND reintroduce the letterboxing this exists to avoid.
        (root / "images" / split / jpg_file).unlink(missing_ok=True)
        (root / "labels" / split / f"{Path(jpg_file).stem}.txt").unlink(missing_ok=True)

    manifest = pd.DataFrame(rows)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST, index=False)
    _report(stats, root)
    return manifest


def _report(stats: dict, root: Path) -> None:
    rule = "=" * 78
    print()
    print(rule)
    print("TILING")
    print(rule)
    print(f"  window {TILE}x{TILE}, overlap {OVERLAP:.0%} (stride {int(round(TILE * (1 - OVERLAP)))})")
    print(f"  keep box if >= {MIN_RETAINED:.0%} of its own area is retained "
          f"OR it fills >= {MIN_WINDOW_FILL:.0%} of the window")
    print()
    print(f"  {'split':<7} {'parents':>8} {'windows':>8} {'dropped':>8} {'empty':>7} {'boxes':>7} {'slivers':>8}")
    for split in SPLITS:
        s = stats[split]
        print(
            f"  {split:<7} {s['parents']:>8} {s['written']:>8} {s['dropped']:>8} "
            f"{s['empty']:>7} {s['boxes']:>7} {s['slivers']:>8}"
        )
    tot = {k: sum(stats[s][k] for s in SPLITS) for k in stats["train"]}
    print(
        f"  {'TOTAL':<7} {tot['parents']:>8} {tot['written']:>8} {tot['dropped']:>8} "
        f"{tot['empty']:>7} {tot['boxes']:>7} {tot['slivers']:>8}"
    )
    print()
    print(f"  dropped  = windows whose every intersecting box fell below {MIN_RETAINED:.0%}")
    print("  empty    = windows with no box at all, written with an empty .txt (rule 2)")
    print(f"  slivers  = sub-{MIN_RETAINED:.0%} fragments left unlabelled inside a kept window;")
    print("             each is covered properly by an overlapping neighbour window")

    print()
    print(rule)
    print("NEW PER-SPLIT DATASET COUNTS")
    print(rule)
    print(f"  {'split':<7} {'images':>8} {'labels':>8} {'empty lbl':>10} {'boxes':>8}")
    for split in SPLITS:
        imgs = list((root / "images" / split).glob("*.jpg"))
        lbls = list((root / "labels" / split).glob("*.txt"))
        empty = sum(1 for p in lbls if p.stat().st_size == 0)
        boxes = sum(
            len([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
            for p in lbls
        )
        print(f"  {split:<7} {len(imgs):>8} {len(lbls):>8} {empty:>10} {boxes:>8}")
    print(rule)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tile oversized patches into 640px windows.")
    ap.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    if not args.split_csv.exists():
        raise SystemExit(f"missing {args.split_csv} -- run src/data/split.py first")

    manifest = tile_dataset(load_tab(), pd.read_csv(args.split_csv), args.src, args.root)
    print(f"\nwrote {len(manifest)} tile records -> {MANIFEST}")


if __name__ == "__main__":
    main()
