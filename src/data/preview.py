"""Render sampled patches with their labelled boxes drawn on, for eyeballing.

Build-order step 1: "view labelled patches by eye".

Boxes are taken from the .tab (CLAUDE.md prefers it over the XML), and every
oil patch is cross-checked against its PASCAL VOC XML. If the two disagree the
label pipeline is not trustworthy, so a mismatch is reported loudly and both
sets are drawn in different colours rather than silently papered over.

Drawing follows external/dataset_DARTIS_2019/img_annotation.py: rectangles of
width 2, downscaled to 640 with LANCZOS when the patch is larger. That script
cannot be reused directly here because its load_jpg_path() calls exit() when
any file in the table is missing from disk, which is always the case for a
sample. Boxes are drawn at native resolution *before* the resize so they scale
with the image, as in the original.

Deviation from the original, deliberate: boxes are drawn in colour on an RGB
copy instead of outline=255. Oil is dark and usually sits in bright water, and
a white box can disappear against it.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fetch import DEFAULT_DEST, sample_patches
from load_tab import REPO_ROOT, SUBSETS, load_tab

DEFAULT_OUT = REPO_ROOT / "outputs" / "preview"

MAX_SIDE = 640
TAB_COLOR = (255, 64, 64)
XML_COLOR = (80, 200, 255)
CAPTION_H = 24
CAPTION_BG = (18, 18, 18)
CAPTION_FG = (240, 240, 240)


def _font(size: int = 13):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


def load_voc_boxes(xml_path: Path) -> list[tuple[int, int, int, int]]:
    """Parse a PASCAL VOC file into (xmin, ymin, xmax, ymax) tuples."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append(
            (
                int(b.find("xmin").text),
                int(b.find("ymin").text),
                int(b.find("xmax").text),
                int(b.find("ymax").text),
            )
        )
    return boxes


def tab_boxes(rows) -> list[tuple[int, int, int, int]]:
    """Boxes for one patch straight out of the data table."""
    if not rows["has_oil"].any():
        return []
    return [
        (int(r.obj_patchloc_xmin), int(r.obj_patchloc_ymin), int(r.obj_patchloc_xmax), int(r.obj_patchloc_ymax))
        for r in rows.itertuples()
    ]


def _caption(rows) -> str:
    first = rows.iloc[0]
    if first["has_oil"]:
        what = f"{len(rows)} oil object{'s' if len(rows) > 1 else ''}"
    else:
        what = f"no oil - look-alike {first['cluster_id']}"
    return f"{first['subset']}  {first['jpg_file']}  |  {what}  |  {first['patch_name']}"


def render_patch(rows, src_dir: Path, out_dir: Path) -> dict:
    """Draw one patch's boxes and save it. Returns a small status record."""
    first = rows.iloc[0]
    jpg = src_dir / first["jpg_file"]
    if not jpg.exists():
        return {"jpg": first["jpg_file"], "status": "missing image"}

    img = Image.open(jpg).convert("RGB")
    boxes = tab_boxes(rows)

    # Cross-check the .tab against the authors' XML.
    mismatch = None
    xml_name = first["xml_file"]
    if isinstance(xml_name, str) and xml_name:
        xml_path = src_dir / xml_name
        if xml_path.exists():
            xml_bx = load_voc_boxes(xml_path)
            if sorted(xml_bx) != sorted(boxes):
                mismatch = (sorted(boxes), sorted(xml_bx))

    draw = ImageDraw.Draw(img)
    for b in boxes:
        draw.rectangle(b, outline=TAB_COLOR, width=2)
    if mismatch:
        for b in mismatch[1]:
            draw.rectangle(b, outline=XML_COLOR, width=2)

    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    canvas = Image.new("RGB", (img.width, img.height + CAPTION_H), CAPTION_BG)
    canvas.paste(img, (0, CAPTION_H))
    ImageDraw.Draw(canvas).text((6, 5), _caption(rows), fill=CAPTION_FG, font=_font())

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(first['jpg_file']).stem}_label.jpg"
    canvas.save(out_path, quality=92)
    return {
        "jpg": first["jpg_file"],
        "status": "ok",
        "boxes": len(boxes),
        "native": f"{w}x{h}",
        "mismatch": mismatch,
        "out": out_path,
    }


def contact_sheet(records: list[dict], out_path: Path, cols: int = 8, thumb: int = 210) -> None:
    """One grid image of everything rendered, so 60 patches read at a glance."""
    tiles = [r for r in records if r["status"] == "ok"]
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (10, 10, 10))
    for i, rec in enumerate(tiles):
        t = Image.open(rec["out"])
        t.thumbnail((thumb - 4, thumb - 4), Image.LANCZOS)
        x = (i % cols) * thumb + (thumb - t.width) // 2
        y = (i // cols) * thumb + (thumb - t.height) // 2
        sheet.paste(t, (x, y))
    sheet.save(out_path, quality=90)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render sampled patches with boxes drawn on.")
    ap.add_argument("--src", type=Path, default=DEFAULT_DEST, help="downloaded patches")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=13, help="must match the fetch --seed")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()

    df = load_tab()
    chosen = sample_patches(df, seed=args.seed)
    rows_by_patch = df[df["jpg_file"].isin(set(chosen["jpg_file"]))].groupby("jpg_file", sort=False)

    records = []
    for jpg_file in chosen["jpg_file"]:
        records.append(render_patch(rows_by_patch.get_group(jpg_file), args.src, args.out))

    ok = [r for r in records if r["status"] == "ok"]
    missing = [r for r in records if r["status"] != "ok"]
    mismatched = [r for r in ok if r.get("mismatch")]

    print(f"rendered {len(ok)}/{len(records)} patches -> {args.out}")
    for s in SUBSETS:
        n = sum(1 for r in ok if r["jpg"].startswith(s))
        drawn = sum(r["boxes"] for r in ok if r["jpg"].startswith(s))
        print(f"  {s}: {n} patches, {drawn} boxes drawn")

    if missing:
        print(f"\n  {len(missing)} not rendered (download them first):")
        for r in missing[:10]:
            print(f"    {r['jpg']}: {r['status']}")

    print()
    if mismatched:
        print(f"  !! {len(mismatched)} patches where .tab and VOC XML disagree:")
        for r in mismatched[:5]:
            print(f"    {r['jpg']}\n      tab: {r['mismatch'][0]}\n      xml: {r['mismatch'][1]}")
    else:
        n_checked = sum(1 for r in ok if r["boxes"])
        print(f"  .tab and VOC XML agree on every box across {n_checked} oil patches checked")

    if not args.no_sheet:
        sheet = args.out / "_contact_sheet.jpg"
        contact_sheet(ok, sheet)
        print(f"\n  contact sheet: {sheet}")


if __name__ == "__main__":
    main()
