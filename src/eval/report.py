"""Render example predictions so failures can be looked at, not just counted.

Reads the per-gt and per-detection match tables written by src/eval/score.py and
draws a sample of each outcome onto the PARENT patch:

  green  ground-truth box
  blue   detection that matched a gt (TP)
  red    detection that matched nothing (FP) -- on a no-oil image this is a
         look-alike the detector fell for, which is the failure rule 2 exists
         to suppress
  amber  ground-truth box with no detection (FN)

Parent patches run up to 4964 px, so everything is drawn at native resolution
and then downscaled for viewing; boxes scale with the image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
from load_tab import load_tab  # noqa: E402

DEFAULT_EVAL = REPO_ROOT / "outputs" / "eval"
DEFAULT_SRC = REPO_ROOT / "data" / "raw" / "patches"
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval" / "examples"

GT_COLOR = (60, 220, 90)
TP_COLOR = (70, 160, 255)
FP_COLOR = (255, 70, 70)
FN_COLOR = (255, 176, 0)
MAX_SIDE = 900
CAPTION_H = 26


def _font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def render(patch: str, gts, dets, caption: str, src: Path, out: Path) -> Path | None:
    path = src / patch
    if not path.exists():
        return None
    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img)
    scale = max(2, int(round(max(img.size) / 500)))

    for box, colour in gts:
        draw.rectangle(list(box), outline=colour, width=scale)
    for box, colour in dets:
        draw.rectangle(list(box), outline=colour, width=scale)

    w, h = img.size
    if max(w, h) > MAX_SIDE:
        f = MAX_SIDE / max(w, h)
        img = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)

    canvas = Image.new("RGB", (img.width, img.height + CAPTION_H), (18, 18, 18))
    canvas.paste(img, (0, CAPTION_H))
    ImageDraw.Draw(canvas).text((6, 6), caption, fill=(240, 240, 240), font=_font())
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{caption.split(' ')[0]}_{Path(patch).stem}.jpg"
    canvas.save(dest, quality=92)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Render TP / FN / FP examples.")
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-correct", type=int, default=10)
    ap.add_argument("--n-miss", type=int, default=5)
    ap.add_argument("--n-fa", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    gt = pd.read_csv(args.eval / f"gt_matches_{args.split}.csv")
    det = pd.read_csv(args.eval / f"det_matches_{args.split}.csv")
    meta = load_tab().drop_duplicates("jpg_file").set_index("jpg_file")
    rng = pd.Series(range(len(gt))).sample(frac=1, random_state=args.seed)  # noqa: F841

    for old in args.out.glob("*.jpg"):
        old.unlink()

    def boxes_for(patch, frame, colour_map):
        out = []
        for r in frame[frame["patch"] == patch].itertuples():
            out.append(((r.x0, r.y0, r.x1, r.y1), colour_map(r)))
        return out

    written = []

    # --- correct: patches where every gt was found, biggest first for legibility
    ok_patches = (gt.groupby("patch")
                    .agg(n=("tp", "size"), hit=("tp", "sum"), size=("size", "max"))
                    .query("n == hit").sort_values("size", ascending=False))
    for patch in list(ok_patches.index)[: args.n_correct]:
        g = boxes_for(patch, gt, lambda r: GT_COLOR)
        d = boxes_for(patch, det[det["kind"] == "TP"], lambda r: TP_COLOR)
        conf = det[(det["patch"] == patch) & (det["kind"] == "TP")]["conf"]
        cap = (f"TP {patch}  {meta.loc[patch, 'subset']}  {len(g)} gt / {len(d)} det"
               f"  conf {conf.min():.2f}-{conf.max():.2f}" if len(conf) else f"TP {patch}")
        p = render(patch, g, d, cap, args.src, args.out)
        if p:
            written.append(("correct", p))

    # --- misses: gt with no detection, largest first (these should be easiest)
    miss = gt[gt["fn"] == 1].sort_values("size", ascending=False)
    for patch in list(dict.fromkeys(miss["patch"]))[: args.n_miss]:
        g = boxes_for(patch, gt[gt["fn"] == 1], lambda r: FN_COLOR)
        found = boxes_for(patch, gt[gt["tp"] == 1], lambda r: GT_COLOR)
        d = boxes_for(patch, det[det["patch"] == patch], lambda r: TP_COLOR if r.tp else FP_COLOR)
        sizes = miss[miss["patch"] == patch]["size"]
        cap = (f"MISS {patch}  {meta.loc[patch, 'subset']}  {len(g)} missed"
               f"  longest side {sizes.max():.0f}px  ({len(d)} det on image)")
        p = render(patch, g + found, d, cap, args.src, args.out)
        if p:
            written.append(("miss", p))

    # --- false alarms: prefer no-oil images, highest confidence first
    fa = det[det["kind"] == "FP_no_oil"].sort_values("conf", ascending=False)
    if len(fa) < args.n_fa:
        fa = pd.concat([fa, det[det["kind"] == "FP_oil"].sort_values("conf", ascending=False)])
    for patch in list(dict.fromkeys(fa["patch"]))[: args.n_fa]:
        rows = fa[fa["patch"] == patch]
        d = boxes_for(patch, rows, lambda r: FP_COLOR)
        g = boxes_for(patch, gt, lambda r: GT_COLOR)
        cid = meta.loc[patch, "cluster_id"]
        kind = rows.iloc[0]["kind"]
        cap = (f"FA {patch}  {meta.loc[patch, 'subset']}"
               f"{'  ' + str(cid) if isinstance(cid, str) else ''}"
               f"  {len(rows)} false det  conf {rows['conf'].max():.2f}  [{kind}]")
        p = render(patch, g, d, cap, args.src, args.out)
        if p:
            written.append(("false alarm", p))

    print(f"wrote {len(written)} examples -> {args.out}")
    for kind in ("correct", "miss", "false alarm"):
        sel = [p for k, p in written if k == kind]
        print(f"  {kind:<12} {len(sel)}")
        for p in sel:
            print(f"      {p.name}")
    print("\nlegend: green=ground truth, blue=matched detection,"
          " red=false detection, amber=missed ground truth")


if __name__ == "__main__":
    main()
