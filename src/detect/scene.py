"""Run the detector over a full Sentinel-1 GRD scene.

Preprocessing follows ESSD 2025 Sect. 2.1 as closely as Python allows, because
a detector evaluated on a different distribution than it trained on tells you
nothing. See CLAUDE.md "Inference preprocessing must match DARTIS".

EXACT here:
  - VV only, Level-1 GRD, radar geometry (no terrain correction), as DARTIS
  - thermal noise removal from the product's own noiseRangeLut
  - radiometric calibration from the product's own sigmaNought LUT
  - multi-look factor 2 (2x2 block mean)
  - sigma0 in dB, then the sigmoid with beta = median, alpha = 3 * sigma

APPROXIMATED, and carried as caveats:
  - BORDER NOISE REMOVAL. SNAP has a dedicated algorithm; we mask zero-fill DN.
  - the noise azimuth vector is ignored; only the range LUT is applied.

DELIBERATE DEVIATIONS, both learned from a first run that produced 363
detections on a control scene of which almost none were real:

  1. beta and alpha are computed over SEA PIXELS ONLY, not the whole scene.
     DARTIS scenes were largely open sea, so their whole-scene statistics were
     effectively sea statistics. A scene containing a coastline is different:
     land at about -5 dB against sea at about -25 dB inflates sigma, and since
     alpha = 3*sigma the sigmoid widens and crushes the very slick-to-sea
     contrast the detector depends on. Measuring over sea is therefore CLOSER
     to what the training patches saw, not further from it.

  2. Invalid pixels (zero-fill border, land) are filled with mid-grey, the
     sigmoid's own midpoint, rather than left at zero. A black zero-fill block
     beside textured sea is a large smooth dark region with a hard edge, which
     is exactly the oil signature -- the first run's highest-confidence
     detection in the whole scene, at 0.93, was the border itself.

  3. Windows below MIN_SEA_FRACTION usable sea are never shown to the model.
     The paper makes the same recommendation for operational systems: land
     masks "avoid false positives in the land areas". Land is masked with the
     global land mask the paper itself cites (Karin, 2020), geolocated from the
     product's GCPs.

Tiling reuses src/detect/tile.py. That is load-bearing: if window geometry here
diverged from the geometry that built the training tiles, the detector would be
run on a distribution it never saw.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile import TILE, windows  # noqa: E402

DEFAULT_SCENES = REPO_ROOT / "data" / "raw" / "scenes"
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "detect" / "baseline" / "weights" / "best.pt"
DEFAULT_OUT = REPO_ROOT / "outputs" / "real_scenes"

BLOCK_ROWS = 2048          # must stay even for the 2x2 multi-look
MULTILOOK = 2
GEO_STEP = 64              # land mask sampled every 64 multilooked px (~1.3 km)
MIN_SEA_FRACTION = 0.50    # windows with less usable sea are skipped entirely
# A box spanning nearly the whole window means the detector could not localise
# anything -- it is labelling the tile, not an object. On real scenes these form
# a distinct low-confidence failure mode (observed 0.20-0.25, while genuine
# slicks scored 0.40-0.67). Flagged, never silently dropped: the operating
# threshold was chosen on validation and is not re-tuned against new imagery.
FILL_FRACTION = 0.90
PREVIEW_MAX = 2600
Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- LUTs
def _vectors(xml_path: Path, value_tag: str):
    root = ET.parse(xml_path).getroot()
    lines, pixels, values = [], [], []
    for vec in root.iter():
        line, px, val = vec.find("line"), vec.find("pixel"), vec.find(value_tag)
        if line is None or px is None or val is None:
            continue
        lines.append(int(line.text))
        pixels.append(np.fromstring(px.text, sep=" "))
        values.append(np.fromstring(val.text, sep=" "))
    if not lines:
        raise ValueError(f"no <{value_tag}> vectors in {xml_path.name}")
    order = np.argsort(lines)
    return np.asarray(lines)[order], [pixels[i] for i in order], [values[i] for i in order]


def resample_lut(xml_path: Path, value_tag: str, width: int):
    lines, pixels, values = _vectors(xml_path, value_tag)
    grid = np.arange(width, dtype=np.float64)
    rows = np.stack([np.interp(grid, px, val) for px, val in zip(pixels, values)])
    return lines, rows.astype(np.float32)


def lut_rows(lines: np.ndarray, rows: np.ndarray, r0: int, r1: int) -> np.ndarray:
    y = np.arange(r0, r1)
    if len(lines) == 1:
        return np.repeat(rows[[0]], len(y), axis=0)
    idx = np.clip(np.searchsorted(lines, y, side="right") - 1, 0, len(lines) - 2)
    lo, hi = lines[idx], lines[idx + 1]
    w = ((y - lo) / np.maximum(hi - lo, 1)).astype(np.float32)[:, None]
    return rows[idx] * (1.0 - w) + rows[idx + 1] * w


# ---------------------------------------------------------------- geolocation
def _interp2d(src_r, src_c, vals, tgt_r, tgt_c):
    tmp = np.stack([np.interp(tgt_c, src_c, vals[i]) for i in range(len(src_r))])
    return np.stack([np.interp(tgt_r, src_r, tmp[:, j]) for j in range(len(tgt_c))], axis=1)


def geocode(src, out_h: int, out_w: int, step: int = GEO_STEP):
    """Coarse lat/lon grids over the multilooked raster, from the product GCPs."""
    gcps, _ = src.gcps
    if not gcps:
        return None
    rows = np.array(sorted({g.row for g in gcps}), float)
    cols = np.array(sorted({g.col for g in gcps}), float)
    ri = {v: i for i, v in enumerate(rows)}
    ci = {v: i for i, v in enumerate(cols)}
    lat = np.full((len(rows), len(cols)), np.nan)
    lon = np.full_like(lat, np.nan)
    for g in gcps:
        lat[ri[g.row], ci[g.col]] = g.y
        lon[ri[g.row], ci[g.col]] = g.x
    tr = np.arange(0, out_h, step, dtype=float)
    tc = np.arange(0, out_w, step, dtype=float)
    return {"tr": tr, "tc": tc, "step": step,
            "lat": _interp2d(rows, cols, lat, tr * MULTILOOK, tc * MULTILOOK),
            "lon": _interp2d(rows, cols, lon, tr * MULTILOOK, tc * MULTILOOK)}


def land_mask(geo, out_h: int, out_w: int) -> np.ndarray | None:
    if geo is None:
        return None
    try:
        from global_land_mask import globe
    except ImportError:
        return None
    coarse = globe.is_land(geo["lat"], geo["lon"])
    step = geo["step"]
    full = np.repeat(np.repeat(coarse, step, axis=0), step, axis=1)
    return full[:out_h, :out_w]


def latlon_at(geo, r: float, c: float):
    if geo is None:
        return None, None
    tr, tc = geo["tr"], geo["tc"]
    lat = np.interp(c, tc, np.stack([np.interp(r, tr, geo["lat"][:, j]) for j in range(len(tc))]))
    lon = np.interp(c, tc, np.stack([np.interp(r, tr, geo["lon"][:, j]) for j in range(len(tc))]))
    return float(lat), float(lon)


# ---------------------------------------------------------------- preprocessing
def find_inputs(scene_dir: Path, pol: str = "vv"):
    meas = [p for p in (scene_dir / "measurement").glob("*.tiff") if f"-{pol}-" in p.name.lower()]
    cal = [p for p in (scene_dir / "annotation" / "calibration").glob("calibration-*.xml")
           if f"-{pol}-" in p.name.lower()]
    noi = [p for p in (scene_dir / "annotation" / "calibration").glob("noise-*.xml")
           if f"-{pol}-" in p.name.lower()]
    if not (meas and cal and noi):
        raise SystemExit(f"{scene_dir.name}: missing VV measurement or LUTs")
    return meas[0], cal[0], noi[0]


def preprocess(scene_dir: Path, pol: str = "vv", verbose: bool = True):
    meas, cal_xml, noise_xml = find_inputs(scene_dir, pol)
    with rasterio.open(meas) as src:
        height, width = src.height, src.width
        out_h, out_w = height // MULTILOOK, width // MULTILOOK
        if verbose:
            print(f"    measurement {width} x {height} -> multilooked {out_w} x {out_h}")
        cal_lines, cal_rows = resample_lut(cal_xml, "sigmaNought", width)
        noi_lines, noi_rows = resample_lut(noise_xml, "noiseRangeLut", width)
        geo = geocode(src, out_h, out_w)
        sigma0 = np.empty((out_h, out_w), dtype=np.float32)

        for r0 in range(0, out_h * MULTILOOK, BLOCK_ROWS):
            r1 = min(r0 + BLOCK_ROWS, out_h * MULTILOOK)
            dn = src.read(1, window=rasterio.windows.Window(0, r0, width, r1 - r0)).astype(np.float32)
            power = dn * dn
            power -= lut_rows(noi_lines, noi_rows, r0, r1)
            g = lut_rows(cal_lines, cal_rows, r0, r1)
            s0 = power / np.maximum(g * g, 1e-12)
            s0[dn == 0] = np.nan
            s0[s0 <= 0] = np.nan
            blk = s0[: (r1 - r0) // MULTILOOK * MULTILOOK, : out_w * MULTILOOK]
            blk = blk.reshape(-1, MULTILOOK, out_w, MULTILOOK)
            with np.errstate(invalid="ignore"):
                sigma0[r0 // MULTILOOK : r0 // MULTILOOK + blk.shape[0]] = np.nanmean(blk, axis=(1, 3))

    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(sigma0, out=sigma0)
    finite = np.isfinite(db)

    land = land_mask(geo, out_h, out_w)
    if land is None:
        land = np.zeros(db.shape, dtype=bool)
        if verbose:
            print("    !! no GCPs or land mask unavailable -- land NOT masked")
    sea = finite & ~land

    sample = db[sea]
    if sample.size < 1000:
        raise SystemExit("almost no sea pixels in this scene")
    if sample.size > 20_000_000:
        sample = sample[:: sample.size // 20_000_000 + 1]
    beta = float(np.median(sample))
    sigma = float(np.std(sample))
    alpha = 3.0 * sigma
    if verbose:
        print(f"    sea-only sigma0 dB: beta {beta:.2f}  sigma {sigma:.2f}  alpha(3s) {alpha:.2f}")
        print(f"    valid {finite.mean():.1%}   land {land.mean():.1%}   usable sea {sea.mean():.1%}")

    norm = np.full(db.shape, 127, dtype=np.uint8)   # mid-grey, the sigmoid midpoint
    z = np.clip((db[sea] - beta) / max(alpha, 1e-6), -40, 40)
    norm[sea] = np.clip(255.0 / (1.0 + np.exp(-z)), 0, 255).astype(np.uint8)

    stats = {"beta": beta, "sigma": sigma, "alpha": alpha,
             "valid_fraction": float(finite.mean()), "land_fraction": float(land.mean()),
             "sea_fraction": float(sea.mean()), "shape": [out_h, out_w]}
    return norm, sea, geo, stats


# ---------------------------------------------------------------- detection
def detect(img: np.ndarray, sea: np.ndarray, weights: Path, conf: float,
           batch: int = 16, nms_iou: float = 0.5, verbose: bool = True):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    h, w = img.shape
    all_wins = windows(w, h, size=TILE)
    keep_wins = [win for win in all_wins
                 if sea[win[1]:win[3], win[0]:win[2]].mean() >= MIN_SEA_FRACTION]
    if verbose:
        print(f"    {len(all_wins)} windows, {len(keep_wins)} with >= {MIN_SEA_FRACTION:.0%} sea "
              f"({len(all_wins) - len(keep_wins)} skipped as land/border)")

    rows = []
    for i in range(0, len(keep_wins), batch):
        chunk = keep_wins[i : i + batch]
        crops = [Image.fromarray(img[y0:y1, x0:x1]).convert("RGB") for x0, y0, x1, y1 in chunk]
        for (x0, y0, _, _), res in zip(chunk, model.predict(crops, conf=conf, imgsz=TILE, verbose=False)):
            b = res.boxes
            for (a, bb, c, d), s in zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy().tolist()):
                rows.append([a + x0, bb + y0, c + x0, d + y0, s])

    if not rows:
        return [], len(all_wins), len(keep_wins)
    t = torch.tensor(rows, dtype=torch.float32)
    merged = t[nms(t[:, :4], t[:, 4], nms_iou)].tolist()
    if verbose:
        print(f"    {len(rows)} raw -> {len(merged)} after cross-seam NMS")
    return sorted(merged, key=lambda r: -r[4]), len(all_wins), len(keep_wins)


# ---------------------------------------------------------------- rendering
def _font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def render(img, dets, name, out_dir: Path, stats, caption_extra: str = "") -> Path:
    h, w = img.shape
    scale = min(1.0, PREVIEW_MAX / max(h, w))
    canvas = Image.fromarray(img).convert("RGB")
    if scale < 1.0:
        canvas = canvas.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    for x0, y0, x1, y1, _ in dets:
        pad = 6
        draw.rectangle([x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad],
                       outline=(255, 60, 60), width=2)
    bar = 30
    full = Image.new("RGB", (canvas.width, canvas.height + bar), (18, 18, 18))
    full.paste(canvas, (0, bar))
    ImageDraw.Draw(full).text(
        (6, 7),
        f"{name}   {len(dets)} det   beta {stats['beta']:.1f} dB  alpha {stats['alpha']:.1f} dB"
        f"   sea {stats['sea_fraction']:.0%}  land {stats['land_fraction']:.0%}{caption_extra}",
        fill=(240, 240, 240), font=_font())
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{name}.jpg"
    full.save(dest, quality=90)
    return dest


def crops(img, dets, name, out_dir: Path, geo, n: int = 6, pad: int = 220):
    made = []
    h, w = img.shape
    for i, (x0, y0, x1, y1, s) in enumerate(dets[:n]):
        cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        cx1, cy1 = int(min(w, x1 + pad)), int(min(h, y1 + pad))
        crop = Image.fromarray(img[cy0:cy1, cx0:cx1]).convert("RGB")
        ImageDraw.Draw(crop).rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0],
                                       outline=(255, 60, 60), width=3)
        lat, lon = latlon_at(geo, (y0 + y1) / 2, (x0 + x1) / 2)
        where = f"  {lat:.3f}N {lon:.3f}E" if lat is not None else ""
        bar = 24
        full = Image.new("RGB", (crop.width, crop.height + bar), (18, 18, 18))
        full.paste(crop, (0, bar))
        ImageDraw.Draw(full).text((6, 5), f"{name}  det {i+1}  conf {s:.2f}{where}",
                                  fill=(240, 240, 240), font=_font(14))
        dest = out_dir / f"{name}_det{i+1:02d}.jpg"
        full.save(dest, quality=92)
        made.append(dest)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect oil slicks in full Sentinel-1 GRD scenes.")
    ap.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--conf", type=float, default=0.20, help="operating threshold from CLAUDE.md")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    dirs = sorted(d for d in args.scenes.iterdir() if d.is_dir())
    if args.only:
        dirs = [d for d in dirs if any(s in d.name for s in args.only)]
    if not dirs:
        raise SystemExit(f"no scene directories under {args.scenes}")

    summary = []
    for d in dirs:
        parts = d.name.split("_")
        name = f"{parts[0]}_{parts[4]}" if len(parts) > 4 else d.name[:24]
        print(f"\n=== {d.name}")
        img, sea, geo, stats = preprocess(d)
        dets, n_all, n_used = detect(img, sea, args.weights, args.conf)
        page = render(img, dets, name, args.out, stats)
        cut = crops(img, dets, name, args.out, geo)

        records = []
        for x0, y0, x1, y1, s in dets:
            lat, lon = latlon_at(geo, (y0 + y1) / 2, (x0 + x1) / 2)
            records.append({"x0": round(x0, 1), "y0": round(y0, 1),
                            "x1": round(x1, 1), "y1": round(y1, 1),
                            "conf": round(s, 4), "lat": lat, "lon": lon,
                            "w_px": round(x1 - x0, 1), "h_px": round(y1 - y0, 1),
                            "tile_filling": bool(max(x1 - x0, y1 - y0) >= FILL_FRACTION * TILE)})
        (args.out / f"{name}_detections.json").write_text(json.dumps(records, indent=1), encoding="utf-8")

        confs = [s for *_, s in dets]
        n_fill = sum(1 for r in records if r["tile_filling"])
        summary.append({
            "scene": d.name, "short": name, "detections": len(dets),
            "tile_filling": n_fill, "localised": len(dets) - n_fill,
            "windows_total": n_all, "windows_scored": n_used,
            "conf_max": max(confs) if confs else None,
            "conf_median": float(np.median(confs)) if confs else None,
            "megapixels": round(img.size / 1e6, 1), **stats})
        print(f"    -> {page.name} (+{len(cut)} crops, {len(records)} detections recorded)")
        del img, sea

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"SCENE SUMMARY @ conf >= {args.conf}")
    print("=" * 90)
    print(f"  {'scene':<22} {'MP':>6} {'land':>6} {'sea':>6} {'win':>10} {'dets':>5} "
          f"{'local':>6} {'fill':>5} {'confmax':>8}")
    for r in summary:
        cm = f"{r['conf_max']:.2f}" if r["conf_max"] else "-"
        print(f"  {r['short']:<22} {r['megapixels']:>6.1f} {r['land_fraction']:>5.0%} "
              f"{r['sea_fraction']:>5.0%} {r['windows_scored']:>4}/{r['windows_total']:<5} "
              f"{r['detections']:>5} {r['localised']:>6} {r['tile_filling']:>5} {cm:>8}")


if __name__ == "__main__":
    main()
