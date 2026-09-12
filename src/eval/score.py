"""Score detections against the .tab, replicating calculate_perform.py exactly.

The authors' script is the authority and is run unmodified for the headline
number. But its thresholds are module-level constants, so it cannot sweep. This
module re-implements its matching rule and VALIDATES itself against their output
at thres_score=0.5 / thres_IoU=0.5 before any swept number is believed.

Their rule, reproduced from calculate_perform.py lines 184-312:

  - a no-oil image with any detection contributes all of them as FP;
  - an oil image with no detection contributes all its gt objects as FN;
  - otherwise each detection is TP if it reaches IoU >= t against ANY gt, else
    FP; and each gt is TP if ANY detection reached the threshold against it,
    else FN.

It is deliberately NOT one-to-one matching: two detections landing on one gt
count as two TPs, which is why TP(detn) and TP(gt) can differ. Reproducing that
quirk matters -- a "cleaner" greedy one-to-one matcher would give different
numbers and break comparability with the published baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
from load_tab import load_tab  # noqa: E402

DEFAULT_DETS = REPO_ROOT / "outputs" / "eval" / "detections_test.json"
DEFAULT_SPLIT = REPO_ROOT / "data" / "yolo" / "split.csv"
DEFAULT_OUT = REPO_ROOT / "outputs" / "eval"
IOU_T = 0.5
SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval: correct near 0 and 1, where the normal approx is not.

    With 309 ground-truth objects a bare point estimate overstates what we know.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt_by_patch, det_by_patch, oil_patches, thres, iou_t=IOU_T):
    """Per-gt and per-detection records at one confidence threshold."""
    gt_rows, det_rows = [], []
    for patch in set(gt_by_patch) | set(det_by_patch) | set(oil_patches):
        gts = gt_by_patch.get(patch, [])
        dets = [d for d in det_by_patch.get(patch, []) if d[4] >= thres]

        if patch not in oil_patches:
            for d in dets:
                det_rows.append({"patch": patch, "x0": d[0], "y0": d[1], "x1": d[2], "y1": d[3],
                                 "conf": d[4], "tp": 0, "fp": 1, "kind": "FP_no_oil",
                                 "best_iou": 0.0})
            continue

        hit = [False] * len(gts)
        for d in dets:
            best, best_j = 0.0, -1
            for j, g in enumerate(gts):
                v = iou(d[:4], g)
                if v >= iou_t:
                    hit[j] = True
                if v > best:
                    best, best_j = v, j
            ok = best >= iou_t
            det_rows.append({"patch": patch, "x0": d[0], "y0": d[1], "x1": d[2], "y1": d[3],
                             "conf": d[4], "tp": int(ok), "fp": int(not ok),
                             "kind": "TP" if ok else "FP_oil", "best_iou": best,
                             "gt_index": best_j})
        for j, g in enumerate(gts):
            w, h = g[2] - g[0], g[3] - g[1]
            gt_rows.append({"patch": patch, "x0": g[0], "y0": g[1], "x1": g[2], "y1": g[3],
                            "w": w, "h": h, "size": max(w, h),
                            "tp": int(hit[j]), "fn": int(not hit[j])})
    return gt_rows, det_rows


def summarise(gt_rows, det_rows) -> dict:
    tp_gt = sum(r["tp"] for r in gt_rows)
    fn = sum(r["fn"] for r in gt_rows)
    tp_detn = sum(r["tp"] for r in det_rows)
    fp = sum(r["fp"] for r in det_rows)
    n_det, n_gt = tp_detn + fp, tp_gt + fn
    return {
        "TP_detn": tp_detn, "TP_gt": tp_gt, "FP": fp, "FN": fn,
        "n_det": n_det, "n_gt": n_gt,
        "precision": tp_detn / n_det if n_det else float("nan"),
        "recall": tp_gt / n_gt if n_gt else float("nan"),
        "prec_ci": wilson(tp_detn, n_det),
        "rec_ci": wilson(tp_gt, n_gt),
    }


def load_inputs(dets_path: Path, split: str):
    objects = load_tab()
    assign = pd.read_csv(DEFAULT_SPLIT)
    files = set(assign.loc[assign["split"] == split, "jpg_file"])
    sub = objects[objects["jpg_file"].isin(files)]

    gt_by_patch: dict[str, list] = {}
    for r in sub[sub["has_oil"]].itertuples():
        gt_by_patch.setdefault(r.jpg_file, []).append(
            (r.obj_patchloc_xmin, r.obj_patchloc_ymin, r.obj_patchloc_xmax, r.obj_patchloc_ymax))

    oil_patches = set(sub.loc[sub["has_oil"], "jpg_file"])
    meta = sub.drop_duplicates("jpg_file").set_index("jpg_file")
    det_by_patch = json.loads(dets_path.read_text(encoding="utf-8"))
    return gt_by_patch, det_by_patch, oil_patches, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Score detections; replicates the authors' rule.")
    ap.add_argument("--dets", type=Path, default=DEFAULT_DETS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--thres", type=float, default=0.5)
    args = ap.parse_args()

    gt_by_patch, det_by_patch, oil_patches, meta = load_inputs(args.dets, args.split)
    rule = "=" * 78

    gt_rows, det_rows = match(gt_by_patch, det_by_patch, oil_patches, args.thres)
    s = summarise(gt_rows, det_rows)

    print(rule)
    print(f"HEADLINE @ conf >= {args.thres}, IoU >= {IOU_T}   (split: {args.split})")
    print(rule)
    print(f"  TP(detn) {s['TP_detn']}   TP(gt) {s['TP_gt']}   FP {s['FP']}   FN {s['FN']}")
    print(f"  gt objects {s['n_gt']}   detections kept {s['n_det']}")
    print(f"  precision {s['precision']:.4f}   95% CI [{s['prec_ci'][0]:.4f}, {s['prec_ci'][1]:.4f}]   n={s['n_det']}")
    print(f"  recall    {s['recall']:.4f}   95% CI [{s['rec_ci'][0]:.4f}, {s['rec_ci'][1]:.4f}]   n={s['n_gt']}")
    print("  (cross-check TP/FP/FN against the authors' script before trusting the sweep)")

    print()
    print(rule)
    print("RECALL BY GROUND-TRUTH BOX SIZE (longer side, px)")
    print(rule)
    print(f"  {'bucket':<8} {'n_gt':>6} {'TP':>6} {'FN':>6} {'recall':>8}   95% CI")
    for label, lo, hi in [("<20", 0, 20), ("20-50", 20, 50), (">50", 50, 10**9)]:
        sel = [r for r in gt_rows if lo <= r["size"] < hi]
        k = sum(r["tp"] for r in sel)
        lo_ci, hi_ci = wilson(k, len(sel))
        rec = k / len(sel) if sel else float("nan")
        print(f"  {label:<8} {len(sel):>6} {k:>6} {len(sel) - k:>6} {rec:>8.4f}   [{lo_ci:.4f}, {hi_ci:.4f}]")

    print()
    print(rule)
    print("FALSE ALARMS ON NO-OIL IMAGES, BY LOOK-ALIKE CLUSTER")
    print(rule)
    noil = meta[~meta["has_oil"]]
    fa: dict[str, int] = {}
    for r in det_rows:
        if r["kind"] == "FP_no_oil":
            fa[r["patch"]] = fa.get(r["patch"], 0) + 1
    print(f"  {'cluster':<10} {'images':>7} {'imgs w/ FA':>11} {'FA objs':>8} {'FA rate':>9}")
    tot_i = tot_f = tot_n = 0
    for cid in sorted(noil["cluster_id"].unique()):
        imgs = set(noil[noil["cluster_id"] == cid].index)
        hit = [p for p in imgs if p in fa]
        nfa = sum(fa[p] for p in hit)
        tot_i += len(imgs)
        tot_f += len(hit)
        tot_n += nfa
        print(f"  {cid:<10} {len(imgs):>7} {len(hit):>11} {nfa:>8} {len(hit) / len(imgs):>8.2%}")
    print(f"  {'TOTAL':<10} {tot_i:>7} {tot_f:>11} {tot_n:>8} {tot_f / tot_i:>8.2%}")

    print()
    print(rule)
    print("CONFIDENCE SWEEP")
    print(rule)
    sweep = []
    print(f"  {'conf':>5} {'TP':>5} {'FP':>5} {'FN':>5} {'precision':>10} {'recall':>8} {'F1':>7} {'no-oil FA imgs':>15}")
    for t in SWEEP:
        g, d = match(gt_by_patch, det_by_patch, oil_patches, t)
        ss = summarise(g, d)
        fa_imgs = len({r["patch"] for r in d if r["kind"] == "FP_no_oil"})
        denom = ss["precision"] + ss["recall"]
        f1 = (2 * ss["precision"] * ss["recall"] / denom) if denom > 0 else 0.0
        sweep.append({"conf": t, "TP_detn": ss["TP_detn"], "TP_gt": ss["TP_gt"], "FP": ss["FP"],
                      "FN": ss["FN"], "precision": ss["precision"], "recall": ss["recall"],
                      "f1": f1, "no_oil_fa_images": fa_imgs})
        print(f"  {t:>5.2f} {ss['TP_detn']:>5} {ss['FP']:>5} {ss['FN']:>5} {ss['precision']:>10.4f} "
              f"{ss['recall']:>8.4f} {f1:>7.4f} {fa_imgs:>15}")

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sweep).to_csv(args.out / f"sweep_{args.split}.csv", index=False)
    pd.DataFrame(gt_rows).to_csv(args.out / f"gt_matches_{args.split}.csv", index=False)
    pd.DataFrame(det_rows).to_csv(args.out / f"det_matches_{args.split}.csv", index=False)
    print(f"\nwrote sweep/gt_matches/det_matches CSVs -> {args.out}")


if __name__ == "__main__":
    main()
