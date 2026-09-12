"""Parse the PANGAEA DARTIS_2019 data table.

File layout (PANGAEA textfile export):

    /* DATA DESCRIPTION:
    ... free-form metadata ...
    */
    Image set (subset; oc : ...)<TAB>IMAGE (jpg_file)<TAB>...<TAB>Size [pixel] (label_size)
    ow<TAB>ow-0001.jpg<TAB>...

The real column name of each header cell is the part in parentheses; for the
first cell that parenthesised text also carries the subset legend, so anything
after ';' is dropped. This matches external/dataset_DARTIS_2019/dataset_toolbox.py,
except we build the frame in one pass instead of concatenating row by row.

Grain: ONE ROW PER OIL OBJECT, one row per no-oil patch. A patch with three
slicks appears three times; a no-oil patch appears once with every object
column blank. Use patch_frame() when you want one row per image.
"""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAB = REPO_ROOT / "data" / "raw" / "DARTIS_2019.tab"

SUBSETS = ["ow", "oc", "nw", "nc"]
SUBSET_LABEL = {
    "ow": "oil / water",
    "oc": "oil / coast",
    "nw": "no-oil / water",
    "nc": "no-oil / coast",
}

BOX_COLS = [
    "obj_patchloc_xmin",
    "obj_patchloc_ymin",
    "obj_patchloc_xmax",
    "obj_patchloc_ymax",
]
DATE_COLS = ["start_time", "end_time"]

# Sentinel_ID holds one or more .SAFE product names joined by ';' — a patch can
# straddle two consecutive products from the same pass.
SCENE_SEP = ";"
_SAFE_DATE = re.compile(r"_(\d{8})T\d{6}_")


def _header_names(header_line: str) -> list[str]:
    """Pull the parenthesised short name out of each header cell."""
    names = []
    for cell in header_line.split("\t"):
        found = re.findall(r"\((.*?)\)", cell)
        if not found:
            raise ValueError(f"header cell has no parenthesised name: {cell!r}")
        names.append(found[0].split(SCENE_SEP)[0].strip())
    return names


def _strip_metadata_block(text: str) -> tuple[str, str]:
    """Split the leading /* ... */ block off. Returns (header_line, data_text)."""
    lines = text.splitlines()
    i = 0
    if lines and lines[0].lstrip().startswith("/*"):
        i = 1
        while i < len(lines) and lines[i].strip() != "*/":
            i += 1
        if i >= len(lines):
            raise ValueError("metadata block opened with /* but never closed with */")
        i += 1
    if i >= len(lines):
        raise ValueError("no header row after the metadata block")
    return lines[i], "\n".join(lines[i + 1 :])


def load_tab(path: Path | str = DEFAULT_TAB) -> pd.DataFrame:
    """Read the .tab into a DataFrame, one row per object (or per no-oil patch)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    header_line, data_text = _strip_metadata_block(text)
    names = _header_names(header_line)

    df = pd.read_csv(
        io.StringIO(data_text),
        sep="\t",
        names=names,
        header=None,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )

    numeric = [
        c
        for c in df.columns
        if c.endswith(("_lon", "_lat")) or c in BOX_COLS + ["patch_width", "patch_height", "label_size"]
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="raise")
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="ISO8601")

    df["has_oil"] = df["subset"].str.startswith("o")
    df["coastal"] = df["subset"].str.endswith("c")
    df["scene_ids"] = df["Sentinel_ID"].str.split(SCENE_SEP)
    df["n_scenes"] = df["scene_ids"].str.len()
    # No-oil patches are pre-clustered by look-alike type (K-means, per the
    # authors' README). The index is the third dash-separated field of the
    # filename (nw-0001-00-000001.jpg -> 00) and it is namespaced PER SUBSET:
    # nc has clusters 00-04, nw has 00-11. nc-c03 and nw-c03 are different
    # groups, so always break false alarms down by cluster_id, never by the
    # bare index, or unrelated look-alike types get pooled together.
    df["cluster"] = pd.to_numeric(
        df["jpg_file"].str.split("-").str[2].where(~df["has_oil"]), errors="coerce"
    ).astype("Int64")
    df["cluster_id"] = (
        df["subset"] + "-c" + df["cluster"].astype("string").str.zfill(2)
    ).where(~df["has_oil"])
    df["box_w"] = df["obj_patchloc_xmax"] - df["obj_patchloc_xmin"]
    df["box_h"] = df["obj_patchloc_ymax"] - df["obj_patchloc_ymin"]

    return df


def patch_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per image patch. jpg_file is the patch identity."""
    return df.drop_duplicates(subset="jpg_file", keep="first")


def scene_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (patch, scene) pair, exploding multi-product Sentinel_IDs."""
    out = patch_frame(df).explode("scene_ids").rename(columns={"scene_ids": "scene_id"})
    date = out["scene_id"].str.extract(_SAFE_DATE, expand=False)
    out["scene_date"] = pd.to_datetime(date, format="%Y%m%d", errors="coerce")
    return out


def _describe(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "no values"
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return (
        f"n={len(s):>5}  min={s.min():>7.1f}  p5={q[0.05]:>7.1f}  p25={q[0.25]:>7.1f}  "
        f"med={q[0.5]:>7.1f}  p75={q[0.75]:>7.1f}  p95={q[0.95]:>7.1f}  "
        f"max={s.max():>7.1f}  mean={s.mean():>7.1f}"
    )


def summarise(df: pd.DataFrame) -> None:
    rule = "=" * 78
    patches = patch_frame(df)

    print(rule)
    derived = [
        "has_oil", "coastal", "scene_ids", "n_scenes", "cluster", "cluster_id", "box_w", "box_h",
    ]
    print(f"COLUMNS ({len(df.columns)} total, {len(df.columns) - len(derived)} from file + {len(derived)} derived)")
    print(rule)
    for i, col in enumerate(df.columns):
        print(f"  {i:>2}. {col}")

    print()
    print(rule)
    print("PATCHES AND OBJECTS PER SUBSET")
    print(rule)
    print(f"  {'subset':<8} {'label':<16} {'patches':>9} {'objects':>9}")
    for s in SUBSETS:
        rows = df[df["subset"] == s]
        n_patch = rows["jpg_file"].nunique()
        n_obj = int(rows["has_oil"].sum())
        print(f"  {s:<8} {SUBSET_LABEL[s]:<16} {n_patch:>9} {n_obj:>9}")
    oil = df[df["has_oil"]]
    print(f"  {'-' * 46}")
    print(f"  {'oil':<25} {oil['jpg_file'].nunique():>9} {len(oil):>9}")
    no_oil = df[~df["has_oil"]]
    print(f"  {'no-oil':<25} {no_oil['jpg_file'].nunique():>9} {0:>9}")
    print(f"  {'TOTAL':<25} {patches['jpg_file'].nunique():>9} {len(oil):>9}")
    print()
    print("  no-oil look-alike clusters (cluster index is per-subset, not global):")
    no_oil_patches = patch_frame(no_oil)
    for s in ("nw", "nc"):
        sub = no_oil_patches[no_oil_patches["subset"] == s]
        counts = sub.groupby("cluster", dropna=False).size()
        print(f"    {s} ({SUBSET_LABEL[s]}): {len(counts)} clusters over {len(sub)} patches")
        print("      " + "  ".join(f"c{int(c):02d}={n}" for c, n in counts.items()))
    print(f"    -> {no_oil_patches['cluster_id'].nunique()} distinct look-alike groups in total")

    print()
    print(rule)
    print("SCENES")
    print(rule)
    scenes = scene_frame(df)
    uniq = scenes["scene_id"].dropna().unique()
    print(f"  unique Sentinel_IDs (as written in the table): {df['Sentinel_ID'].nunique()}")
    print(f"  unique .SAFE products (after splitting on '{SCENE_SEP}'): {len(uniq)}")
    multi = patches[patches["n_scenes"] > 1]
    print(f"  patches spanning >1 product: {len(multi)}")
    print(f"  mean patches per product: {len(scenes) / max(len(uniq), 1):.1f}")

    print()
    print(rule)
    print("DATE RANGE AND SCENES PER MONTH")
    print(rule)
    print(f"  first acquisition: {df['start_time'].min()}")
    print(f"  last  acquisition: {df['start_time'].max()}")
    print()
    per_month = (
        scenes.dropna(subset=["scene_date"])
        .groupby(scenes["scene_date"].dt.to_period("M"))
        .agg(scenes=("scene_id", "nunique"), patches=("jpg_file", "nunique"))
    )
    print(f"  {'month':<10} {'scenes':>7} {'patches':>8}  {'':<24}")
    peak = per_month["patches"].max()
    for month, row in per_month.iterrows():
        bar = "#" * int(round(24 * row["patches"] / peak))
        print(f"  {str(month):<10} {row['scenes']:>7} {row['patches']:>8}  {bar}")
    print(f"  {'TOTAL':<10} {per_month['scenes'].sum():>7} {per_month['patches'].sum():>8}")

    print()
    print(rule)
    print("BOX SIZE (pixels, oil objects only)")
    print(rule)
    print(f"  width    {_describe(df['box_w'])}")
    print(f"  height   {_describe(df['box_h'])}")
    print(f"  label_sz {_describe(df['label_size'])}")

    print()
    print(rule)
    print("PATCH SIZE (pixels)")
    print(rule)
    print(f"  width    {_describe(patches['patch_width'])}")
    print(f"  height   {_describe(patches['patch_height'])}")
    dims = patches.groupby(["patch_width", "patch_height"]).size().sort_values(ascending=False)
    all_square = all(w == h for w, h in dims.index)
    print(f"  distinct patch dimensions: {len(dims)} (every patch square: {all_square})")
    for (w, h), n in dims.head(5).items():
        print(f"    {int(w)} x {int(h)}: {n} patches")
    if len(dims) > 5:
        rest = dims.iloc[5:]
        sizes = sorted(int(w) for w, _ in rest.index)
        print(f"    ... {len(rest)} more sizes ({sizes[0]}-{sizes[-1]} px) covering {rest.sum()} patches")
    print(rule)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tab", type=Path, default=DEFAULT_TAB, help="path to DARTIS_2019.tab")
    args = ap.parse_args()
    summarise(load_tab(args.tab))


if __name__ == "__main__":
    main()
