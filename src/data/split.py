"""Assign every patch to train / val / test, split by scene and ordered by date.

CLAUDE.md rule 1: never split randomly at patch level. Many patches come from
the same Sentinel-1 scene -- same water, same day, same weather -- so a random
split puts near-identical patches either side of the boundary and inflates
every metric invisibly. Train on earlier scenes, test on later ones.

Grouping is by CONNECTED COMPONENT over products, and the atomic unit is the
ACQUISITION PASS, not the .SAFE product. Two kinds of edge join products:

  (a) a patch straddling two products, with both ids in its Sentinel_ID cell
      joined by ';' -- if a patch references A and B they must travel together
      or that patch lands in two splits at once;
  (b) two products sharing a start_time -- one pass is sliced into several
      adjacent frames which are distinct products but the same water at the
      same instant under the same weather. Without this edge, frames of one
      pass sit either side of a boundary while every per-product check passes.

The split CANNOT be strictly date-ordered, and this is deliberate. A component
is assigned by its EARLIEST acquisition date, but a component chaining several
products may span a range of dates and so straddle a split boundary; later
patches inside an early-starting component stay with it. We accept that bleed.
Keeping a component whole matters more, because breaking one leaks a patch
across the boundary, which is the exact failure rule 1 exists to prevent.

This module reads only the .tab. It does not need the images on disk, so the
full 3,655-patch split is derivable before the bulk download finishes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from load_tab import REPO_ROOT, SUBSETS, load_tab, patch_frame

DEFAULT_OUT = REPO_ROOT / "data" / "yolo" / "split.csv"

SPLITS = ["train", "val", "test"]
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}

# If one component swallows more than this share of all scenes, date-ordered
# splitting stops meaning anything -- the chain would span the whole year and
# have to land in a single split. Refuse to proceed and ask for a rethink.
MAX_COMPONENT_SHARE = 0.05


class _DSU:
    """Union-find over product id strings."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def patch_products(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patch, with Sentinel_ID exploded into a sorted product list."""
    patches = patch_frame(df).copy()
    patches["product_ids"] = patches["scene_ids"].apply(
        lambda ids: sorted({s.strip() for s in ids if s and s.strip()})
    )
    if (patches["product_ids"].str.len() == 0).any():
        raise ValueError("some patch has no Sentinel product id")
    return patches


def build_components(patches: pd.DataFrame) -> pd.DataFrame:
    """Attach a component id to each patch.

    Edge (a): a patch referencing two products binds those products.
    Edge (b): products sharing a start_time belong to one acquisition pass and
    must travel together. The pass is the atomic unit -- adjacent frames of a
    pass are distinct .SAFE products covering the same water at the same
    instant, so grouping by product alone leaves them free to straddle a split
    boundary while every per-product check still passes.
    """
    dsu = _DSU()
    for ids in patches["product_ids"]:
        for pid in ids:
            dsu.add(pid)
        for other in ids[1:]:
            dsu.union(ids[0], other)

    for _, group in patches.groupby("start_time"):
        pass_products = sorted({p for ids in group["product_ids"] for p in ids})
        for other in pass_products[1:]:
            dsu.union(pass_products[0], other)

    roots = {pid: dsu.find(pid) for pid in dsu.parent}
    patches = patches.copy()
    patches["_root"] = patches["product_ids"].apply(lambda ids: roots[ids[0]])

    # Renumber components in date order so component 0 is the earliest. Ties
    # broken on the root id, so the numbering is fully deterministic.
    order = (
        patches.groupby("_root")["start_time"]
        .min()
        .reset_index()
        .sort_values(["start_time", "_root"])
        .reset_index(drop=True)
    )
    comp_of_root = {r: i for i, r in enumerate(order["_root"])}
    patches["component"] = patches["_root"].map(comp_of_root)
    return patches.drop(columns="_root")


def component_table(patches: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """Per-component scene count, patch count, box count and date range."""
    boxes = (
        objects[objects["has_oil"]]
        .merge(patches[["jpg_file", "component"]], on="jpg_file", how="inner")
        .groupby("component")
        .size()
        .rename("boxes")
    )
    scenes = (
        patches.explode("product_ids")
        .groupby("component")["product_ids"]
        .nunique()
        .rename("scenes")
    )
    tbl = patches.groupby("component").agg(
        patches=("jpg_file", "nunique"),
        first_date=("start_time", "min"),
        last_date=("start_time", "max"),
    )
    tbl = tbl.join(scenes).join(boxes)
    tbl["boxes"] = tbl["boxes"].fillna(0).astype(int)
    return tbl.sort_index()


def describe_components(tbl: pd.DataFrame) -> bool:
    """Print the component diagnostics. Returns False if the 5% gate trips."""
    rule = "=" * 78
    total_scenes = int(tbl["scenes"].sum())
    singletons = int((tbl["scenes"] == 1).sum())

    print(rule)
    print("COMPONENT STRUCTURE (before splitting)")
    print(rule)
    print(f"  components: {len(tbl)}")
    print(f"  singletons (one scene): {singletons}  ({singletons / len(tbl):.1%} of components)")
    print(f"  multi-scene components: {len(tbl) - singletons}")
    print(f"  total scenes: {total_scenes}")
    print()
    sizes = tbl["scenes"].value_counts().sort_index()
    print("  component size distribution (scenes per component):")
    for size, n in sizes.items():
        print(f"    {size:>3} scene(s): {n:>5} components")

    print()
    print("  five largest components:")
    print(f"    {'comp':>6} {'scenes':>7} {'patches':>8} {'boxes':>7}  {'first':<11} {'last':<11}")
    for comp, row in tbl.nlargest(5, "scenes").iterrows():
        print(
            f"    {comp:>6} {row['scenes']:>7} {row['patches']:>8} {row['boxes']:>7}  "
            f"{row['first_date'].date()!s:<11} {row['last_date'].date()!s:<11}"
        )

    largest = int(tbl["scenes"].max())
    share = largest / total_scenes
    print()
    print(f"  largest component holds {largest}/{total_scenes} scenes = {share:.2%} of all scenes")
    print(f"  gate: must be <= {MAX_COMPONENT_SHARE:.0%}")

    if share > MAX_COMPONENT_SHARE:
        print()
        print("  !! STOP: a runaway component chain makes date-ordered splitting")
        print("     meaningless -- it would have to land whole in one split.")
        return False
    print("  -> PASS, components are small enough to order by date")
    return True


def assign_splits(tbl: pd.DataFrame, targets: dict[str, float] = TARGETS) -> pd.Series:
    """Walk components in date order, filling train, then val, then test.

    Targets are by PATCH count, not scene count: components vary in size, so
    counting scenes would miss the 70/15/15 badly.
    """
    ordered = tbl.sort_values(["first_date", "patches"], kind="stable")
    total = int(ordered["patches"].sum())
    train_end = targets["train"] * total
    val_end = (targets["train"] + targets["val"]) * total

    out: dict[int, str] = {}
    cum = 0
    for comp, row in ordered.iterrows():
        # Decide from the cumulative count BEFORE adding this component, so a
        # component is never split to hit a target exactly.
        if cum < train_end:
            split = "train"
        elif cum < val_end:
            split = "val"
        else:
            split = "test"
        out[comp] = split
        cum += int(row["patches"])
    return pd.Series(out, name="split").sort_index()


def _pct(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "no boxes"
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return (
        f"p5={q[0.05]:>6.0f}  p25={q[0.25]:>6.0f}  med={q[0.5]:>6.0f}  "
        f"p75={q[0.75]:>6.0f}  p95={q[0.95]:>6.0f}"
    )


def report(patches: pd.DataFrame, objects: pd.DataFrame) -> None:
    rule = "=" * 78
    obj = objects.merge(patches[["jpg_file", "split"]], on="jpg_file", how="left")
    total_patches = len(patches)

    print()
    print(rule)
    print("SPLIT REPORT")
    print(rule)
    for split in SPLITS:
        p = patches[patches["split"] == split]
        o = obj[(obj["split"] == split) & obj["has_oil"]]
        scenes = p.explode("product_ids")["product_ids"].nunique()
        print()
        print(f"--- {split.upper()}  ({len(p)} patches, {len(p) / total_patches:.1%} of all)")
        print(f"  scenes: {scenes}   patches: {len(p)}   oil boxes: {len(o)}")
        print(f"  dates:  {p['start_time'].min().date()}  ->  {p['start_time'].max().date()}")
        print(f"  components: {p['component'].nunique()}")
        counts = "   ".join(
            f"{s}={int((p['subset'] == s).sum())} ({(p['subset'] == s).mean():.0%})" for s in SUBSETS
        )
        print(f"  subsets: {counts}")
        print(f"  box width   {_pct(o['box_w'])}")
        print(f"  box height  {_pct(o['box_h'])}")

    print()
    print(rule)
    print("LOOK-ALIKE CLUSTER COVERAGE")
    print(rule)
    no_oil = patches[~patches["has_oil"]]
    missing_flags: list[str] = []
    for sub in ("nw", "nc"):
        pool = no_oil[no_oil["subset"] == sub]
        all_clusters = sorted(pool["cluster_id"].unique())
        print(f"\n  {sub}: {len(all_clusters)} clusters")
        print(f"    {'cluster':<10} {'train':>7} {'val':>7} {'test':>7}   {'total':>6}")
        for cid in all_clusters:
            g = pool[pool["cluster_id"] == cid]
            per = {s: int((g["split"] == s).sum()) for s in SPLITS}
            present = [s for s in SPLITS if per[s] > 0]
            mark = ""
            if len(present) == 1:
                mark = f"   <-- ONLY IN {present[0].upper()}"
                missing_flags.append(f"{cid} appears only in {present[0]}")
            elif "test" not in present:
                mark = "   <-- absent from test"
                missing_flags.append(f"{cid} is absent from test")
            print(
                f"    {cid:<10} {per['train']:>7} {per['val']:>7} {per['test']:>7}   "
                f"{len(g):>6}{mark}"
            )

    print()
    if missing_flags:
        print(f"  !! {len(missing_flags)} cluster coverage warnings -- known evaluation weakness:")
        for m in missing_flags:
            print(f"     - {m}")
    else:
        print("  every look-alike cluster appears in all three splits")
    print(rule)


def build(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, pd.DataFrame]:
    """Full pipeline. Returns (patches_with_split, component_table).

    patches is None when the component gate trips.
    """
    patches = build_components(patch_products(df))
    tbl = component_table(patches, df)
    if not describe_components(tbl):
        return None, tbl
    tbl["split"] = assign_splits(tbl)
    patches = patches.copy()
    patches["split"] = patches["component"].map(tbl["split"])
    return patches, tbl


def save(patches: pd.DataFrame, out: Path = DEFAULT_OUT) -> Path:
    """Write the audit trail everything downstream reads instead of re-deriving."""
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "jpg_file": patches["jpg_file"],
            "patch_name": patches["patch_name"],
            "subset": patches["subset"],
            "product_ids": patches["product_ids"].apply(";".join),
            "component": patches["component"],
            "split": patches["split"],
            "start_time": patches["start_time"],
        }
    ).sort_values(["split", "subset", "jpg_file"])
    frame.to_csv(out, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Split DARTIS_2019 by scene, ordered by date.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check-only", action="store_true", help="component diagnostics, no split")
    args = ap.parse_args()

    df = load_tab()
    patches, tbl = build(df)

    if patches is None:
        print("\nNothing written. Re-run once a grouping strategy is agreed.")
        sys.exit(2)
    if args.check_only:
        print("\n--check-only: gate passed, no split written.")
        return

    report(patches, df)
    out = save(patches, args.out)
    print(f"\nwrote {len(patches)} patch assignments -> {out}")


if __name__ == "__main__":
    main()
