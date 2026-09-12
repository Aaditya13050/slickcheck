"""Guard CLAUDE.md rule 1: the split must not leak a scene or a patch.

The invariants are checked against a freshly built split (so they hold on a
clean checkout, where data/yolo/split.csv does not exist because data/ is
gitignored) and again against the saved CSV when it is present, since that file
is what every downstream stage actually reads.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))

from load_tab import load_tab, patch_frame  # noqa: E402
from split import DEFAULT_OUT, SPLITS, build  # noqa: E402


@pytest.fixture(scope="module")
def objects():
    return load_tab()


@pytest.fixture(scope="module")
def patches(objects):
    assigned, _ = build(objects)
    if assigned is None:
        pytest.fail("component gate tripped: the largest component holds too many scenes")
    return assigned


def test_no_product_id_in_two_splits(patches):
    """The core rule: an exploded .SAFE id must belong to exactly one split."""
    exploded = patches.explode("product_ids")
    per_product = exploded.groupby("product_ids")["split"].nunique()
    leaked = per_product[per_product > 1]
    assert leaked.empty, f"{len(leaked)} product ids span splits: {list(leaked.index[:5])}"


def test_no_jpg_file_in_two_splits(patches):
    per_patch = patches.groupby("jpg_file")["split"].nunique()
    leaked = per_patch[per_patch > 1]
    assert leaked.empty, f"{len(leaked)} patches span splits: {list(leaked.index[:5])}"


def test_no_start_time_in_two_splits(patches):
    """The acquisition pass is atomic: one pass, one split.

    Adjacent frames of a single pass are distinct .SAFE products, so the
    per-product check can pass while the same water at the same instant under
    the same weather sits either side of a boundary.
    """
    per_time = patches.groupby("start_time")["split"].nunique()
    leaked = per_time[per_time > 1]
    assert leaked.empty, (
        f"{len(leaked)} acquisition passes span splits: "
        f"{[str(t) for t in leaked.index[:5]]}"
    )


def test_every_patch_assigned_exactly_once(patches, objects):
    expected = patch_frame(objects)["jpg_file"].nunique()
    counts = Counter(patches["jpg_file"])
    duplicated = [k for k, v in counts.items() if v > 1]
    assert not duplicated, f"{len(duplicated)} patches assigned more than once"
    assert len(counts) == expected, f"{len(counts)} patches assigned, expected {expected}"
    assert patches["split"].isin(SPLITS).all(), "a patch carries an unknown split label"
    assert patches["split"].notna().all(), "a patch has no split"


def test_splits_reconstruct_the_dataset(patches, objects):
    """Union of the three splits is the whole dataset, with nothing lost."""
    all_patches = set(patch_frame(objects)["jpg_file"])
    union: set[str] = set()
    total = 0
    for name in SPLITS:
        part = set(patches.loc[patches["split"] == name, "jpg_file"])
        assert not (union & part), f"{name} overlaps an earlier split"
        union |= part
        total += len(part)
    assert union == all_patches, f"{len(all_patches - union)} patches missing from every split"
    assert total == len(all_patches), "split sizes do not sum to the dataset"


def test_components_are_never_broken(patches):
    """A component must land entirely in one split, or a patch leaks."""
    per_component = patches.groupby("component")["split"].nunique()
    broken = per_component[per_component > 1]
    assert broken.empty, f"{len(broken)} components were split apart"


def test_train_is_earlier_than_test(patches):
    """Date ordering: train should start before test starts (rule 1)."""
    starts = patches.groupby("split")["start_time"].min()
    assert starts["train"] <= starts["test"], "train does not begin before test"


@pytest.mark.skipif(not DEFAULT_OUT.exists(), reason="run src/data/split.py first")
def test_saved_csv_matches_and_is_sound(patches):
    """The artifact downstream reads must carry the same invariants."""
    import pandas as pd

    saved = pd.read_csv(DEFAULT_OUT)
    assert len(saved) == len(patches), "split.csv row count differs from the built split"
    assert saved["jpg_file"].is_unique, "split.csv repeats a jpg_file"
    assert set(saved["split"]) <= set(SPLITS), "split.csv has an unknown split label"

    exploded = saved.assign(pid=saved["product_ids"].str.split(";")).explode("pid")
    per_product = exploded.groupby("pid")["split"].nunique()
    assert (per_product == 1).all(), "split.csv leaks a product id across splits"

    merged = saved.merge(patches[["jpg_file", "split"]], on="jpg_file", suffixes=("_csv", "_built"))
    assert (merged["split_csv"] == merged["split_built"]).all(), "split.csv is stale; re-run split.py"
