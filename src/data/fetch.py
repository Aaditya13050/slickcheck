"""Fetch DARTIS_2019 image patches and annotations from PANGAEA.

PANGAEA serves this dataset's binary files individually at

    https://download.pangaea.de/dataset/980773/files/<filename>

The bundled allfiles.zip is NOT public: it answers 401 with
`WWW-Authenticate: Bearer realm="https://www.pangaea.de/user/login.php"`.
So this module pulls the open per-file endpoint instead. If you download
allfiles.zip yourself and unpack it into data/raw/patches/, this module will
simply find nothing left to do.

Every filename comes from DARTIS_2019.tab, never guessed — the endpoint answers
500, not 404, for names that don't exist, so guessing is indistinguishable from
a server fault.

Honouring CLAUDE.md rule 3 (data/raw is read-only): we only ever create files
that are missing, never overwrite or modify one already on disk. Each file is
written to a .part temporary and renamed on completion, so an interrupted run
never leaves a truncated file that a later run would mistake for complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import os
import random
import stat
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from load_tab import REPO_ROOT, SUBSETS, load_tab, patch_frame

PANGAEA_DATASET = 980773
FILE_URL = f"https://download.pangaea.de/dataset/{PANGAEA_DATASET}/files/{{name}}"
USER_AGENT = "slick-check/0.1 (SIH26143 research prototype; contact via repo)"

DEFAULT_DEST = REPO_ROOT / "data" / "raw" / "patches"
# ~20 ow, ~10 oc, ~20 nw, ~10 nc: enough to eyeball every subset, with the
# no-oil half spread across look-alike clusters rather than clumped in one.
DEFAULT_SAMPLE = {"ow": 20, "oc": 10, "nw": 20, "nc": 10}


def file_names(df: pd.DataFrame, jpg: bool = True, xml: bool = True) -> list[str]:
    """Every distinct file referenced by the table. No-oil rows have no xml."""
    names: set[str] = set()
    if jpg:
        names |= set(df["jpg_file"].dropna())
    if xml:
        names |= set(df["xml_file"].dropna())
    return sorted(names)


def _spread_over_clusters(pool: pd.DataFrame, n: int, rng: random.Random) -> pd.DataFrame:
    """Round-robin across look-alike clusters so a sample shows several types."""
    groups = {}
    for cid, g in pool.groupby("cluster_id"):
        idx = list(g.index)
        rng.shuffle(idx)
        groups[cid] = idx
    order = sorted(groups)
    chosen: list = []
    while len(chosen) < n and any(groups[c] for c in order):
        for cid in order:
            if len(chosen) >= n:
                break
            if groups[cid]:
                chosen.append(groups[cid].pop())
    return pool.loc[chosen]


def sample_patches(
    df: pd.DataFrame, counts: dict[str, int] | None = None, seed: int = 13
) -> pd.DataFrame:
    """A deterministic stratified patch sample, one row per patch.

    Oil subsets are sampled uniformly; no-oil subsets are spread over their
    clusters. Seeded so the renderer and the downloader agree on the same set
    without passing a manifest between them.
    """
    counts = counts or DEFAULT_SAMPLE
    patches = patch_frame(df)
    rng = random.Random(seed)
    picked = []
    for subset in SUBSETS:
        n = counts.get(subset, 0)
        if n <= 0:
            continue
        pool = patches[patches["subset"] == subset]
        if pool.empty:
            continue
        if subset.startswith("n"):
            picked.append(_spread_over_clusters(pool, n, rng))
        else:
            idx = rng.sample(list(pool.index), min(n, len(pool)))
            picked.append(pool.loc[sorted(idx)])
    return pd.concat(picked).sort_values(["subset", "jpg_file"])


def _fetch_one(name: str, dest: Path, timeout: float, retries: int, delay: float):
    target = dest / name
    if target.exists() and target.stat().st_size > 0:
        return name, "skipped", target.stat().st_size

    req = urllib.request.Request(FILE_URL.format(name=name), headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            if delay:
                time.sleep(delay)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise OSError("empty response body")
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(target)
            return name, "downloaded", len(data)
        except (urllib.error.URLError, OSError) as exc:
            if attempt == retries - 1:
                return name, f"failed ({exc})", 0
            time.sleep(2**attempt)
    return name, "failed", 0


def download(
    names: list[str],
    dest: Path = DEFAULT_DEST,
    workers: int = 4,
    delay: float = 0.1,
    timeout: float = 60.0,
    retries: int = 3,
) -> Counter:
    """Fetch every name into dest, skipping what is already there.

    Resumable by construction: a name already on disk with a non-zero size is
    skipped, so re-running after an interruption fetches only the remainder.
    Concurrency stays modest and every request sleeps `delay` first -- this is a
    public research server and the full set is ~5,000 files.
    """
    dest.mkdir(parents=True, exist_ok=True)
    tally: Counter = Counter()
    failures: list[str] = []
    started = time.time()
    total = len(names)

    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_fetch_one, n, dest, timeout, retries, delay) for n in names]
        for i, job in enumerate(futures.as_completed(jobs), start=1):
            name, status, size = job.result()
            key = status.split(" (")[0]
            tally[key] += 1
            tally[f"bytes_{key}"] += size
            if key == "failed":
                failures.append(f"{name}: {status}")
            if i % 200 == 0 or i == total:
                elapsed = time.time() - started
                rate = i / elapsed if elapsed else 0.0
                eta = (total - i) / rate if rate else 0.0
                print(
                    f"  {i}/{total} ({i / total:5.1%})  "
                    f"got={tally['downloaded']} skip={tally['skipped']} fail={tally['failed']}  "
                    f"{tally['bytes_downloaded'] / 1e6:6.0f} MB  {rate:4.1f}/s  "
                    f"elapsed {elapsed / 60:.1f}m  eta {eta / 60:.1f}m",
                    flush=True,
                )

    if failures:
        print(f"\n  {len(failures)} failures:")
        for f in failures[:20]:
            print(f"    {f}")
        if len(failures) > 20:
            print(f"    ... and {len(failures) - 20} more")
    return tally


def verify_against_tab(names: list[str], dest: Path) -> bool:
    """Reconcile what is on disk against the filename list from the .tab.

    The .tab is the authority on which files exist. The endpoint answers 500,
    not 404, for a name that does not exist, so a guessed name is
    indistinguishable from a server fault -- every name checked here came from
    the table.
    """
    expected = set(names)
    files = [p for p in dest.glob("*") if p.is_file()]
    on_disk = {p.name for p in files if p.suffix != ".part"}
    missing = sorted(expected - on_disk)
    unexpected = sorted(on_disk - expected)
    zero = sorted(p.name for p in files if p.stat().st_size == 0)
    parts = sorted(p.name for p in files if p.suffix == ".part")

    print()
    print("=" * 78)
    print("VERIFY AGAINST .tab FILENAME LIST")
    print("=" * 78)
    print(f"  expected from .tab : {len(expected)}")
    print(f"  present on disk    : {len(expected & on_disk)}")
    print(f"  total size         : {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")
    ok = True
    for label, items in [
        ("missing", missing),
        ("unexpected (not in .tab)", unexpected),
        ("zero-byte", zero),
        ("leftover .part", parts),
    ]:
        print(f"  {label:<26} {'OK' if not items else f'{len(items)} FOUND'}")
        if items:
            ok = False
            for item in items[:10]:
                print(f"      {item}")
            if len(items) > 10:
                print(f"      ... and {len(items) - 10} more")
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def set_readonly(dest: Path, lock: bool) -> tuple[int, int]:
    """Set or clear the read-only attribute on every file in dest.

    On Windows this attribute lives in the file's MFT record, which every
    hardlink to that file shares. Locking data/raw/patches therefore also
    protects the hardlinks under data/yolo/images -- one operation covers both
    paths, which is exactly the in-place corruption we want to prevent.

    The flip side: Windows refuses to DELETE a read-only file, so
    to_yolo.py --clean cannot remove those links while the lock is on. Rebuild
    with --unlock, re-run the conversion, then --lock again. Clearing the
    attribute automatically inside the converter would silently unprotect the
    raw data, because it is the same inode.
    """
    changed = unchanged = 0
    target = stat.S_IREAD if lock else stat.S_IREAD | stat.S_IWRITE
    for path in sorted(dest.glob("*")):
        if not path.is_file():
            continue
        writable = bool(path.stat().st_mode & stat.S_IWRITE)
        if writable == (not lock):
            unchanged += 1
            continue
        os.chmod(path, target)
        changed += 1
    return changed, unchanged


def main() -> None:
    ap = argparse.ArgumentParser(description="Download DARTIS_2019 patches from PANGAEA.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="fetch every file in the table")
    mode.add_argument("--sample", action="store_true", help="fetch the stratified preview sample")
    mode.add_argument("--verify", action="store_true", help="reconcile disk against the .tab list")
    mode.add_argument("--lock", action="store_true", help="make data/raw/patches read-only")
    mode.add_argument("--unlock", action="store_true", help="clear read-only so the tree can be rebuilt")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--delay", type=float, default=0.1, help="seconds before each request")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = ap.parse_args()

    if args.lock or args.unlock:
        changed, unchanged = set_readonly(args.dest, lock=args.lock)
        what = "read-only" if args.lock else "writable"
        print(f"{args.dest}\n  {changed} files set {what}, {unchanged} already {what}")
        if args.lock:
            print("  hardlinks under data/yolo/images share the inode and are protected too.")
            print("  to rebuild: fetch.py --unlock -> to_yolo.py --clean -> fetch.py --lock")
        return

    df = load_tab()
    if args.verify:
        raise SystemExit(0 if verify_against_tab(file_names(df), args.dest) else 1)

    if args.all:
        subset_df = df
        label = "full dataset"
    else:
        chosen = sample_patches(df, seed=args.seed)
        subset_df = df[df["jpg_file"].isin(set(chosen["jpg_file"]))]
        label = f"stratified sample of {len(chosen)} patches"
        print("Sample composition:")
        for s in SUBSETS:
            rows = chosen[chosen["subset"] == s]
            if rows.empty:
                continue
            extra = ""
            if s.startswith("n"):
                extra = f"  clusters: {', '.join(sorted(rows['cluster_id'].unique()))}"
            print(f"  {s}: {len(rows)} patches{extra}")
        oil_rows = subset_df[subset_df["has_oil"]]
        if not oil_rows.empty:
            hist = Counter(oil_rows.groupby("jpg_file").size().values)
            print(f"  oil objects per sampled patch: {dict(sorted(hist.items()))}")

    names = file_names(subset_df)
    present = sum(1 for n in names if (args.dest / n).exists())
    print(f"\n{label}: {len(names)} files, {present} already present, {len(names) - present} to fetch")

    if args.dry_run:
        for n in names[:40]:
            print(f"    {n}")
        if len(names) > 40:
            print(f"    ... and {len(names) - 40} more")
        return

    tally = download(names, dest=args.dest, workers=args.workers, delay=args.delay)

    print()
    print("=" * 78)
    print("DOWNLOAD SUMMARY")
    print("=" * 78)
    print(f"  fetched : {tally['downloaded']:>6}   {tally['bytes_downloaded'] / 1e9:.2f} GB")
    print(f"  skipped : {tally['skipped']:>6}   {tally['bytes_skipped'] / 1e9:.2f} GB already on disk")
    print(f"  failed  : {tally['failed']:>6}")
    print(f"  dest    : {args.dest}")

    ok = verify_against_tab(file_names(df), args.dest) if args.all else True
    if tally["failed"] or not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
