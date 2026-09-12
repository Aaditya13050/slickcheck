"""Fetch Sentinel-1 GRD scenes from the Copernicus Data Space Ecosystem.

Credentials come from the environment (CDSE_USERNAME / CDSE_PASSWORD), loaded
from a gitignored .env at the repo root. They are never logged, echoed, or
written anywhere. Neither is the bearer token.

Only the parts of a product we actually need are downloaded, via the OData
Nodes API: the VV measurement GeoTIFF plus the calibration and noise LUTs from
annotation/calibration/. A full IW GRDH product is 1-2 GB, and roughly half of
that is the VH band DARTIS explicitly excluded, so pulling nodes rather than
the whole zip saves most of the transfer.

CDSE redirects downloads to a different host, and requests drops the
Authorization header across hosts (correctly -- it is a credential-leak
guard). So redirects are followed manually, re-attaching the header on each
hop, rather than by disabling that protection.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.parse
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEST = REPO_ROOT / "data" / "raw" / "scenes"
ENV_FILE = REPO_ROOT / ".env"

ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1"
TOKEN_URL = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
             "/protocol/openid-connect/token")

# Deliberate targets: Eastern Mediterranean as the control (same water DARTIS
# was built from), Kerala as the deployment area.
AREAS = {
    "medit-israel": (34.2, 32.3, "E Mediterranean off Israel - DARTIS control"),
    "medit-nile": (31.5, 31.8, "E Mediterranean Nile delta - DARTIS control"),
    "kerala-kochi": (76.0, 9.9, "Kerala, off Kochi"),
    "kerala-kozhikode": (75.4, 11.3, "Kerala, off Kozhikode"),
    "kerala-alappuzha": (76.1, 9.3, "Kerala, off Alappuzha"),
    # Caroline Bezengi grounding, Al Qibliyah / Hallaniyat Is., southern Oman.
    # Slick reported 26 Jul - 4 Aug 2026, reported reaching ~600 km2 by 4 Aug.
    "oman-hallaniyat": (55.70, 17.50, "Oman, Hallaniyat Is. - documented spill"),
}


# Documented Mediterranean spills with independent ground truth: each was
# reported publicly AND confirmed in Copernicus Sentinel-1 imagery, so these are
# a real external check that DARTIS cannot provide. "picks" are acquisition
# timestamps chosen from the incident window.
INCIDENTS = {
    "baniyas-2021": {
        "lon": 35.93, "lat": 35.18,
        "label": "Baniyas, Syria - 12,000 t power plant leak, Copernicus imaged 24-25 Aug",
        "since": "2021-08-23T00:00:00.000Z", "until": "2021-09-06T00:00:00.000Z",
        "picks": ["20210824T034317", "20210824T153302", "20210825T033420",
                  "20210829T154117", "20210831T033514", "20210905T034318"],
    },
    "corsica-2018": {
        "lon": 9.45, "lat": 43.25,
        "label": "Ulysse / CSL Virginia collision - 600 t, 3 nm slick N of Cap Corse",
        "since": "2018-10-07T00:00:00.000Z", "until": "2018-10-16T00:00:00.000Z",
        "picks": ["20181008T052742", "20181009T171427"],
    },
    "israel-2021": {
        "lon": 34.50, "lat": 32.60,
        "label": "Israel/Lebanon tar spill - 12 apparent slicks reported",
        "since": "2021-02-09T00:00:00.000Z", "until": "2021-02-21T00:00:00.000Z",
        "picks": ["20210212T154109", "20210213T034359"],
    },
}


def load_env(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_token() -> str:
    load_env()
    user = os.environ.get("CDSE_USERNAME")
    pwd = os.environ.get("CDSE_PASSWORD")
    if not user or not pwd:
        raise SystemExit("CDSE_USERNAME / CDSE_PASSWORD not set (expected in .env)")
    r = requests.post(TOKEN_URL, data={
        "client_id": "cdse-public", "username": user, "password": pwd,
        "grant_type": "password"}, timeout=60)
    if r.status_code != 200:
        # Deliberately does not include the response body: it can echo the request.
        raise SystemExit(f"CDSE auth failed with HTTP {r.status_code}")
    return r.json()["access_token"]


def search(lon: float, lat: float, since: str, top: int = 10, until: str | None = None) -> list[dict]:
    flt = (
        "Collection/Name eq 'SENTINEL-1' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') and "
        f"ContentDate/Start gt {since} and "
        + (f"ContentDate/Start lt {until} and " if until else "") + "contains(Name,'GRDH') and contains(Name,'IW')"
    )
    url = ODATA + "/Products?" + urllib.parse.urlencode(
        {"$filter": flt, "$top": str(top), "$orderby": "ContentDate/Start desc"})
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.json().get("value", [])


def _get(url: str, token: str, stream: bool = False):
    """GET following redirects by hand so the bearer survives the host change."""
    headers = {"Authorization": f"Bearer {token}"}
    for _ in range(10):
        r = requests.get(url, headers=headers, allow_redirects=False,
                         stream=stream, timeout=300)
        if r.status_code in (301, 302, 303, 307, 308):
            url = r.headers["Location"]
            continue
        return r
    raise SystemExit("too many redirects")


def nodes(pid: str, token: str, *parts: str) -> list[dict]:
    url = f"{ODATA}/Products({pid})" + "".join(f"/Nodes({p})" for p in parts) + "/Nodes"
    r = _get(url, token)
    r.raise_for_status()
    return r.json().get("result", [])


def download_node(pid: str, token: str, parts: tuple[str, ...], dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    skip (present): {dest.name}  {dest.stat().st_size / 1e6:.1f} MB")
        return dest
    url = f"{ODATA}/Products({pid})" + "".join(f"/Nodes({p})" for p in parts) + "/$value"
    r = _get(url, token, stream=True)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = int(r.headers.get("Content-Length", 0))
    done = 0
    with open(tmp, "wb") as fh:
        for chunk in r.iter_content(chunk_size=1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total and done % (64 << 20) < (1 << 20):
                print(f"      {done / 1e6:7.0f} / {total / 1e6:.0f} MB", flush=True)
    tmp.replace(dest)
    print(f"    got {dest.name}  {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def fetch_scene(product: dict, token: str, dest_root: Path, pol: str = "vv") -> Path | None:
    """Pull the VV measurement plus its calibration and noise LUTs."""
    name, pid = product["Name"], product["Id"]
    out = dest_root / name
    print(f"\n  {name}")

    try:
        meas = [n["Name"] for n in nodes(pid, token, name, "measurement")
                if n["Name"].endswith(".tiff") and f"-{pol}-" in n["Name"].lower()]
        ann = [n["Name"] for n in nodes(pid, token, name, "annotation")
               if n["Name"].endswith(".xml") and f"-{pol}-" in n["Name"].lower()]
        cal = [n["Name"] for n in nodes(pid, token, name, "annotation", "calibration")
               if n["Name"].endswith(".xml") and f"-{pol}-" in n["Name"].lower()]
    except Exception as exc:  # noqa: BLE001
        print(f"    node listing failed: {type(exc).__name__}: {exc}")
        return None

    if not meas:
        print(f"    no {pol.upper()} measurement found -- skipping")
        return None

    download_node(pid, token, (name, "measurement", meas[0]), out / "measurement" / meas[0])
    for a in ann:
        download_node(pid, token, (name, "annotation", a), out / "annotation" / a)
    for c in cal:
        download_node(pid, token, (name, "annotation", "calibration", c),
                      out / "annotation" / "calibration" / c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Sentinel-1 GRD scenes from CDSE.")
    ap.add_argument("--areas", nargs="+", default=["medit-israel", "medit-nile"],
                    choices=sorted(AREAS), help="which target areas to pull")
    ap.add_argument("--per-area", type=int, default=1)
    ap.add_argument("--since", default="2026-08-01T00:00:00.000Z")
    ap.add_argument("--until", default=None, help="upper bound on acquisition time")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--search-only", action="store_true")
    ap.add_argument("--incidents", nargs="*", default=None,
                    help="download documented-spill scenes instead of an area sweep")
    args = ap.parse_args()

    token = None if args.search_only else get_token()
    if not args.search_only:
        print("authenticated with CDSE (token not shown)")

    if args.incidents is not None:
        chosen = args.incidents or sorted(INCIDENTS)
        for key in chosen:
            inc = INCIDENTS[key]
            print(f"\n=== {key}: {inc['label']} ===")
            found = search(inc['lon'], inc['lat'], inc['since'], top=60, until=inc['until'])
            found = [f for f in found if f['ContentDate']['Start'] < inc['until']
                     and '_COG' not in f['Name']]
            for stamp in inc['picks']:
                match = [f for f in found if stamp in f['Name']]
                if not match:
                    print(f"  !! no product for {stamp}")
                    continue
                if args.search_only:
                    print(f"  would fetch {match[0]['Name']}")
                else:
                    fetch_scene(match[0], token, args.dest)
        return

    for area in args.areas:
        lon, lat, label = AREAS[area]
        print(f"\n=== {area}: {label} ===")
        found = search(lon, lat, args.since, top=25)
        if args.until:
            found = [f for f in found if f['ContentDate']['Start'] < args.until]
        # Prefer the smaller COG variant: same SAFE layout, lighter measurement.
        found.sort(key=lambda p: (0 if "_COG" in p["Name"] else 1,
                                  -int(p.get("ContentLength", 0) == 0)))
        seen, picked = set(), []
        for p in found:
            stem = p["Name"].split("_COG")[0][:62]
            if stem in seen:
                continue
            seen.add(stem)
            picked.append(p)
            if len(picked) >= args.per_area:
                break
        for p in picked:
            print(f"  candidate {p['ContentDate']['Start'][:19]}  "
                  f"{p.get('ContentLength', 0) / 1e9:.2f} GB  {p['Name']}")
            if not args.search_only:
                fetch_scene(p, token, args.dest)

    if args.search_only:
        print("\n--search-only: nothing downloaded")


if __name__ == "__main__":
    sys.exit(main())
