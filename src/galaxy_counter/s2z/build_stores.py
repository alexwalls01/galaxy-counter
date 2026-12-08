"""
Build the survey2zarray survey stores (one per survey and band) from the coadds, and the dataset store.

The survey stores are built in copy mode with no resolution, so no close pairs are merged, and with
no blank value, so Legacy's zero (no data) pixels are served as zeros, as in the HF cutouts. The
dataset store is bucketed by split, so its rows are not in id order. Galaxies whose disc isn't
fully covered in every band are left out by survey2zarray; 'coverage' lists them for
catalogue --drop-ids.

    python -m galaxy_counter.s2z.build_stores survey --coadds-dir <coadds> --store-dir <survey stores> \
        [--catalogue <catalogue.fits>]
    python -m galaxy_counter.s2z.build_stores dataset --store-dir <survey stores> \
        --catalogue <catalogue.fits> --out <dataset store>
    python -m galaxy_counter.s2z.build_stores coverage --dataset-store <dataset store> --out <unserved.csv>
    python -m galaxy_counter.s2z.build_stores subset --metadata <metadata.parquet> --n-patches 3 --out <drop.csv>
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from galaxy_counter.s2z import CUTOUT_ARCSEC, MARGIN_PX, SURVEY_BANDS, survey_store_names
from galaxy_counter.s2z.coadds import hsc_tile_of, legacy_brick_of

# Coadd file name -> (tile, band), as galaxy_counter.s2z.coadds names them
FILE_PATTERN = {"hsc": re.compile(r"calexp-HSC-([A-Z])-(\d+-\d+,\d+)\.fits"),
                "legacy": re.compile(r"legacysurvey-(\d{4}[pm]\d{3})-image-([a-z])\.fits\.fz")}
UNSERVED = 10  # exit status of 'coverage' when some galaxies aren't served


def coadd_files(coadds_dir: Path, survey: str, tiles=None) -> list[str]:
    """The survey's coadds, optionally only those of the given tiles."""
    files = []
    for path in sorted((Path(coadds_dir) / survey).glob("*/*")):
        m = FILE_PATTERN[survey].fullmatch(path.name)
        if not m:
            continue
        tile = m.group(2) if survey == "hsc" else m.group(1)
        if tiles is None or tile in tiles:
            files.append(str(path))
    if not files:
        sys.exit(f"No {survey} coadds under {Path(coadds_dir) / survey}/<band>/")
    return files


def catalogue_tiles(catalogue: str) -> dict[str, set]:
    """The HSC patches and Legacy bricks holding the catalogue's galaxies."""
    from astropy.io import fits

    with fits.open(catalogue) as h:
        hsc = pd.Series(np.asarray(h[1].data["hsc_object_id"]).astype(np.int64))
        legacy = pd.Series(np.asarray(h[1].data["legacysurvey_object_id"]).astype(str))
    return {"hsc": set(hsc_tile_of(hsc)), "legacy": set(legacy_brick_of(legacy))}


def build_survey(args):
    from survey2zarray.stores.survey_store.build import build_survey_store

    store_dir = Path(args.store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    tiles = catalogue_tiles(args.catalogue) if args.catalogue else {}
    for survey in args.surveys:
        files = coadd_files(Path(args.coadds_dir), survey, tiles.get(survey))
        print(f"{survey}: {len(files)} files", flush=True)
        t0 = time.time()
        built = build_survey_store(files, store_dir / survey, mode="copy", max_workers=args.workers,
                                   resume=args.resume)
        expected = set(survey_store_names(survey))
        if set(built) != expected:
            sys.exit(f"Expected survey stores {sorted(expected)}, got {sorted(built)}")
        print(f"{survey}: built {sorted(built)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def build_dataset(args):
    from survey2zarray.stores.dataset_store.build import build_dataset_store

    names = [name for survey in SURVEY_BANDS for name in survey_store_names(survey)]
    paths = [Path(args.store_dir) / name for name in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        sys.exit(f"Missing survey stores: {missing} (run the 'survey' step)")
    t0 = time.time()
    build_dataset_store(paths, args.catalogue, args.cutout_arcsec, args.out, survey_names=names,
                        margin_px=MARGIN_PX, resume=args.resume, bucket_by=["split"])
    print(f"Built {args.out} in {(time.time() - t0) / 60:.1f} min", flush=True)


def coverage(args):
    from survey2zarray.stores.dataset_store import DatasetStore

    store = DatasetStore.open(args.dataset_store)
    ids = np.asarray(store.source_id).astype(np.int64)
    rows = np.arange(len(ids))
    unserved = pd.DataFrame({"id": ids})
    for survey in store.surveys:
        covered = store.survey(survey).index_map
        unserved[survey] = [r not in covered for r in rows]
    unserved = unserved[unserved[store.surveys].any(axis=1)]
    print(f"{len(ids)} galaxies in {args.dataset_store}; not served by every survey: {len(unserved)}")
    for survey in store.surveys:
        if unserved[survey].any():
            print(f"  {survey}: {int(unserved[survey].sum())}")
    # Keep the ids of earlier runs, so a rebuilt catalogue still leaves them out
    out = Path(args.out)
    found = len(unserved)
    if out.exists():
        unserved = pd.concat([pd.read_csv(out), unserved]).drop_duplicates("id", keep="last")
    unserved.sort_values("id").to_csv(out, index=False)
    print(f"Wrote {out} ({len(unserved)} galaxies)")
    if found:
        sys.exit(UNSERVED)


def subset(args):
    """Drop list for a test run: every galaxy outside the n HSC patches with the most galaxies."""
    meta = pd.read_parquet(args.metadata, columns=["abs_index", "hsc_object_id"])
    tile = hsc_tile_of(meta["hsc_object_id"])
    top = tile.value_counts().head(args.n_patches)
    drop = meta.loc[~tile.isin(top.index), ["abs_index"]].rename(columns={"abs_index": "id"})
    drop.to_csv(args.out, index=False)
    print(f"Test subset: {len(meta) - len(drop)} galaxies in HSC patches {list(top.index)}; "
          f"wrote the other {len(drop)} to {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)

    s = sub.add_parser("survey", help="Coadds -> one survey store per survey and band")
    s.add_argument("--coadds-dir", required=True, help="--out-dir of galaxy_counter.s2z.coadds")
    s.add_argument("--store-dir", required=True, help="Folder for the survey stores")
    s.add_argument("--catalogue", default=None, help="Only use the tiles holding this catalogue's galaxies")
    s.add_argument("--surveys", nargs="+", default=list(SURVEY_BANDS), choices=list(SURVEY_BANDS))
    s.add_argument("--workers", type=int, default=None, help="Header readers (survey2zarray's default if unset)")
    s.add_argument("--resume", action="store_true", help="Continue an interrupted build")
    s.set_defaults(func=build_survey)

    d = sub.add_parser("dataset", help="Survey stores + catalogue -> dataset store")
    d.add_argument("--store-dir", required=True, help="Folder holding the survey stores")
    d.add_argument("--catalogue", required=True, help="Catalogue from galaxy_counter.s2z.catalogue (.fits)")
    d.add_argument("--out", required=True, help="Dataset store to write")
    d.add_argument("--cutout-arcsec", type=float, default=CUTOUT_ARCSEC,
                   help=f"Largest square the store serves (default {CUTOUT_ARCSEC}; see galaxy_counter.s2z)")
    d.add_argument("--resume", action="store_true", help="Continue an interrupted build")
    d.set_defaults(func=build_dataset)

    c = sub.add_parser("coverage", help=f"List the galaxies not served by every survey (exit {UNSERVED} if any)")
    c.add_argument("--dataset-store", required=True)
    c.add_argument("--out", required=True, help="CSV of ids, merged with an existing one")
    c.set_defaults(func=coverage)

    t = sub.add_parser("subset", help="Drop list for a test run on a few HSC patches")
    t.add_argument("--metadata", required=True)
    t.add_argument("--n-patches", type=int, required=True)
    t.add_argument("--out", required=True)
    t.set_defaults(func=subset)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
