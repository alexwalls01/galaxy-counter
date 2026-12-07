"""
Build the survey2zarray survey stores (one per survey and band) and the dataset store.

The survey stores are built in copy mode with no resolution, so no close pairs are merged. The
dataset store is bucketed by split, so its rows are not in id order.

    python -m galaxy_counter.s2z.build_stores survey --fits-dir <fits> --store-dir <survey stores>
    python -m galaxy_counter.s2z.build_stores dataset --store-dir <survey stores> \
        --catalogue <catalogue.fits> --out <dataset store>
"""

import argparse
import sys
import time
from pathlib import Path

from galaxy_counter.s2z import CUTOUT_ARCSEC, MARGIN_PX, SURVEY_BANDS, survey_store_names


def fits_files(fits_dir: Path, survey: str) -> list[str]:
    files = sorted(str(p) for p in (Path(fits_dir) / survey).glob("*/*/*.fits"))
    if not files:
        sys.exit(f"No FITS files under {Path(fits_dir) / survey}/<band>/<group>/")
    return files


def build_survey(args):
    from survey2zarray.stores.survey_store.build import build_survey_store

    store_dir = Path(args.store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    for survey in args.surveys:
        files = fits_files(Path(args.fits_dir), survey)
        bands = SURVEY_BANDS[survey]
        if len(files) % len(bands):
            sys.exit(f"{len(files)} {survey} files is not a whole number of galaxies x {len(bands)} bands")
        print(f"{survey}: {len(files)} files ({len(files) // len(bands)} galaxies x {len(bands)} bands)", flush=True)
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)

    s = sub.add_parser("survey", help="FITS files -> one survey store per survey and band")
    s.add_argument("--fits-dir", required=True, help="--out-dir of galaxy_counter.s2z.fits_tiles")
    s.add_argument("--store-dir", required=True, help="Folder for the survey stores")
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

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
