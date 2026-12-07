"""
Write the Hugging Face HSC x Legacy cutouts as one FITS file per galaxy and band, with a north-up
TAN WCS centred on the galaxy, for building survey stores. Fails if any cutout has non-finite pixels
inside the disc survey2zarray stores (it would drop that galaxy). Finished shards are skipped.

    python -m galaxy_counter.s2z.fits_tiles --shard-dir <xmatch>/data --metadata metadata.parquet --out-dir <fits>
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from galaxy_counter.s2z import (
    CUTOUT_ARCSEC,
    HF_BANDS,
    HF_IMAGE_COLUMN,
    INSTRUMENT,
    MARGIN_PX,
    PIXEL_SCALE_ARCSEC,
    SURVEY_BANDS,
    TELESCOPE,
    TILE_PIXELS,
    ZEROPOINT,
)

BYTES_REPR_RE = re.compile(r"""^b(['"])(.*)\1$""")
DONE_DIR = "_done"
SUMMARY = "fits_tiles_summary.json"


def tile_path(out_dir: Path, survey: str, band: str, abs_index: int) -> Path:
    return Path(out_dir) / survey / band / f"{abs_index // 1000:03d}" / f"{abs_index:06d}.fits"


def tile_header(survey: str, band: str, ra: float, dec: float, psf_fwhm: float, abs_index: int):
    """North-up TAN header centred on (ra, dec)."""
    from astropy.io import fits

    scale = PIXEL_SCALE_ARCSEC[survey] / 3600.0
    centre = (TILE_PIXELS + 1) / 2.0  # 1-based
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CUNIT1"], h["CUNIT2"] = "deg", "deg"
    h["CRVAL1"], h["CRVAL2"] = float(ra), float(dec)
    h["CRPIX1"], h["CRPIX2"] = centre, centre
    h["CD1_1"], h["CD1_2"] = -scale, 0.0
    h["CD2_1"], h["CD2_2"] = 0.0, scale
    h["RADESYS"] = "ICRS"
    h["BAND"] = (band, "filter")
    h["MAGZERO"] = (ZEROPOINT[survey], "AB magnitude zeropoint of the pixel values")
    h["TELESCOP"] = TELESCOPE[survey]
    h["INSTRUME"] = INSTRUMENT[survey]
    if np.isfinite(psf_fwhm):
        h["PSFFWHM"] = (float(psf_fwhm), "[arcsec] PSF FWHM of this cutout (cross-match)")
    h["ABSINDEX"] = (int(abs_index), "row of the HF cross-match (galaxy id)")
    h["ORIGIN"] = "Smith42/legacysurvey_hsc_crossmatched"
    h["COMMENT"] = "WCS reconstructed: north-up TAN centred on the Legacy DR10 coordinates"
    return h


def disc_masks(cutout_arcsec: float) -> dict:
    """Per survey, the tile pixels inside the disc survey2zarray stores."""
    from survey2zarray.stores.dataset_store.geometry import disc_diameter, disc_mask, edge_padding_for

    coarsest = max(PIXEL_SCALE_ARCSEC.values())
    diameter = disc_diameter(cutout_arcsec, edge_padding_for(coarsest, MARGIN_PX))
    masks = {}
    for survey, scale in PIXEL_SCALE_ARCSEC.items():
        need = diameter / 2 / scale + MARGIN_PX
        if need > TILE_PIXELS / 2:
            sys.exit(f"A {cutout_arcsec}\" cutout needs a disc of {diameter:.2f}\" which with its margin "
                     f"doesn't fit in the {TILE_PIXELS} px {survey} tiles; use a smaller --cutout-arcsec")
        c = (TILE_PIXELS - 1) / 2.0
        masks[survey] = disc_mask((TILE_PIXELS, TILE_PIXELS), (scale, scale), diameter, centre=(c, c))
    return masks, diameter


def read_shard(path: Path):
    """Images (n, bands, 160, 160), PSF FWHM (n, bands) per survey, and Legacy ids of one shard."""
    import pyarrow.parquet as pq

    cols = []
    for survey in ("hsc", "legacy"):
        cols += [f"{HF_IMAGE_COLUMN[survey]}.{x}" for x in ("band", "flux", "psf_fwhm")]
    t = pq.read_table(path, columns=cols + ["legacysurvey_object_id"])
    n = t.num_rows
    images, psf = {}, {}
    for k, survey in enumerate(("hsc", "legacy")):
        bands = HF_BANDS[survey]
        got = {tuple(b) for b in t.column(3 * k).to_pylist()}
        if got != {bands}:
            raise ValueError(f"{path.name}: unexpected {survey} band order {got}, expected {bands}")
        c = len(bands)
        flux = t.column(3 * k + 1).combine_chunks().flatten().flatten().flatten().to_numpy(zero_copy_only=False)
        images[survey] = flux.reshape(n, c, TILE_PIXELS, TILE_PIXELS).astype(np.float32, copy=False)
        psf[survey] = t.column(3 * k + 2).combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(n, c)
    ids = t.column(6).to_pandas().astype(str).str.replace(BYTES_REPR_RE, r"\2", regex=True).to_numpy()
    return images, psf, ids


def write_shard(shard: str, row0: int, n_rows: int, ids, ra, dec, out_dir: str, cutout_arcsec: float):
    """Write the first n_rows galaxies of a shard; returns non-finite counts per band."""
    from astropy.io import fits

    images, psf, shard_ids = read_shard(Path(shard))
    if len(shard_ids) < n_rows or not np.array_equal(shard_ids[:n_rows], np.asarray(ids, dtype=str)):
        raise ValueError(f"{Path(shard).name}: Legacy IDs don't match metadata rows {row0}-{row0 + n_rows - 1}; "
                         "images would be misaligned")
    masks, _ = disc_masks(cutout_arcsec)
    counts = {}
    for survey, bands in SURVEY_BANDS.items():
        for b, band in enumerate(bands):
            bad_any = bad_disc = 0
            for i in range(n_rows):
                img = images[survey][i, b]
                finite = np.isfinite(img)
                if not finite.all():
                    bad_any += 1
                    bad_disc += int((~finite & masks[survey]).any())
                abs_index = row0 + i
                path = tile_path(Path(out_dir), survey, band, abs_index)
                path.parent.mkdir(parents=True, exist_ok=True)
                hdr = tile_header(survey, band, ra[i], dec[i], psf[survey][i, b], abs_index)
                fits.PrimaryHDU(data=img, header=hdr).writeto(path, overwrite=True)
            counts[f"{survey}_{band}"] = {"nonfinite_rows": bad_any, "nonfinite_in_disc_rows": bad_disc}
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard-dir", required=True, help="Directory with the cross-match's train-*.parquet")
    p.add_argument("--metadata", required=True, help="metadata.parquet (abs_index, ra, dec, legacysurvey_object_id)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cutout-arcsec", type=float, default=CUTOUT_ARCSEC,
                   help=f"Square side the dataset store will serve (for the disc check; default {CUTOUT_ARCSEC})")
    p.add_argument("--workers", type=int, default=8, help="Shards written in parallel")
    p.add_argument("--overwrite", action="store_true", help="Rewrite shards already marked done")
    args = p.parse_args()

    import pyarrow.parquet as pq

    out_dir = Path(args.out_dir)
    done_dir = out_dir / DONE_DIR
    done_dir.mkdir(parents=True, exist_ok=True)
    _, diameter = disc_masks(args.cutout_arcsec)

    meta = pd.read_parquet(args.metadata, columns=["abs_index", "ra", "dec", "legacysurvey_object_id"])
    meta = meta.sort_values("abs_index").reset_index(drop=True)
    n = len(meta)
    if not np.array_equal(meta["abs_index"].to_numpy(), np.arange(n)):
        sys.exit("metadata abs_index is not 0..N-1; was it built from a contiguous prefix of shards?")
    if meta[["ra", "dec"]].isna().any().any():
        sys.exit("metadata has rows without coordinates")
    ids = meta["legacysurvey_object_id"].astype(str).to_numpy()
    ra, dec = meta["ra"].to_numpy(np.float64), meta["dec"].to_numpy(np.float64)

    jobs, row = [], 0
    for shard in sorted(Path(args.shard_dir).glob("train-*.parquet")):
        if row >= n:
            break
        m = min(pq.ParquetFile(shard).metadata.num_rows, n - row)
        jobs.append((shard, row, m))
        row += m
    if row != n:
        sys.exit(f"Only {row}/{n} galaxies found in {args.shard_dir}; missing shards?")
    print(f"{n} galaxies in {len(jobs)} shards -> {out_dir} "
          f"(disc {diameter:.2f}\" for {args.cutout_arcsec}\" cutouts)", flush=True)

    todo = [j for j in jobs if args.overwrite or not (done_dir / f"{j[0].stem}.json").exists()]
    print(f"{len(jobs) - len(todo)} shards already done, {len(todo)} to write", flush=True)
    t0, written = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(write_shard, str(shard), row0, m, ids[row0:row0 + m], ra[row0:row0 + m],
                        dec[row0:row0 + m], str(out_dir), args.cutout_arcsec): (shard, row0, m)
            for shard, row0, m in todo
        }
        for fut in as_completed(futures):
            shard, row0, m = futures[fut]
            counts = fut.result()
            (done_dir / f"{shard.stem}.json").write_text(
                json.dumps({"shard": shard.name, "first_row": row0, "rows": m, "nonfinite": counts}))
            written += m
            rate = written / (time.time() - t0)
            print(f"  {shard.name}: rows {row0}-{row0 + m - 1} ({written}/{sum(j[2] for j in todo)}, "
                  f"{rate:.0f} galaxies/s)", flush=True)

    # Summary over all shards, including earlier runs
    totals = {}
    for shard, row0, m in jobs:
        rec = json.loads((done_dir / f"{shard.stem}.json").read_text())
        if rec["first_row"] != row0 or rec["rows"] != m:
            sys.exit(f"{shard.name} was written for rows {rec['first_row']}+{rec['rows']}, now {row0}+{m}; "
                     "rerun with --overwrite")
        for key, c in rec["nonfinite"].items():
            t = totals.setdefault(key, {"nonfinite_rows": 0, "nonfinite_in_disc_rows": 0})
            for k in t:
                t[k] += c[k]
    summary = {"n_galaxies": n, "n_shards": len(jobs), "cutout_arcsec": args.cutout_arcsec,
               "disc_diameter_arcsec": diameter, "nonfinite": totals}
    print(json.dumps(summary, indent=2))
    bad = {k: v["nonfinite_in_disc_rows"] for k, v in totals.items() if v["nonfinite_in_disc_rows"]}
    if bad:
        (out_dir / f"FAILED_{SUMMARY}").write_text(json.dumps(summary, indent=2))
        sys.exit(f"Non-finite pixels inside the stored disc for {bad} galaxies: survey2zarray would drop them, "
                 "so the dataset store would no longer match the HDF5 pipeline")
    (out_dir / f"FAILED_{SUMMARY}").unlink(missing_ok=True)
    (out_dir / SUMMARY).write_text(json.dumps(summary, indent=2))
    print(f"Done: {n} galaxies x {sum(len(b) for b in SURVEY_BANDS.values())} bands in {out_dir}")


if __name__ == "__main__":
    main()
