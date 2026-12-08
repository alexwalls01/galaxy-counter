"""
Build the dataset store's catalogue: one row per galaxy with id (abs_index), ra, dec, split,
withheld, duplicate_group, exclude_from_training, neighbours nbr_0.. (ids, nearest first, -1 for
none) and their distances, and labels. Uses the same rules as the neighbours HDF5 file; the clean
rules are off by default (use them with --radius-arcmin inf). --drop-ids leaves galaxies out (e.g.
ones survey2zarray can't serve) after the split is drawn, so the others keep their split.

    python -m galaxy_counter.s2z.catalogue --metadata metadata.parquet --out catalogue.fits \
        --radius-arcmin inf --train-neighbours-from-train --exclude-overlap --withhold-provabgs --exclude-duplicates
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ARCMIN = np.deg2rad(1 / 60)
SPLIT_NAMES = ("train", "val", "test")
PAPER_RADIUS_ARCMIN = 3.0

# Field of view the model sees: 48 HSC px, or the zoomed centre 31 of 48 Legacy px
TRAIN_CROP = 48
HSC_PIXSCALE, LEGACY_PIXSCALE, LEGACY_ZOOM = 0.168, 0.262, 0.64
CUTOUT_ARCSEC_TRAINING = max(TRAIN_CROP * HSC_PIXSCALE, round(LEGACY_ZOOM * TRAIN_CROP) * LEGACY_PIXSCALE)  # 8.12"

NEIGHBOUR_PREFIX = "nbr_"
NEIGHBOUR_DIST_PREFIX = "nbr_dist_"


def neighbour_columns(k: int) -> list[str]:
    return [f"{NEIGHBOUR_PREFIX}{j}" for j in range(k)]


def find_neighbours(ra, dec, k, radius_arcmin, min_sep_arcsec):
    """K nearest other galaxies within radius (and beyond min_sep), nearest first, padded with -1."""
    from sklearn.neighbors import BallTree

    X = np.deg2rad(np.column_stack([dec, ra]))  # haversine expects (lat, lon)
    tree = BallTree(X, metric="haversine")
    # +2 leaves k candidates after dropping self and any exact duplicate
    dist, ind = tree.query(X, k=min(k + 2, len(X)))
    dist = dist / ARCMIN

    n = len(X)
    idx_out = np.full((n, k), -1, dtype=np.int64)
    dist_out = np.full((n, k), np.nan, dtype=np.float32)
    rows = np.arange(n)[:, None]
    keep = (ind != rows) & (dist <= radius_arcmin) & (dist >= min_sep_arcsec / 60)
    for i in range(n):
        sel = np.flatnonzero(keep[i])[:k]
        idx_out[i, : len(sel)] = ind[i, sel]
        dist_out[i, : len(sel)] = dist[i, sel]
    return idx_out, dist_out


def training_split(n, val_ratio, seed, batch_size, chunks_per_file):
    """
    Split per galaxy (0 train, 1 val, 2 test) as the released pipeline draws it: test is the last
    shard, val is random_split's share of the rest after seeding with seed.
    """
    import torch

    per_shard = batch_size * chunks_per_file
    n_shards = -(-n // per_shard)
    if n_shards < 2:
        sys.exit(f"{n} galaxies make only {n_shards} shard(s) of {per_shard}; need >= 2 for a test shard")
    n_train = (n_shards - 1) * per_shard
    split = np.zeros(n, dtype=np.int8)
    split[n_train:] = 2
    n_val = int(n_train * val_ratio)
    torch.manual_seed(seed)
    perm = torch.randperm(n_train).numpy()
    split[perm[n_train - n_val:]] = 1
    return split


def cutouts_overlap(ra0, dec0, ra, dec, side_arcsec):
    """True where north-up side_arcsec cutouts at (ra, dec) and (ra0, dec0) overlap."""
    dx = ((ra - ra0 + 180) % 360 - 180) * np.cos(np.deg2rad((dec + dec0) / 2)) * 3600
    dy = (dec - dec0) * 3600
    return (np.abs(dx) < side_arcsec) & (np.abs(dy) < side_arcsec)


def find_neighbours_clean(ra, dec, k, radius_arcmin, min_sep_arcsec, trained=None, overlap_arcsec=0.0):
    """
    find_neighbours, but skipping overlapping cutouts (overlap_arcsec > 0) and, for trained-on galaxies,
    galaxies that aren't trained on. The next nearest eligible galaxy is taken instead.
    """
    from sklearn.neighbors import BallTree

    X = np.deg2rad(np.column_stack([dec, ra]))
    tree = BallTree(X, metric="haversine")
    n = len(X)
    idx_out = np.full((n, k), -1, dtype=np.int64)
    dist_out = np.full((n, k), np.nan, dtype=np.float32)
    todo = np.arange(n)
    q = min(4 * k + 8, n)
    while len(todo):
        dist, ind = tree.query(X[todo], k=q)
        dist = dist / ARCMIN
        still = []
        for row, (d, j) in enumerate(zip(dist, ind)):
            i = todo[row]
            ok = (j != i) & (d <= radius_arcmin) & (d >= min_sep_arcsec / 60)
            if trained is not None and trained[i]:
                ok &= trained[j]
            if overlap_arcsec > 0:
                ok &= ~cutouts_overlap(ra[i], dec[i], ra[j], dec[j], overlap_arcsec)
            sel = np.flatnonzero(ok)[:k]
            # Too few so far: query more candidates next round
            if len(sel) < k and q < n and d[-1] <= radius_arcmin:
                still.append(i)
                continue
            idx_out[i, : len(sel)] = j[sel]
            dist_out[i, : len(sel)] = d[sel]
        todo = np.array(still, dtype=np.int64)
        q = min(q * 4, n)
    return idx_out, dist_out


def training_exclusions(meta, split, withhold_provabgs, exclude_duplicates):
    """(withheld, duplicate_group, exclude_from_training, trained) per galaxy."""
    n = len(meta)
    withheld = np.zeros(n, bool)
    if withhold_provabgs:
        col = "provabgs_sep_arcsec" if "provabgs_sep_arcsec" in meta else "LOG_MSTAR"
        withheld = meta[col].notna().to_numpy()
    group = np.full(n, -1, dtype=np.int64)
    dup_excluded = np.zeros(n, bool)
    if exclude_duplicates:
        hsc_id = pd.to_numeric(meta["hsc_object_id"]).to_numpy(np.int64)
        held_out = (split != 0) | withheld
        _, inv, cnt = np.unique(hsc_id, return_inverse=True, return_counts=True)
        dup = cnt[inv] > 1
        for g, rows in enumerate(pd.Series(np.flatnonzero(dup)).groupby(inv[dup]).apply(list)):
            rows = np.array(rows)
            group[rows] = g
            free = rows[(split[rows] == 0) & ~withheld[rows]]
            if held_out[rows].any():
                dup_excluded[free] = True  # twin of a held-out galaxy
            else:
                dup_excluded[free[1:]] = True  # keep the first copy
    exclude = (split == 0) & (withheld | dup_excluded)
    trained = (split == 0) & ~exclude
    return withheld, group, exclude, trained


def report_exclusions(split, withheld, group, exclude, trained):
    print(f"Withheld (PROVABGS-matched): {withheld.sum()} galaxies: "
          + ", ".join(f"{(withheld & (split == s)).sum()} in {name}" for s, name in enumerate(SPLIT_NAMES)))
    n_groups = len(np.unique(group[group >= 0]))
    if n_groups:
        dup_only = exclude & ~withheld
        print(f"Duplicates: {n_groups} galaxies listed more than once ({(group >= 0).sum()} rows); "
              f"{dup_only.sum()} extra or twin copies excluded from training")
    print(f"Trained on: {trained.sum()} of {(split == 0).sum()} training-split galaxies "
          f"({exclude.sum()} excluded); val {(split == 1).sum()}, test {(split == 2).sum()} unchanged")


def report_clean(nidx, ndist, ref_idx, split, ra, dec, k, overlap_arcsec, trained=None):
    """Print what the rules changed vs the paper's neighbours, and check they hold."""
    n = len(nidx)
    has = nidx >= 0
    j = np.maximum(nidx, 0)
    print("Split: " + ", ".join(f"{name} {(split == s).sum()}" for s, name in enumerate(SPLIT_NAMES)))
    if trained is not None:
        bad = has & trained[:, None] & ~trained[j]
        if bad.any():
            sys.exit(f"BUG: {bad.any(1).sum()} trained-on galaxies still have neighbours that aren't trained on")
    if overlap_arcsec > 0:
        bad = has & cutouts_overlap(ra[:, None], dec[:, None], ra[j], dec[j], overlap_arcsec)
        if bad.any():
            sys.exit(f"BUG: {bad.any(1).sum()} galaxies still have overlapping neighbours")

    ref_has = ref_idx >= 0
    rj = np.maximum(ref_idx, 0)
    changed = np.array([set(a[a >= 0]) != set(b[b >= 0]) for a, b in zip(nidx, ref_idx)])
    print(f"Neighbour lists changed vs the paper's (k={k}, r<={PAPER_RADIUS_ARCMIN:g}'): {changed.sum()} of {n} galaxies")
    if trained is not None:
        r1 = (ref_has & trained[:, None] & ~trained[rj]).any(1)
        print(f"  trained-on galaxies that had a held-out neighbour (val, test, withheld or excluded): "
              f"{r1.sum()} ({r1.sum() / max(trained.sum(), 1):.1%})")
    if overlap_arcsec > 0:
        r2 = (ref_has & cutouts_overlap(ra[:, None], dec[:, None], ra[rj], dec[rj], overlap_arcsec)).any(1)
        print(f"  galaxies that had an overlapping neighbour ({overlap_arcsec:.2f}\" cutouts): {r2.sum()} ({r2.mean():.1%})")
    counts = has.sum(1)
    far = (has & (ndist > PAPER_RADIUS_ARCMIN)).any(1)
    print(f"  now: {(counts == k).mean():.2%} have {k} neighbours, {(counts == 0).sum()} have none; "
          f"{far.sum()} galaxies ({far.mean():.2%}) use a neighbour beyond {PAPER_RADIUS_ARCMIN:g}', "
          f"farthest {np.nanmax(ndist):.2f}'")
    for s, name in enumerate(SPLIT_NAMES):
        m = split == s
        if m.any():
            print(f"    {name}: mean {counts[m].mean():.2f} neighbours, {far[m].sum()} beyond {PAPER_RADIUS_ARCMIN:g}'")


def label_columns(meta: pd.DataFrame) -> dict:
    """
    Per-galaxy labels, named as in the neighbours HDF5 file. hsc_*_psf_fwhm is left out because
    downstream/predict_all.py derives a column of that name.
    """
    out = {}
    for c in meta.columns:
        s = meta[c]
        if re.fullmatch(r"([grizy]_.+|a_[grizy])", c):  # HSC catalogue
            name = f"hsc_{c}"
        elif re.fullmatch(r"(EBV|FLUX_.+|SHAPE_.+)", c):  # Legacy catalogue
            name = f"legacy_{c}"
            if name in meta.columns:  # e.g. legacy_EBV from the sweeps
                continue
        elif c.startswith("legacy_") or c in ("desi_Z", "desi_ZERR", "LOG_MSTAR", "TAGE_MW", "LOG_Z_MW",
                                              "sSFR", "provabgs_sep_arcsec"):
            name = c
        else:
            continue
        if s.dtype.kind in "biuf":
            out[name] = s.to_numpy()
        elif name == "legacy_TYPE":
            out[name] = s.fillna("").astype(str).to_numpy()
    if "desi_TARGETID" in meta:
        out["desi_TARGETID"] = pd.to_numeric(meta["desi_TARGETID"], errors="coerce").fillna(-1).astype("int64").to_numpy()
    return out


def image_psf_columns(shard_dir: Path, n: int) -> dict:
    """PSF FWHM (arcsec) of the first n cutouts, per survey and band."""
    import pyarrow.parquet as pq

    from galaxy_counter.s2z import HF_IMAGE_COLUMN, SURVEY_BANDS

    out = {f"{s}_{b}_image_psf_fwhm": np.full(n, np.nan, np.float32) for s, bands in SURVEY_BANDS.items() for b in bands}
    row = 0
    for shard in sorted(Path(shard_dir).glob("train-*.parquet")):
        if row >= n:
            break
        t = pq.read_table(shard, columns=[f"{HF_IMAGE_COLUMN[s]}.psf_fwhm" for s in SURVEY_BANDS])
        m = min(t.num_rows, n - row)
        for k, (s, bands) in enumerate(SURVEY_BANDS.items()):
            psf = t.column(k).combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(t.num_rows, len(bands))
            for j, b in enumerate(bands):
                out[f"{s}_{b}_image_psf_fwhm"][row:row + m] = psf[:m, j]
        row += m
    if row != n:
        sys.exit(f"Only {row}/{n} galaxies found in {shard_dir}; missing shards?")
    return out


def read_drop_ids(paths, n) -> np.ndarray:
    """Union of the 'id' columns of the given CSV files."""
    ids = [pd.read_csv(p)["id"].to_numpy(np.int64) for p in paths]
    ids = np.unique(np.concatenate(ids)) if ids else np.empty(0, np.int64)
    if len(ids) and (ids.min() < 0 or ids.max() >= n):
        sys.exit(f"--drop-ids: ids outside 0..{n - 1}")
    return ids


def build(meta: pd.DataFrame, args, drop=()) -> tuple[pd.DataFrame, dict]:
    """The catalogue (abs_index order, without the dropped galaxies) and the rules used."""
    n = len(meta)
    t0 = time.time()
    split = training_split(n, args.val_ratio, args.seed, args.shard_batch_size, args.chunks_per_file)
    withheld, group, exclude, trained = training_exclusions(meta, split, args.withhold_provabgs,
                                                            args.exclude_duplicates)
    report_exclusions(split, withheld, group, exclude, trained)
    keep = np.ones(n, bool)
    keep[np.asarray(drop, np.int64)] = False
    if not keep.all():
        print(f"Dropped (--drop-ids): {(~keep).sum()} galaxies: "
              + ", ".join(f"{(~keep & (split == s)).sum()} in {name}" for s, name in enumerate(SPLIT_NAMES)))
    meta, split, withheld, group, exclude, trained = (
        x[keep] for x in (meta.reset_index(drop=True), split, withheld, group, exclude, trained))
    meta = meta.reset_index(drop=True)
    ra, dec = meta["ra"].to_numpy(np.float64), meta["dec"].to_numpy(np.float64)
    overlap = args.overlap_side_arcsec if args.exclude_overlap else 0.0
    rules = args.train_neighbours_from_train
    if rules or overlap > 0:
        nidx, ndist = find_neighbours_clean(ra, dec, args.k, args.radius_arcmin, args.min_sep_arcsec,
                                            trained if rules else None, overlap)
    else:
        nidx, ndist = find_neighbours(ra, dec, args.k, args.radius_arcmin, args.min_sep_arcsec)
    counts = (nidx >= 0).sum(1)
    print(f"Neighbours (k={args.k}, r<={args.radius_arcmin}', sep>={args.min_sep_arcsec}\") in {time.time() - t0:.1f}s: "
          f"{(counts == args.k).mean():.1%} have {args.k}, {(counts == 0).sum()} have none; "
          f"median distance to nearest {np.nanmedian(ndist[:, 0]):.2f}'")
    if (counts == 0).any():
        # NeighborsDataset drops these, which would shift the split
        sys.exit(f"{(counts == 0).sum()} galaxies have no neighbours; use a larger --radius-arcmin")
    ref_idx, _ = find_neighbours(ra, dec, args.k, PAPER_RADIUS_ARCMIN, 0.0)
    report_clean(nidx, ndist, ref_idx, split, ra, dec, args.k, overlap, trained if rules else None)

    abs_index = meta["abs_index"].to_numpy(np.int64)
    cols = {"id": abs_index, "ra": ra, "dec": dec, "split": split.astype(np.int16),
            "withheld": withheld.astype(np.int16), "duplicate_group": group,
            "exclude_from_training": exclude.astype(np.int16)}
    # Neighbour rows -> ids
    nid = np.where(nidx >= 0, abs_index[np.maximum(nidx, 0)], -1)
    for j in range(args.k):
        cols[f"{NEIGHBOUR_PREFIX}{j}"] = nid[:, j]
    for j in range(args.k):
        cols[f"{NEIGHBOUR_DIST_PREFIX}{j}"] = ndist[:, j]
    cols["hsc_object_id"] = pd.to_numeric(meta["hsc_object_id"]).to_numpy(np.int64)
    cols["legacysurvey_object_id"] = meta["legacysurvey_object_id"].astype(str).to_numpy()
    for name, arr in label_columns(meta).items():
        cols.setdefault(name, arr)
    rules_used = {
        "k": args.k, "radius_arcmin": args.radius_arcmin, "min_sep_arcsec": args.min_sep_arcsec,
        "val_ratio": args.val_ratio, "seed": args.seed, "shard_batch_size": args.shard_batch_size,
        "chunks_per_file": args.chunks_per_file, "train_neighbours_from_train": bool(rules),
        "exclude_overlap_arcsec": overlap, "withhold_provabgs": bool(args.withhold_provabgs),
        "exclude_duplicates": bool(args.exclude_duplicates),
        "n_dropped": int(n - len(meta)), "n": len(meta), "n_train": int((split == 0).sum()),
        "n_val": int((split == 1).sum()), "n_test": int((split == 2).sum()), "n_trained": int(trained.sum()),
        "n_excluded": int(exclude.sum()),
    }
    return pd.DataFrame(cols), rules_used


def write_catalogue(df: pd.DataFrame, rules: dict, out: Path):
    """FITS table, written atomically, plus the rules in <out>.json."""
    from astropy.table import Table

    out.parent.mkdir(parents=True, exist_ok=True)
    table = Table.from_pandas(df)
    table.meta["COMMENTS"] = ["galaxy_counter.s2z.catalogue; the rules used are in the .json beside this file"]
    tmp = out.with_name(out.name + ".part.fits")
    try:
        table.write(tmp, format="fits", overwrite=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(out)
    out.with_suffix(".json").write_text(json.dumps(rules, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", required=True, help="metadata.parquet from the download pipeline")
    p.add_argument("--out", required=True, help="Catalogue to write (.fits)")
    p.add_argument("--shard-dir", default=None,
                   help="The cross-match's train-*.parquet, to add each cutout's PSF FWHM as a column (optional)")
    p.add_argument("--k", type=int, default=5, help="Neighbours per galaxy")
    p.add_argument("--radius-arcmin", type=float, default=3.0)
    p.add_argument("--min-sep-arcsec", type=float, default=0.0)
    split = p.add_argument_group("split (as the released training pipeline draws it)")
    split.add_argument("--val-ratio", type=float, default=0.05, help="neighbours_train.py --val-ratio")
    split.add_argument("--seed", type=int, default=42, help="neighbours_train.py --seed")
    split.add_argument("--shard-batch-size", type=int, default=64, help="save_neighbor_shards.py --batch-size")
    split.add_argument("--chunks-per-file", type=int, default=50, help="save_neighbor_shards.py --chunks-per-file")
    clean = p.add_argument_group("clean neighbours (all off by default = the paper's neighbours)")
    clean.add_argument("--train-neighbours-from-train", action="store_true",
                       help="Trained-on galaxies only take trained-on galaxies as neighbours")
    clean.add_argument("--exclude-overlap", action="store_true", help="Skip neighbours whose cutout overlaps the target's")
    clean.add_argument("--overlap-side-arcsec", type=float, default=CUTOUT_ARCSEC_TRAINING,
                       help=f"Cutout side for --exclude-overlap (default {CUTOUT_ARCSEC_TRAINING:.3f}: the larger "
                            f"of the two surveys' training crops)")
    clean.add_argument("--withhold-provabgs", action="store_true",
                       help="Don't train on PROVABGS-matched galaxies")
    clean.add_argument("--exclude-duplicates", action="store_true",
                       help="Don't train on extra copies of galaxies listed twice (same HSC object_id), nor on "
                            "twins of held-out galaxies")
    p.add_argument("--drop-ids", nargs="+", default=[],
                   help="CSV files with an 'id' column: galaxies to leave out, after the split is drawn")
    args = p.parse_args()

    out = Path(args.out)
    if out.suffix != ".fits":
        sys.exit("--out must end in .fits")
    meta = pd.read_parquet(args.metadata).sort_values("abs_index").reset_index(drop=True)
    n = len(meta)
    if not np.array_equal(meta["abs_index"].to_numpy(), np.arange(n)):
        sys.exit("metadata abs_index is not 0..N-1; was it built from a contiguous prefix of shards?")
    if meta[["ra", "dec"]].isna().any().any():
        sys.exit("metadata has rows without coordinates")
    print(f"{n} galaxies")

    df, rules = build(meta, args, read_drop_ids(args.drop_ids, n))
    if args.shard_dir:
        for name, arr in image_psf_columns(Path(args.shard_dir), n).items():
            df[name] = arr[df["id"].to_numpy()]
    write_catalogue(df, rules, out)
    print(f"Wrote {out} ({len(df)} galaxies, {len(df.columns)} columns) and {out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
