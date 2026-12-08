"""
Check a dataset store built from the coadds against the neighbours HDF5 file built from the HF cutouts
with the same rules. Galaxies, split and exclusions must match (apart from galaxies left out with
catalogue --drop-ids), and so must the neighbour lists that held no left-out galaxy. Pixels can't match
exactly (survey2zarray centres each cutout on the galaxy and resamples it north up, bilinearly, which
also smooths the noise), so each image is compared with the HF one by correlation and by the ratio of
aperture fluxes; the ratio of background noise is reported. Writes summary.json and worst.csv, and
exits non-zero on failure.

    python -m galaxy_counter.s2z.check_store --dataset-store <store> --neighbours-h5 <neighbours.h5> --out-dir <dir>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from galaxy_counter.s2z import SURVEY_BANDS


def centre_crop(arr, size):
    h, w = arr.shape[-2:]
    y0, x0 = (h - size) // 2, (w - size) // 2
    return arr[..., y0:y0 + size, x0:x0 + size]


class _Chunks(torch.utils.data.Dataset):
    """Chunks of galaxy ids -> their served images, centre cropped."""

    def __init__(self, ds, chunks, crop):
        self.ds, self.chunks, self.crop = ds, chunks, crop

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        ids = self.chunks[i]
        imgs = self.ds.raw_images(ids)
        return ids, {s: np.ascontiguousarray(centre_crop(v, self.crop)) for s, v in imgs.items()}


def robust_std(x):
    return 1.4826 * np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1)


def image_stats(a, b, aperture_px=12, background_px=16):
    """
    Per image (first axis) of a vs reference b: correlation, ratio of the background-subtracted flux
    within aperture_px of the centre, and ratio of the noise beyond background_px.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    h, w = a.shape[-2:]
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    ap, bg = r < aperture_px, r >= background_px
    finite = np.isfinite(a).all((-2, -1)) & np.isfinite(b).all((-2, -1))
    a, b = np.where(finite[:, None, None], a, 0.0), np.where(finite[:, None, None], b, 0.0)
    fa = a[:, ap].sum(1) - ap.sum() * np.median(a[:, bg], 1)
    fb = b[:, ap].sum(1) - ap.sum() * np.median(b[:, bg], 1)
    a2, b2 = a.reshape(len(a), -1), b.reshape(len(b), -1)
    a2, b2 = a2 - a2.mean(1, keepdims=True), b2 - b2.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (a2 * b2).mean(1) / np.sqrt((a2 * a2).mean(1) * (b2 * b2).mean(1))
        flux = np.where(fb > 0, fa / fb, np.nan)
        noise = robust_std(a[:, bg]) / robust_std(b[:, bg])
    return tuple(np.where(finite, x, np.nan) for x in (corr, flux, noise))


def quantiles(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    q = np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99])
    return dict(zip(("p1", "p5", "median", "p95", "p99"), map(float, q)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-store", required=True)
    p.add_argument("--neighbours-h5", required=True, help="Neighbours HDF5 file built with the same rules")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pixel-galaxies", type=int, default=0, help="Galaxies to compare pixels for (0 = all)")
    p.add_argument("--sample-galaxies", type=int, default=2000, help="Galaxies to compare full samples for")
    p.add_argument("--max-neighbors", type=int, default=5)
    p.add_argument("--chunk", type=int, default=256, help="Galaxies per read")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-correlation", type=float, default=0.5, help="Lowest median correlation per band")
    p.add_argument("--flux-range", type=float, nargs=2, default=(0.9, 1.1),
                   help="Allowed median aperture flux ratio per band")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from galaxy_counter.neighbors import NeighborsDataset
    from galaxy_counter.s2z.catalogue import NEIGHBOUR_PREFIX
    from galaxy_counter.s2z.dataset import SPLIT_CODES, S2ZNeighboursDataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, failures = {"dataset_store": args.dataset_store, "neighbours_h5": args.neighbours_h5}, []
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    ds = S2ZNeighboursDataset(args.dataset_store, "train", max_neighbors=args.max_neighbors,
                              exclude_from_training=False, in_memory=False)
    ids = ds.source_ids
    cols = ds.store.extra_columns

    with h5py.File(args.neighbours_h5, "r") as f:
        n = f["images_hsc"].shape[0]
        h5 = {key: f[key][:] for key in ("split", "exclude_from_training", "withheld", "duplicate_group",
                                         "neighbor_idx_hsc", "neighbor_idx_legacy", "abs_index") if key in f}

    # 1. galaxies
    order = np.argsort(ids)
    stored = ids[order]
    dropped = np.setdiff1d(np.arange(n), stored)
    split_of = h5["split"] if "split" in h5 else np.zeros(n, np.int8)
    names = {v: k for k, v in SPLIT_CODES.items()}
    summary["galaxies"] = {"store": int(len(ids)), "h5": int(n), "dropped": int(len(dropped)),
                           "dropped_by_split": {names[s]: int((split_of[dropped] == s).sum()) for s in names}}
    if len(np.unique(ids)) != len(ids) or stored.min() < 0 or stored.max() >= n \
            or not np.array_equal(h5["abs_index"], np.arange(n)):
        failures.append("galaxies: the store's ids are not a subset of the HDF5 file's abs_index 0..N-1")
    print(f"1. galaxies: store {len(ids)}, HDF5 {n}, dropped {summary['galaxies']['dropped_by_split']}", flush=True)

    # 2. columns (store rows in id order)
    def col(name):
        return np.asarray(cols[name])[order]

    checks = {}
    for key in ("split", "exclude_from_training", "withheld", "duplicate_group"):
        if key in h5 and key in cols:
            checks[key] = int((col(key).astype(np.int64) != h5[key][stored].astype(np.int64)).sum())
        else:
            failures.append(f"columns: '{key}' missing from the {'store' if key not in cols else 'HDF5 file'}")
    k = h5["neighbor_idx_hsc"].shape[1]
    nbr = np.stack([col(f"{NEIGHBOUR_PREFIX}{j}").astype(np.int64) for j in range(k)], axis=1)
    # A list that held a dropped galaxy takes the next eligible one instead
    lost = np.isin(h5["neighbor_idx_hsc"][stored], dropped).any(1)
    changed_ok = 0
    for survey in ("hsc", "legacy"):
        diff = (nbr != h5[f"neighbor_idx_{survey}"][stored]).any(1)
        checks[f"neighbor_idx_{survey}"] = int((diff & ~lost).sum())
        changed_ok = max(changed_ok, int((diff & lost).sum()))
    summary["columns_mismatched_galaxies"] = checks
    summary["neighbours_changed_by_dropped_galaxies"] = changed_ok
    failures += [f"columns: {key} differs for {v} galaxies" for key, v in checks.items() if v]
    print(f"2. columns, galaxies that differ: {checks}; neighbour lists changed because a neighbour was "
          f"dropped: {changed_ok}", flush=True)

    # 3. pixels vs the HF cutouts
    crop = ds.crop_size
    pix_ids = stored if args.pixel_galaxies <= 0 else np.sort(rng.choice(stored, min(args.pixel_galaxies, len(stored)),
                                                                          replace=False))
    # Store-row order, so chunks touch few shards
    pix_ids = pix_ids[np.argsort(ds.row_of_id[pix_ids])]
    chunks = [pix_ids[i:i + args.chunk].tolist() for i in range(0, len(pix_ids), args.chunk)]
    loader = torch.utils.data.DataLoader(_Chunks(ds, chunks, crop), batch_size=None, num_workers=args.workers)
    keys = [f"{s}_{b}" for s in SURVEY_BANDS for b in SURVEY_BANDS[s]]
    stats = {name: {key: np.full(n, np.nan) for key in keys} for name in ("correlation", "flux_ratio", "noise_ratio")}
    not_finite = {key: 0 for key in keys}
    done = 0
    with h5py.File(args.neighbours_h5, "r") as f:
        for chunk_ids, imgs in loader:
            chunk_ids = np.asarray(chunk_ids)
            srt = np.argsort(chunk_ids)
            got_ids = chunk_ids[srt]
            for survey in SURVEY_BANDS:
                ref = centre_crop(f[f"images_{survey}"][got_ids], crop)
                got = np.asarray(imgs[survey])[srt]
                for b, band in enumerate(SURVEY_BANDS[survey]):
                    key = f"{survey}_{band}"
                    for name, x in zip(stats, image_stats(got[:, b], ref[:, b])):
                        stats[name][key][got_ids] = x
                    not_finite[key] += int((~np.isfinite(got[:, b]).all((1, 2))).sum())
            done += len(chunk_ids)
            if done % (args.chunk * 40) < args.chunk or done == len(pix_ids):
                print(f"   pixels: {done}/{len(pix_ids)} galaxies ({done / (time.time() - t0):.0f}/s)", flush=True)
    per_band = {key: {**{name: quantiles(stats[name][key]) for name in stats},
                      "served_not_finite": not_finite[key]} for key in keys}
    summary["pixels"] = {"galaxies": int(len(pix_ids)), "compared_crop": crop, "per_band": per_band}
    lo, hi = args.flux_range
    for key, s in per_band.items():
        if s["served_not_finite"]:
            failures.append(f"pixels: {key} served {s['served_not_finite']} images with non-finite pixels")
        if s["correlation"].get("median", np.nan) < args.min_correlation:
            failures.append(f"pixels: {key} median correlation {s['correlation'].get('median')} < {args.min_correlation}")
        if not lo <= s["flux_ratio"].get("median", np.nan) <= hi:
            failures.append(f"pixels: {key} median flux ratio {s['flux_ratio'].get('median')} outside [{lo}, {hi}]")
    print("3. pixels vs HF, median correlation / flux ratio / noise ratio: "
          + ", ".join(f"{key} " + " / ".join(f"{s[name].get('median', np.nan):.3f}" for name in stats)
                      for key, s in per_band.items()), flush=True)
    worst = pd.DataFrame({"id": pix_ids, **{f"{name}_{key}": stats[name][key][pix_ids]
                                            for name in stats for key in keys}})
    worst["min_corr"] = worst[[f"correlation_{key}" for key in keys]].min(axis=1)
    worst.sort_values("min_corr").head(200).to_csv(out_dir / "worst.csv", index=False)

    # 4. samples
    ref_ds = NeighborsDataset(args.neighbours_h5, crop_size=crop, max_neighbors=args.max_neighbors)
    if not np.array_equal(ref_ds.indexes_mmu, np.arange(n)):
        failures.append("samples: NeighborsDataset drops galaxies, so its index isn't the abs_index")
    by_split = {s: S2ZNeighboursDataset(args.dataset_store, names[s], max_neighbors=args.max_neighbors,
                                        exclude_from_training=False, in_memory=False)
                for s in np.unique(split_of[stored])}
    lost_of = dict(zip(stored, lost))
    sample_ids = np.sort(rng.choice(stored, min(args.sample_galaxies, len(stored)), replace=False))
    bad_shape, bad_meta, bad_values, sample_corr = 0, 0, 0, []
    for gid in sample_ids:
        sds = by_split[split_of[gid]]
        pos = np.flatnonzero(sds.subset_indices == ds.row_of_id[gid])
        target, samegal, sameins, meta = sds[int(pos[0])]
        r_target, r_samegal, r_sameins, r_meta = ref_ds[int(gid)]
        if (meta["anchor_survey"], meta["idx"]) != (r_meta["anchor_survey"], int(r_meta["idx"])) or (
                not lost_of[gid] and meta["num_same_instrument"] != r_meta["num_same_instrument"]):
            bad_meta += 1
        for a, b in ((target, r_target), (samegal, r_samegal)):
            if a.shape != b.shape:
                bad_shape += 1
            else:
                sample_corr.extend(image_stats(a.numpy(), b.numpy())[0])
        if sameins.shape[1:] != r_sameins.shape[1:]:
            bad_shape += 1
        if not all(torch.isfinite(x).all() for x in (target, samegal, sameins)):
            bad_values += 1
    summary["samples"] = {"galaxies": int(len(sample_ids)), "shape_mismatches": bad_shape,
                          "metadata_mismatches": bad_meta, "non_finite": bad_values,
                          "correlation_per_band": quantiles(np.asarray(sample_corr))}
    failures += [f"samples: {name} for {v} galaxies" for name, v in
                 (("shapes differ", bad_shape), ("metadata differs", bad_meta), ("non-finite values", bad_values)) if v]
    print(f"4. samples: shape mismatches {bad_shape}, metadata mismatches {bad_meta}, non-finite {bad_values}, "
          f"median correlation per band {summary['samples']['correlation_per_band'].get('median', np.nan):.3f}",
          flush=True)

    summary["failures"] = failures
    summary["minutes"] = (time.time() - t0) / 60
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'summary.json'} and worst.csv")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("PASSED: the dataset store matches the HDF5 file")


if __name__ == "__main__":
    main()
