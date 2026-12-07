"""
Check that a dataset store reproduces a neighbours HDF5 file built with the same rules: the same
galaxies, columns (split, exclusions, neighbours), pixels and samples. Images match when they
differ by at most --rtol of the reference image's std (dfreproject is accurate to ~1e-4 px, so
not bit for bit). Writes summary.json and exits non-zero on failure.

    python -m galaxy_counter.s2z.check_store --dataset-store <store> --neighbours-h5 <neighbours.h5> --out-dir <dir>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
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


def compare(a, b, rtol):
    """Differences of a vs reference b, relative to each reference image's std."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    diff = np.abs(a - b)
    both_nan = np.isnan(a) & np.isnan(b)
    scale = np.nanstd(b, axis=(-2, -1), keepdims=True) if b.ndim >= 2 else np.nanstd(b)
    rel = np.where(both_nan, 0.0, diff / np.maximum(scale, 1e-12))
    return {"max_abs_diff": float(np.nanmax(diff)) if diff.size else 0.0,
            "max_rel_diff": float(np.nanmax(rel)) if rel.size else 0.0,
            "n_values": int(a.size), "n_exact": int(((a == b) | both_nan).sum()),
            "n_bad": int((~(rel <= rtol)).sum())}


def merge_stats(total, s):
    if not total:
        return dict(s)
    return {"max_abs_diff": max(total["max_abs_diff"], s["max_abs_diff"]),
            "max_rel_diff": max(total["max_rel_diff"], s["max_rel_diff"]),
            "n_values": total["n_values"] + s["n_values"], "n_exact": total["n_exact"] + s["n_exact"],
            "n_bad": total["n_bad"] + s["n_bad"]}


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
    p.add_argument("--rtol", type=float, default=1e-2,
                   help="Largest difference allowed, as a fraction of each reference image's standard deviation")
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
        crop_h5 = f["images_hsc"].shape[-1]
        h5 = {key: f[key][:] for key in ("split", "exclude_from_training", "withheld", "duplicate_group",
                                         "neighbor_idx_hsc", "neighbor_idx_legacy", "abs_index") if key in f}

    # 1. galaxies
    order = np.argsort(ids)
    summary["galaxies"] = {"store": int(len(ids)), "h5": int(n)}
    if len(ids) != n or not np.array_equal(ids[order], np.arange(n)) or not np.array_equal(h5["abs_index"], np.arange(n)):
        failures.append("galaxies: the store's ids are not exactly the HDF5 file's abs_index 0..N-1")
    print(f"1. galaxies: store {len(ids)}, HDF5 {n}", flush=True)

    # 2. columns (store rows in id order)
    def col(name):
        return np.asarray(cols[name])[order]

    checks = {}
    for key in ("split", "exclude_from_training", "withheld", "duplicate_group"):
        if key in h5 and key in cols:
            checks[key] = int((col(key).astype(np.int64) != h5[key].astype(np.int64)).sum())
        else:
            failures.append(f"columns: '{key}' missing from the {'store' if key not in cols else 'HDF5 file'}")
    k = h5["neighbor_idx_hsc"].shape[1]
    nbr = np.stack([col(f"{NEIGHBOUR_PREFIX}{j}").astype(np.int64) for j in range(k)], axis=1)
    for survey in ("hsc", "legacy"):
        checks[f"neighbor_idx_{survey}"] = int((nbr != h5[f"neighbor_idx_{survey}"]).any(1).sum())
    summary["columns_mismatched_galaxies"] = checks
    failures += [f"columns: {key} differs for {v} galaxies" for key, v in checks.items() if v]
    print(f"2. columns, galaxies that differ: {checks}", flush=True)

    # 3. pixels
    crop = ds.crop_size
    pix_ids = np.arange(n) if args.pixel_galaxies <= 0 else np.sort(rng.choice(n, min(args.pixel_galaxies, n), replace=False))
    # Store-row order, so chunks touch few shards
    pix_ids = pix_ids[np.argsort(ds.row_of_id[pix_ids])]
    chunks = [pix_ids[i:i + args.chunk].tolist() for i in range(0, len(pix_ids), args.chunk)]
    loader = torch.utils.data.DataLoader(_Chunks(ds, chunks, crop), batch_size=None, num_workers=args.workers)
    stats = {}
    done = 0
    with h5py.File(args.neighbours_h5, "r") as f:
        for chunk_ids, imgs in loader:
            chunk_ids = np.asarray(chunk_ids)
            srt = np.argsort(chunk_ids)
            for survey in SURVEY_BANDS:
                ref = centre_crop(f[f"images_{survey}"][np.sort(chunk_ids)], crop)
                got = np.asarray(imgs[survey])[srt]
                for b, band in enumerate(SURVEY_BANDS[survey]):
                    key = f"{survey}_{band}"
                    stats[key] = merge_stats(stats.get(key), compare(got[:, b], ref[:, b], args.rtol))
            done += len(chunk_ids)
            if done % (args.chunk * 40) < args.chunk or done == len(pix_ids):
                print(f"   pixels: {done}/{len(pix_ids)} galaxies ({done / (time.time() - t0):.0f}/s)", flush=True)
    summary["pixels"] = {"galaxies": int(len(pix_ids)), "h5_crop": int(crop_h5), "compared_crop": crop,
                         "per_band": stats}
    for key, s in stats.items():
        if s["n_bad"]:
            failures.append(f"pixels: {key} has {s['n_bad']} values beyond tolerance (max |diff| {s['max_abs_diff']:.3g}, "
                            f"{s['max_rel_diff']:.3g} of the image std)")
    print("3. pixels: " + ", ".join(f"{key} exact {s['n_exact'] / max(s['n_values'], 1):.2%} max|diff| {s['max_abs_diff']:.3g} ({s['max_rel_diff']:.2g} std)"
                                    for key, s in stats.items()), flush=True)

    # 4. samples
    ref_ds = NeighborsDataset(args.neighbours_h5, crop_size=crop, max_neighbors=args.max_neighbors)
    if not np.array_equal(ref_ds.indexes_mmu, np.arange(n)):
        failures.append("samples: NeighborsDataset drops galaxies, so its index isn't the abs_index")
    split_of = h5["split"] if "split" in h5 else np.zeros(n, np.int8)
    names = {v: kname for kname, v in SPLIT_CODES.items()}
    by_split = {s: S2ZNeighboursDataset(args.dataset_store, names[s], max_neighbors=args.max_neighbors,
                                        exclude_from_training=False, in_memory=False)
                for s in np.unique(split_of)}
    sample_ids = np.sort(rng.choice(n, min(args.sample_galaxies, n), replace=False))
    sstats, bad_meta = {}, 0
    for gid in sample_ids:
        sds = by_split[split_of[gid]]
        pos = np.flatnonzero(sds.subset_indices == ds.row_of_id[gid])
        target, samegal, sameins, meta = sds[int(pos[0])]
        r_target, r_samegal, r_sameins, r_meta = ref_ds[int(gid)]
        for name, a, b in (("target", target, r_target), ("samegal", samegal, r_samegal),
                           ("sameins", sameins, r_sameins)):
            if a.shape != b.shape:
                sstats[name] = merge_stats(sstats.get(name), {"max_abs_diff": float("inf"), "max_rel_diff": float("inf"),
                                                              "n_values": 1, "n_exact": 0, "n_bad": 1})
                continue
            sstats[name] = merge_stats(sstats.get(name), compare(a.numpy(), b.numpy(), args.rtol))
        if (meta["anchor_survey"], meta["idx"], meta["num_same_instrument"]) != \
                (r_meta["anchor_survey"], int(r_meta["idx"]), r_meta["num_same_instrument"]):
            bad_meta += 1
    summary["samples"] = {"galaxies": int(len(sample_ids)), "metadata_mismatches": bad_meta, "tensors": sstats}
    if bad_meta:
        failures.append(f"samples: metadata differs for {bad_meta} galaxies")
    for name, s in sstats.items():
        if s["n_bad"]:
            failures.append(f"samples: {name} has {s['n_bad']} values beyond tolerance (max |diff| {s['max_abs_diff']:.3g}, "
                            f"{s['max_rel_diff']:.3g} of the image std)")
    print("4. samples: " + ", ".join(f"{name} exact {s['n_exact'] / max(s['n_values'], 1):.2%} max|diff| "
                                     f"{s['max_abs_diff']:.3g} ({s['max_rel_diff']:.2g} std)" for name, s in sstats.items())
          + f", metadata mismatches {bad_meta}", flush=True)

    summary["failures"] = failures
    summary["minutes"] = (time.time() - t0) / 60
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'summary.json'}")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("PASSED: the dataset store reproduces the HDF5 file")


if __name__ == "__main__":
    main()
