"""
Copy a two-survey radio dataset store (e.g. RGZ in FIRST and NVSS) and add the columns
galaxy_counter.s2z.radio_dataset trains from:

    selected       1 where both surveys serve the source and lae_min <= LAE <= lae_max
    split          0 train, 1 val, 2 test, drawn over every source (so changing the cuts keeps
                   each source's split)
    anchor         which survey is the target: 0 or 1, the position in 'surveys' below
    nbr_0..        neighbours (store rows, nearest first, -1 for none) among the selected sources,
                   with the clean rules: trained-on sources only get trained-on neighbours, and
                   neighbours whose cutouts could overlap are skipped

The settings are saved in the store's 'galaxy_counter' attribute. The source store isn't changed.

    python -m galaxy_counter.s2z.radio_columns --source-store <rgz> --out <copy>
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from galaxy_counter.s2z.catalogue import SPLIT_NAMES, find_neighbours_clean, neighbour_columns

ATTR = "galaxy_counter"
SURVEY_COLUMNS = ("selected", "split", "anchor")


def draw_split(n: int, fractions, seed: int) -> np.ndarray:
    """0/1/2 per source: a seeded permutation cut at the fractions."""
    fractions = np.asarray(fractions, dtype=float)
    if len(fractions) != 3 or (fractions < 0).any() or not np.isclose(fractions.sum(), 1):
        sys.exit(f"--fractions must be three numbers summing to 1, got {list(fractions)}")
    order = np.random.default_rng(seed).permutation(n)
    cuts = np.round(np.cumsum(fractions)[:2] * n).astype(int)
    split = np.empty(n, dtype=np.int64)
    for s, rows in enumerate(np.split(order, cuts)):
        split[rows] = s
    return split


def copy_store(source: Path, out: Path):
    """Copy via a .partial folder, so an interrupted copy is never taken for a finished one."""
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    print(f"Copying {source} -> {out}", flush=True)
    shutil.copytree(source, partial)
    partial.rename(out)


def add_columns(args):
    from survey2zarray.stores.dataset_store import DatasetStore
    from survey2zarray.stores.store import consolidate, open_store

    out = Path(args.out)
    if not out.exists():
        DatasetStore.open(args.source_store)  # refuses an incomplete store before copying it
        copy_store(Path(args.source_store), out)
    store = DatasetStore.open(out)
    surveys = args.surveys or store.surveys
    if len(surveys) != 2 or any(s not in store.surveys for s in surveys):
        sys.exit(f"Need two of the store's surveys {store.surveys}, got {surveys} (--surveys)")
    names = list(SURVEY_COLUMNS) + neighbour_columns(args.k)
    present = [c for c in names if c in store.extra_columns]
    if present and not args.force:
        sys.exit(f"{out} already has {present}; use a new --out, or --force to replace them")
    if args.lae_column not in store.extra_columns:
        sys.exit(f"No {args.lae_column!r} column in {out}; it has {sorted(store.extra_columns)}")

    n = store.n_sources
    served = np.ones(n, bool)
    for s in surveys:
        covered = np.zeros(n, bool)
        covered[[r for r in range(n) if r in store.survey(s).index_map]] = True
        print(f"{s}: serves {covered.sum()} of {n} sources")
        served &= covered
    lae = np.asarray(store.extra_columns[args.lae_column], dtype=float)
    in_range = np.isfinite(lae) & (lae >= args.lae_min) & (lae <= args.lae_max)
    selected = served & in_range
    print(f"Served by both: {served.sum()}; {args.lae_min:g} <= {args.lae_column} <= {args.lae_max:g}: "
          f"{in_range.sum()} (non-finite {(~np.isfinite(lae)).sum()}); selected: {selected.sum()}")

    split = draw_split(n, args.fractions, args.seed)
    anchor = np.random.default_rng([args.seed, 1]).integers(0, 2, n).astype(np.int64)
    print("Selected by split: " + ", ".join(f"{name} {(selected & (split == s)).sum()}"
                                           for s, name in enumerate(SPLIT_NAMES)))
    print("Selected by anchor: " + ", ".join(f"{s} {(selected & (anchor == a)).sum()}"
                                            for a, s in enumerate(surveys)))

    rows = np.flatnonzero(selected)
    ra, dec = np.asarray(store.ra, float)[rows], np.asarray(store.dec, float)[rows]
    trained = split[rows] == 0
    nidx, ndist = find_neighbours_clean(ra, dec, args.k, args.radius_arcmin, 0.0, trained=trained,
                                        overlap_arcsec=args.overlap_arcsec)
    neighbours = np.full((n, args.k), -1, dtype=np.int64)
    neighbours[rows] = np.where(nidx >= 0, rows[np.maximum(nidx, 0)], -1)
    counts = (nidx >= 0).sum(1)
    print(f"Neighbours (k={args.k}, r<={args.radius_arcmin:g}', no overlap within {args.overlap_arcsec:.1f}\"): "
          f"{(counts == args.k).mean():.2%} have {args.k}, {(counts == 0).sum()} have none; "
          f"distance to nearest median {np.nanmedian(ndist[:, 0]):.2f}', farthest used {np.nanmax(ndist):.2f}'")
    bad = (nidx >= 0) & trained[:, None] & ~trained[np.maximum(nidx, 0)]
    if bad.any():
        sys.exit(f"BUG: {bad.any(1).sum()} trained-on sources have neighbours that aren't trained on")

    columns = {"selected": selected.astype(np.int64), "split": split, "anchor": anchor}
    columns.update({c: neighbours[:, j] for j, c in enumerate(neighbour_columns(args.k))})
    rules = {"surveys": list(surveys), "k": args.k, "seed": args.seed, "fractions": list(args.fractions),
             "lae_column": args.lae_column, "lae_min": args.lae_min, "lae_max": args.lae_max,
             "radius_arcmin": args.radius_arcmin if np.isfinite(args.radius_arcmin) else None,  # None: no limit
             "overlap_arcsec": args.overlap_arcsec,
             "source_store": str(args.source_store), "n_selected": int(selected.sum())}
    del store
    root = open_store(out, mode="r+")
    sources = root["sources"]
    for name, values in columns.items():
        if name in sources:
            del sources[name]
        sources.create_array(name, data=values, chunks=(n,))
    root.attrs[ATTR] = json.loads(json.dumps(rules))
    consolidate(root)
    missing = [c for c in columns if c not in DatasetStore.open(out).extra_columns]
    if missing:
        sys.exit(f"{out}: {missing} not visible after writing")
    print(f"Wrote {list(columns)} to {out}\n{json.dumps(rules, indent=1)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-store", required=True, help="Dataset store to copy (left unchanged)")
    p.add_argument("--out", required=True, help="Copy to write the columns into (copied first if missing)")
    p.add_argument("--surveys", nargs=2, default=None, help="The two surveys (default: the store's, if two)")
    p.add_argument("--fractions", nargs=3, type=float, default=[0.9, 0.05, 0.05], help="train val test")
    p.add_argument("--seed", type=int, default=42, help="Seeds the split and the anchor survey")
    p.add_argument("--lae-column", default="LAE", help="Largest angular extent column, arcsec")
    p.add_argument("--lae-min", type=float, default=15.0)
    p.add_argument("--lae-max", type=float, default=270.0)
    p.add_argument("--k", type=int, default=5, help="Neighbours per source")
    p.add_argument("--radius-arcmin", type=float, default=np.inf)
    p.add_argument("--overlap-arcsec", type=float, default=270 * np.sqrt(2),
                   help="Skip neighbours closer than this in ra or dec (default: a 270\" square at any rotation)")
    p.add_argument("--force", action="store_true", help="Replace the columns if the copy already has them")
    add_columns(p.parse_args())


if __name__ == "__main__":
    main()
