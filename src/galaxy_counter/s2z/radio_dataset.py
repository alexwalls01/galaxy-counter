"""
S2ZRadioNeighboursDataset: NeighborsDataset's samples (target, samegal, sameins, metadata) from a
two-survey radio dataset store with galaxy_counter.s2z.radio_columns' columns. Batch with
galaxy_counter.neighbors.collate_neighbors.

The target is the anchor survey's view, samegal the other survey's view of the same source (one
crop, rotation and flip for both, so they stay aligned), and sameins the anchor survey's views of
the neighbours (each with its own augmentation). Preprocessing, augmentation, the final pixel size
and normalisation come from a survey2zarray config (YAML); its augmentation section is keyed by
this package's split ('train', 'val', 'test'). The split, source selection and surveys come from
the store.

'statistics' measures the normalisation over the training split once, for --s2z-statistics:

    python -m galaxy_counter.s2z.radio_dataset statistics --store <store> --config <config.yaml> \
        --out <statistics.json>
"""

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from galaxy_counter.s2z.catalogue import NEIGHBOUR_PREFIX
from galaxy_counter.s2z.radio_columns import ATTR

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
RESERVED = ("dataset_store", "splits")

try:
    from survey2zarray.dataset import S2ZDataset
    from survey2zarray.utils.configs import load_config
except ImportError as e:  # pragma: no cover - only without survey2zarray installed
    raise ImportError("galaxy_counter.s2z.radio_dataset needs the survey2zarray package (Python >= 3.13)") from e


def store_rules(dataset_store) -> dict:
    """The settings radio_columns wrote to the store."""
    from survey2zarray.stores.store import open_store

    rules = open_store(dataset_store, mode="r").attrs.get(ATTR)
    if not rules:
        raise ValueError(f"{dataset_store} has no {ATTR!r} attribute; add the columns with "
                         f"galaxy_counter.s2z.radio_columns first")
    return dict(rules)


def radio_config(dataset_store, config, split: str, surveys: Sequence[str]) -> dict:
    """S2ZDataset config serving one of the store's splits, with the given config's transforms."""
    if split not in SPLIT_CODES:
        raise ValueError(f"split must be one of {list(SPLIT_CODES)}, got {split!r}")
    cfg = copy.deepcopy(load_config(config))
    given = [k for k in RESERVED if k in cfg]
    if given:
        raise ValueError(f"The config sets {given}; the store and its split column decide these")
    include = dict(cfg.get("include") or {})
    include.update({"split": SPLIT_CODES[split], "selected": 1, "surveys": list(surveys)})
    cfg.update({
        "dataset_store": str(dataset_store),
        "splits": {"train": 1.0, "val": 0.0, "test": 0.0, "seed": 0},
        "include": include,
        # S2ZDataset serves this split as its 'train'
        "augmentation": {"train": (cfg.get("augmentation") or {}).get(split) or {}},
    })
    cfg.setdefault("min_views", len(surveys))
    return cfg


class S2ZRadioNeighboursDataset(S2ZDataset):
    """
    NeighborsDataset's samples from a two-survey radio store.

    Args:
        config: survey2zarray config (path or dict) for the transforms and sizes
        split: 'train', 'val' or 'test' (the store's split column)
        statistics: {survey: (mean, std)} for the config's normalise; measured over this split if None
        in_memory: True, False or 'auto' (S2ZDataLoader decides)
    """

    def __init__(self, dataset_store: str | Path, config, split: str = "train", max_neighbors: int = 5,
                 statistics: dict | None = None, in_memory: bool | str = "auto"):
        self.rules = store_rules(dataset_store)
        super().__init__(radio_config(dataset_store, config, split, self.rules["surveys"]), "train",
                         statistics=statistics, in_memory=in_memory)
        self.gc_split = split
        self.max_neighbors = int(max_neighbors)
        if list(self.surveys) != list(self.rules["surveys"]):
            raise ValueError(f"Serving {self.surveys}, but the store's columns are for {self.rules['surveys']}")
        columns = self.store.extra_columns
        self.anchor = np.asarray(columns["anchor"], dtype=np.int64)
        k = 0
        while f"{NEIGHBOUR_PREFIX}{k}" in columns:
            k += 1
        if k == 0:
            raise ValueError(f"{self.store.path} has no {NEIGHBOUR_PREFIX}0... neighbour columns")
        self.neighbour_rows = np.stack([np.asarray(columns[f"{NEIGHBOUR_PREFIX}{j}"], dtype=np.int64)
                                        for j in range(k)], axis=1)
        nbrs = self.neighbour_rows[self.subset_indices]
        for s, survey in enumerate(self.surveys):
            rows = nbrs[self.anchor[self.subset_indices] == s]
            index_map = self.substores[survey].index_map
            absent = [r for r in np.unique(rows[rows >= 0]) if r not in index_map]
            if absent:
                raise ValueError(f"{survey} doesn't serve neighbour rows {absent[:5]}")

    @property
    def channels(self) -> int:
        n = {s: self.substores[s].n_chan or 1 for s in self.surveys}
        if len(set(n.values())) != 1:
            raise ValueError(f"The surveys have different channel counts {n}")
        return next(iter(n.values()))

    def _read_rows(self, need: dict[str, set]) -> dict[str, dict]:
        """Cutouts per survey for the given store rows, one read per survey."""
        reads = {}
        for survey, rows in need.items():
            if not rows:
                continue
            sub = self.substores[survey]
            rows = sorted(rows)
            cutouts = sub.get_cutouts(
                [sub.index_map[r] for r in rows],
                [(float(self.store.ra[r]), float(self.store.dec[r])) for r in rows],
                self._crop_size,
                self.store.disc_padding,
            )
            reads[survey] = dict(zip(rows, cutouts))
        return reads

    def _serve_views(self, row: int, wanted: Sequence[str], reads: dict) -> dict[str, torch.Tensor]:
        """One source's (C, H, W) views of the wanted surveys, under one augmentation, as _sample serves them."""
        import astropy.units as u
        from astropy.coordinates import ICRS, SkyCoord

        centre = SkyCoord(ra=float(self.store.ra[row]) * u.deg, dec=float(self.store.dec[row]) * u.deg, frame=ICRS)
        groups, wcs, scales, mask = [], [], [], []
        for survey in self.surveys:
            if survey not in wanted:
                groups.append(None), wcs.append(None), scales.append(None), mask.append(False)
                continue
            cutout, w = reads[survey][row]
            groups.append(self.preprocess(cutout, self.has_freq_axis[survey]))
            wcs.append(w.celestial)
            scales.append(tuple(self.pixel_scale[survey][self.substores[survey].index_map[row]]))
            mask.append(True)
        views = self.augment(groups, wcs, scales, mask, centre, self.rng)
        if self.final_pixel_size is not None:
            views = self.resize_views(views, mask, self.final_pixel_size)
        views = self.postprocess(views, mask)
        return {s: v.float() for s, v in zip(self.surveys, self._unwrap(self.surveys, views, mask)) if v is not None}

    def _plan(self, row: int):
        anchor = self.surveys[int(self.anchor[row])]
        nrows = self.neighbour_rows[row]
        return row, anchor, nrows[nrows >= 0][: self.max_neighbors]

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Sequence[int]):
        if self._in_memory is None:
            self.resolve_in_memory(num_workers=0, local_world_size=1)
        plans = [self._plan(int(self.subset_indices[i])) for i in indices]
        need = {survey: set() for survey in self.surveys}
        for row, anchor, nrows in plans:
            for survey in self.surveys:
                need[survey].add(row)
            need[anchor].update(int(r) for r in nrows)
        reads = self._read_rows(need)

        samples = []
        for row, anchor, nrows in plans:
            other = next(s for s in self.surveys if s != anchor)
            views = self._serve_views(row, self.surveys, reads)
            neighbours = [self._serve_views(int(r), [anchor], reads)[anchor] for r in nrows]
            target = views[anchor]
            sameins = torch.stack(neighbours) if neighbours else torch.empty(0, *target.shape)
            metadata = {"anchor_survey": anchor, "idx": row, "num_same_instrument": len(neighbours)}
            samples.append((target, views[other], sameins, metadata))
        return samples


def save_statistics(args):
    ds = S2ZRadioNeighboursDataset(args.store, args.config, "train", in_memory=False)
    stats = ds.postprocess.statistics
    if stats is None:
        raise SystemExit(f"{args.config} has no postprocessing normalise step; nothing to measure")
    out = {"statistics": {s: list(v) for s, v in stats.items()}, "store": str(args.store),
           "config": str(args.config), "n_train": len(ds)}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"Wrote {args.out}: {out['statistics']}")


def read_statistics(path) -> dict:
    return {s: tuple(v) for s, v in json.loads(Path(path).read_text())["statistics"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("statistics", help="Measure the normalisation over the training split")
    s.add_argument("--store", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=save_statistics)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
