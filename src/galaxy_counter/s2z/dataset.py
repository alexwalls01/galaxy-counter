"""
S2ZNeighboursDataset: NeighborsDataset's samples (target, samegal, sameins, metadata) served by
survey2zarray from a dataset store. Batch with galaxy_counter.neighbors.collate_neighbors.

The split comes from the catalogue's split column. The anchor survey is HSC for even ids, and the
images go through preprocess_raw_image, as in NeighborsDataset. Neighbours can be outside the split,
so cutouts are read by store row with S2ZDataset's internal steps rather than __getitem__.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from galaxy_counter.neighbors import NORM_DICT, preprocess_raw_image
from galaxy_counter.s2z import CUTOUT_ARCSEC, SURVEY_BANDS, survey_store_names
from galaxy_counter.s2z.catalogue import NEIGHBOUR_PREFIX

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}

try:
    from survey2zarray.dataset import S2ZDataset
except ImportError as e:  # pragma: no cover - only without survey2zarray installed
    raise ImportError("galaxy_counter.s2z.dataset needs the survey2zarray package (Python >= 3.13)") from e


def s2z_config(dataset_store: str | Path, split: str, cutout_arcsec: float = CUTOUT_ARCSEC,
               exclude_from_training: bool = False) -> dict:
    """S2ZDataset config for one catalogue split, with no survey2zarray transforms."""
    if split not in SPLIT_CODES:
        raise ValueError(f"split must be one of {list(SPLIT_CODES)}, got {split!r}")
    return {
        "dataset_store": str(dataset_store),
        "splits": {"train": 1.0, "val": 0.0, "test": 0.0, "seed": 0},
        "include": {"split": SPLIT_CODES[split]},
        "exclude": {"exclude_from_training": 1} if exclude_from_training else {},
        "cutout_size": float(cutout_arcsec),
        "preprocessing": {},
        "augmentation": {"train": {}},
    }


class S2ZNeighboursDataset(S2ZDataset):
    """
    NeighborsDataset's samples from a survey2zarray dataset store.

    Args:
        split: 'train', 'val' or 'test' (the catalogue's split column)
        exclude_from_training: drop galaxies marked exclude_from_training (default: train only)
        cutout_arcsec: square served before the centre crop
        in_memory: True, False or 'auto' (S2ZDataLoader decides)
    """

    def __init__(self, dataset_store: str | Path, split: str = "train", max_neighbors: int = 5,
                 exclude_from_training: bool | None = None, cutout_arcsec: float = CUTOUT_ARCSEC,
                 crop_size: int = 48, norm_dict: dict = NORM_DICT, in_memory: bool | str = "auto"):
        if exclude_from_training is None:
            exclude_from_training = split == "train"
        super().__init__(s2z_config(dataset_store, split, cutout_arcsec, exclude_from_training), "train",
                         in_memory=in_memory)
        self.gc_split = split
        self.max_neighbors = int(max_neighbors)
        self.crop_size = int(crop_size)
        self.norm_dict = norm_dict

        self.band_surveys = {survey: survey_store_names(survey) for survey in SURVEY_BANDS}
        expected = [name for names in self.band_surveys.values() for name in names]
        missing = [name for name in expected if name not in self.surveys]
        if missing:
            raise ValueError(f"{self.store.path} lacks the surveys {missing}; it has {self.surveys}")

        # Store rows are in bucket order, not id order
        self.source_ids = np.asarray(self.store.source_id).astype(np.int64)
        row_of_id = np.full(int(self.source_ids.max()) + 1, -1, dtype=np.int64)
        row_of_id[self.source_ids] = np.arange(len(self.source_ids))
        self.row_of_id = row_of_id
        k = 0
        while f"{NEIGHBOUR_PREFIX}{k}" in self.store.extra_columns:
            k += 1
        if k == 0:
            raise ValueError(f"{self.store.path} has no {NEIGHBOUR_PREFIX}0... neighbour columns")
        nbr_ids = np.stack([np.asarray(self.store.extra_columns[f"{NEIGHBOUR_PREFIX}{j}"], dtype=np.int64)
                            for j in range(k)], axis=1)
        known = (nbr_ids >= 0) & (nbr_ids < len(row_of_id))
        self.neighbour_rows = np.where(known, row_of_id[np.where(known, nbr_ids, 0)], -1)
        if ((nbr_ids >= 0) & (self.neighbour_rows < 0)).any():
            raise ValueError(f"{self.store.path}: some neighbours aren't in the store (dropped by survey2zarray?)")
        unserved = {s: len(self.source_ids) - len(self.substores[s].index_map) for s in self.surveys}
        if any(unserved.values()):
            raise ValueError(f"{self.store.path}: galaxies not served by every survey {unserved}; rebuild the "
                             f"catalogue without them (build_stores coverage, catalogue --drop-ids)")
        self._check_size()

    def _check_size(self):
        """Every survey must be served with at least crop_size pixels."""
        size = self.servable_cutout_size
        if size < self.cutout_size - 1e-6:
            raise ValueError(f"{self.store.path} serves only {size:.2f}\" of the {self.cutout_size}\" asked for")
        for survey in self.surveys:
            scale = float(np.max(self.pixel_scale[survey]))
            n = max(1, int(round(size / scale)))
            if n < self.crop_size:
                raise ValueError(f"{survey}: a {size}\" cutout is {n} px at {scale}\"/px, less than {self.crop_size}")

    def _read_rows(self, need: dict[str, set]) -> dict[str, dict]:
        """Cutouts per survey for the given store rows, one read per survey."""
        reads = {}
        for survey, rows in need.items():
            if not rows:
                continue
            sub = self.substores[survey]
            rows = sorted(rows)
            absent = [r for r in rows if r not in sub.index_map]
            if absent:
                raise RuntimeError(f"{survey} doesn't cover store rows {absent[:5]}")
            cutouts = sub.get_cutouts(
                [sub.index_map[r] for r in rows],
                [(float(self.store.ra[r]), float(self.store.dec[r])) for r in rows],
                self._crop_size,
                self.store.disc_padding,
            )
            reads[survey] = dict(zip(rows, cutouts))
        return reads

    def _serve(self, row: int, surveys: Sequence[str], reads: dict) -> dict[str, torch.Tensor]:
        """One galaxy's (1, H, W) view per survey, as S2ZDataset._sample serves them."""
        import astropy.units as u
        from astropy.coordinates import ICRS, SkyCoord

        ra, dec = float(self.store.ra[row]), float(self.store.dec[row])
        centre = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame=ICRS)
        groups, wcs, scales = [], [], []
        for survey in surveys:
            cutout, w = reads[survey][row]
            groups.append(self.preprocess(cutout, self.has_freq_axis[survey]))
            wcs.append(w.celestial)
            scales.append(tuple(self.pixel_scale[survey][self.substores[survey].index_map[row]]))
        views = self.augment(groups, wcs, scales, [True] * len(surveys), centre, self.rng)
        return {survey: view[0][0] for survey, view in zip(surveys, views)}

    def _stack(self, views: dict, survey: str) -> torch.Tensor:
        return torch.cat([views[name] for name in self.band_surveys[survey]], dim=0).float()

    def _plan(self, row: int):
        gid = int(self.source_ids[row])
        anchor = "hsc" if gid % 2 == 0 else "legacy"
        nrows = self.neighbour_rows[row]
        nrows = nrows[nrows >= 0][: self.max_neighbors]
        # NeighborsDataset reads neighbours in id order
        nrows = nrows[np.argsort(self.source_ids[nrows], kind="stable")]
        return row, gid, anchor, nrows

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Sequence[int]):
        if self._in_memory is None:
            self.resolve_in_memory(num_workers=0, local_world_size=1)
        plans = [self._plan(int(self.subset_indices[i])) for i in indices]
        need = {survey: set() for survey in self.surveys}
        for row, _, anchor, nrows in plans:
            for survey in self.surveys:
                need[survey].add(row)
            for survey in self.band_surveys[anchor]:
                need[survey].update(int(r) for r in nrows)
        reads = self._read_rows(need)

        def prep(img, survey):
            return preprocess_raw_image(img, survey, self.crop_size, self.norm_dict)

        samples = []
        all_surveys = list(self.surveys)
        for row, gid, anchor, nrows in plans:
            views = self._serve(row, all_surveys, reads)
            hsc, legacy = prep(self._stack(views, "hsc"), "hsc"), prep(self._stack(views, "legacy"), "legacy")
            neighbours = [prep(self._stack(self._serve(int(r), self.band_surveys[anchor], reads), anchor), anchor)
                          for r in nrows]
            if anchor == "hsc":
                target, samegal = hsc[:4], legacy
            else:
                target, samegal = legacy, hsc[:4]
            sameins = (torch.stack(neighbours, dim=0)[:, :4] if neighbours
                       else torch.empty(0, 4, self.crop_size, self.crop_size))
            metadata = {"anchor_survey": anchor, "idx": gid, "num_same_instrument": len(neighbours)}
            samples.append((target, samegal, sameins, metadata))
        return samples

    def raw_images(self, ids: Sequence[int]) -> dict[str, np.ndarray]:
        """Served, unpreprocessed images of any galaxies in the store: {'hsc': (n, 5, H, W), 'legacy': (n, 4, H, W)}."""
        rows = [int(self.row_of_id[i]) if 0 <= i < len(self.row_of_id) else -1 for i in ids]
        if min(rows, default=0) < 0:
            raise KeyError(f"ids not in the store: {[i for i, r in zip(ids, rows) if r < 0][:5]}")
        reads = self._read_rows({survey: set(rows) for survey in self.surveys})
        out = {survey: [] for survey in SURVEY_BANDS}
        for row in rows:
            views = self._serve(row, list(self.surveys), reads)
            for survey in SURVEY_BANDS:
                out[survey].append(self._stack(views, survey).numpy())
        return {survey: np.stack(v) for survey, v in out.items()}
