# galaxy-counter

Refactored core galaxy-counter code extracted from `tess-generative`, focused on:
- neighbors double-FM model
- contrastive baseline
- downstream evaluation
- neighbor search

## Layout
- `src/galaxy_counter/`: core package code
- `experiments/aion_benchmark/`: migrated experiment scripts
- `experiments/visualization/`: migrated visualization scripts
- `data/metadata/`: overlap CSVs required by downstream preparation
- `scripts/`: runnable entrypoint wrappers and data-preparation scripts
- `configs/paths.example.yaml`: example external data paths

## Setup

Install the package in editable mode (required before running any scripts — otherwise `galaxy_counter` will not be found as a module):
```bash
cd galaxy-counter   # or wherever you cloned the repo
conda activate torchenv
pip install -e .
```

This is a one-time step per environment. After this, all scripts and SLURM jobs that use `torchenv` will be able to import `galaxy_counter`.

For `galaxy_counter.s2z` (survey2zarray stores, Python >= 3.13), install [survey2zarray](https://github.com/alexwalls01/survey2zarray) from its clone, then `pip install -e ".[s2z]"`.

## Environment variables (optional)
- `GALAXY_COUNTER_NEIGHBORS_H5`: neighbors HDF5 path
- `GALAXY_COUNTER_PRECOMPUTED_H5`: precomputed neighbor batches HDF5 path
- `GALAXY_COUNTER_CHECKPOINT_DIR`: output checkpoint directory
- `GALAXY_COUNTER_FIGURES_DIR`: where neighbours training saves its latent-space UMAP figures (default `./figures`)
- `GALAXY_COUNTER_S2Z_STORE`: survey2zarray dataset store to train from instead (`--s2z-store`)

## Common commands
```bash
# Data preparation (run once before training)
# pre-bake NeighborsDataset into HDF5 shards (see --help for batch size, workers, etc.)
python scripts/save_neighbor_shards.py --source-h5 /path/to/neighbours.h5 --output-dir /path/to/neighbor_batches
# merge shards into train/val Virtual Datasets (written next to the shards by default)
python scripts/merge_neighbor_shards.py --input-dir /path/to/neighbor_batches

# Training and evaluation
scripts/run_neighbors_train.sh
scripts/run_baseline_train.sh
scripts/run_downstream_prepare.sh --checkpoint /path/to/model.ckpt --module double_train_fm_neighbors.py --suffix myrun
scripts/run_downstream_predict.sh --suffix myrun
scripts/run_neighbor_search.sh --checkpoint /path/to/model.ckpt --module double_train_fm_neighbors.py --suffix myrun
```
