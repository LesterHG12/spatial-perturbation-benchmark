# Reproduce the benchmark

Run commands from the repository root. Keep the release reference files intact by performing new training and raw-data reconstruction in a separate checkout. GPU and CPU kernels can produce slightly different ranks for small perturbation shifts. The archived predictions and scorer provide the exact numerical reference.

## 1. Rebuild the paper or validate the frozen tables

Install `requirements-tables.txt` and use the commands in [README](README.md). The [paper tables](outputs/paper_tables_summary.md) link each result to its source. The two SPAC-seq ablation axes use the M003-independent all-gene and DE metrics. The 3-mouse DE weights are a sensitivity measure and include M003 in discovery. The final audit files show the panel decomposition, cis shuffle, and CONCERT sign and clipping checks.

## 2. Restore replay inputs and run CPU inference

The release bundles preserve repository-relative paths and include byte counts and SHA-256 digests. The downloader checks each archive and refuses to replace a different local file. For offline use, provide `--from-dir /path/to/assets` after obtaining the files from the release page.

```bash
python scripts/fetch_replication.py spac-replay hippocampus-inputs hippocampus-checkpoints hippocampus-scoring
python scripts/bootstrap_external.py
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m pip install --only-binary=:all: torch-scatter==2.1.2 torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.9.0+cpu.html
python -m scripts.fetch_study_data priors
```

The public bundles require several GiB to download and unpack. PyG extension wheels depend on the platform and Python version. The CPU environment above records the principal packages used by the local SPAC-seq analysis. The `scripts/setup_phase2_gpu.sh` environment records the separate PyTorch 2.6/CUDA 12.4 setup used by the original observational training.

### SPAC-seq

Set `NUMBA_CACHE_DIR` to a writable project directory before importing Numba (for example, `export NUMBA_CACHE_DIR="$PWD/.cache/numba"` in Bash). Define these abbreviations in Bash or substitute the corresponding paths directly in PowerShell.

```bash
SPAC=outputs/spac_replication/gpu_indomain
ENG="$SPAC/mit_engaging"
OBS="$ENG/imported_full_results/spac-indomain/results/training"
SUP="$ENG/imported_full_results/spac-concert/results/training"
python -m src.analyze_spac_indomain --observational "$OBS" --concert "$SUP"
python -m src.spac_indomain_fixes --device cpu
python -m scripts.audit_spac_final scores
python -m scripts.audit_spac_final shuffle
python -m scripts.audit_spac_final concert
```

For a read-only check of the saved results, run the three final audit commands against the existing tables and predictions before running the builders. Regeneration can replace reference outputs in that checkout. `src.spac_indomain_fixes` uses the frozen M003 checkpoints, selects the macro heads on clean held-out controls, and fits the lightweight biophysical adapters with the saved cohort and seeds. `src.spac_indomain_jacobian` takes the same imported observational results for exact gradients.

### Hippocampus

```bash
python -m scripts.audit_hippocampus_table_blanks baseline
python -m scripts.audit_hippocampus_table_blanks jacobians
python -m src.t13_identifiability
```

`src.t13_cpu_summary` consumes the `t12_profiles.npz` files, the original observational scores, and the frozen independent discovery panels. `src.t12_cpu_benchmark` can regenerate the T12 inference profiles from the restored checkpoints. The `src.train_t11` entry point and the T11 notebook specify the original macro deconfounding trials. The `spatial_phase4_refspatialvae_t10.ipynb` notebook and `src.train_ref_spatial_vae` document the reference backbone fit. The checkpoints preserve the fitted versions used in the final figures.

## 3. Rebuild cohort inputs from study files

### Hippocampus Stereo-seq

```bash
python -m scripts.fetch_study_data hippocampus
python -m scripts.fetch_study_data priors
python -m src.t00_consolidate_gef --output data/hippo_stereoseq.h5ad
python -m src.t00_export_priors
python -m src.t00_audit
python -m src.t01_curate_graphs
python -m src.t02_ground_truth
python -m src.t03_calibrated_ceiling
```

The exact annotation table is included. To rerun annotation itself, first consolidate at the default raw path, then run `src.t00_annotate` with the archived Allen trimmed means. The curated T01 AnnData is larger than a GitHub release file. Phase 1's file-hash checks refer to the original serialized curated object, so a newly generated object can have different bytes across platforms even when its counts and tables agree. Use the repo's scientific gates and compare replications against the reference summaries. `scripts.prepare_phase2` builds the exact graph inputs, and `src.t04_baselines` fits train-only baselines.

### SPAC-seq lung

```bash
python -m scripts.fetch_study_data spac
python -m src.prepare_spac_seq_raw
python -m src.spac_replication
python -m src.spac_ceiling
python -m src.spac_multiring_followup
python -m scripts.stage_spac_gpu_counts
python -m scripts.stage_spac_gpu_scoring
```

The archived cohort manifest pins all 602 exact matched centers, 34 high-tier scored loci, and the 2,787-gene feature order. The wider frozen-transfer cohort is reported separately. If the public portal changes, download the nine files through the original portal into the per-sample paths and verify the receipt checksums before assembly.

## 4. GPU training and counterfactual prediction

The code can run on your own CUDA system or in a scheduler allocation. The shell drivers from the original run include lifecycle and Slurm settings. To run on another host, use the commands below directly from the project root with the prepared inputs and an appropriate GPU environment.

**Hippocampus.** The nine observational fits are the three `--model` values `cellina_mlp`, `cellina_gat`, and `spatialprop` for each of `GSM8449354`, `GSM9659883`, and `GSM9659884`. On the original environment:

```bash
python -m src.t05_train_observational_models --heldout GSM9659883 --model cellina_mlp --epochs 100 --batch-size 1024
python -m src.t06_predict_counterfactuals --heldout GSM9659883 --model cellina_mlp --batch-size 256 --capture-spectral
python -m src.t06_predict_counterfactuals --heldout GSM9659883 --model cellina_mlp --batch-size 256 --oracle
python -m src.t09_diag_jacobian --model cellina_mlp --batch-size 32
```

Repeat across the model and fold list, with `--capture-spectral`, `--oracle`, and Jacobians restricted to the primary Mouse 2 analysis. Run `t06_predict_counterfactuals` for `linear_cis_shift` on each fold and then `src.t06_score_benchmark`. The T07 and T08 modules score the measured Oracle and spectral diagnostics. The original final T10–T13 CPU steps are in [the protocol](gpt_6_1_sol_autonomous_execution_protocol_and_task_prompts.md) and the corresponding source files. The frozen outcomes and calibrated departures are recorded in [executed settings](configs/resolved_execution.json) and the [paper tables](outputs/paper_tables_summary.md).

**SPAC-seq.** Run the following on a single GPU for each of the three observational architectures on M003 and each CONCERT fold on M001–M003.

```bash
SPAC=outputs/spac_replication/gpu_indomain
python -m src.spac_indomain --input-dir "$SPAC" --out-dir runs/spac-observational --heldout M003 --model cellina_mlp
python -m src.spac_indomain_concert --input-dir "$SPAC" --out-dir runs/spac-concert --heldout M003 --epochs 100
```

After fitting, `src.predict_spac_indomain` takes the pinned LR mask `lr_panel.npz`, available inside the archived CONCERT code package at `outputs/spac_replication/gpu_indomain/mit_engaging/spac_mit_concert_code.tar.gz` or exportable from `src.spac_indomain_jacobian.feature_masks` on the `scoring_contract.npz` gene axis. Then pass the two `runs/.../training` directories to `src.analyze_spac_indomain`. The release includes the native predictions used by the paper, checkpoint hashes, scoring contract, and final audit tables.
