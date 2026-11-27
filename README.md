# Audit, Diagnose, Fix

This repository reproduces the zero-shot spatial perturbation benchmark on mouse hippocampus Stereo-seq and lung SPAC-seq. It contains the frozen experiment tables, vector figures, code, and figure builders. Animal-held-out scoring uses Systema-centered receiver responses and an independently discovered DE panel. The frozen DE-weighted panel is retained in the tables for continuity.

| Cohort | Matched centers | High-reproducibility loci | Evaluation |
| --- | ---: | ---: | --- |
| Hippocampus Stereo-seq | 1,807 | 12 of 17 | Animal rotations for the initial benchmark and Mouse 2 for the final ablation |
| SPAC-seq lung | 602 | 34 of 41 | Observational ablation on M003 (226 matched centers, 162 high-tier centers) and supervised CONCERT across three held-out-mouse folds |

- [Paper tables, source files, and final audits](outputs/paper_tables_summary.md)
- [Hippocampus figures](outputs/paper_figures)
- [SPAC-seq ablation PDF](outputs/paper_figures/spac_replication/spac_indomain_ablation.pdf)
- [Reproduction instructions](REPRODUCE.md)
- [Downloadable replay bundles](https://github.com/LesterHG12/spatial-perturbation-benchmark/releases/tag/v1.0.0) and [their SHA-256 manifest](release-manifest.json)
- [Experiment specification](experiment_spec.yaml) and [executed settings](configs/resolved_execution.json)

## Regenerate the paper figures and tables

From the repository root, use Python 3.12 or 3.13 in a clean environment.

```bash
python -m pip install -r requirements-tables.txt
python -m src.t13_paper_figures
python -m scripts.build_spac_paper_summary
python verify_pipeline_contracts.py --phase 3 --artifact_dir outputs
python verify_pipeline_contracts.py --phase 4 --artifact_dir outputs
```

These commands use the committed results and require no model fitting. The reproduction guide also covers restoring checkpoints and replaying the CPU audits or training with CUDA.

## Data and upstream code

The study downloads and their licenses are maintained by the original providers. See [source provenance and acknowledgments](THIRD_PARTY.md) for GEO, the SPAC-seq Data Archive, and the pinned model revisions. The GitHub release contains analysis inputs and predicted responses derived for this benchmark. Source count downloads are retrieved from the study repositories.
