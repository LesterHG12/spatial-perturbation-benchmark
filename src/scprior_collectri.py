"""Restricted exploratory scPrior sender intervention using frozen CollecTRI edges."""
from pathlib import Path
import numpy as np
import torch
from src.scprior_cis import sender_states as unmasked_states

METHOD = "scprior_collectri"


def sender_states(data, labels, wt, folder):
    unmasked, audit = unmasked_states(data, labels, wt, folder)
    panel_path = Path(folder).parent / "t10_denoised_training_panel.npz"
    with np.load(panel_path, allow_pickle=False) as panel:
        edges = set(zip(panel["sources"].astype(str), panel["targets"].astype(str)))
    genes = data.genes[data.full_indices].astype(str)
    positions = {gene: i for i, gene in enumerate(genes)}
    loci = sorted({source for source, target in edges if target in positions})
    state = wt.clone()
    for locus in loci:
        rows = torch.as_tensor(np.flatnonzero(labels == locus), device=data.device, dtype=torch.long)
        if not len(rows):
            continue
        columns = [positions[target] for source, target in edges if source == locus and target in positions]
        columns = sorted(set(columns + [positions[locus]]))
        selected = wt.index_select(0, rows)
        changed = unmasked["scprior_matched"].index_select(0, rows)
        selected[:, columns] = changed[:, columns]
        state.index_copy_(0, rows, selected)
    return {METHOD: state}, {
        **audit,
        "fitted_loci": loci,
        "intervention": "dissociated shifts restricted to directed CollecTRI edges, plus hard target zero",
        "panel_path": str(panel_path),
        "note": "restricted panel; hard-zero target dose follows the existing pilot",
    }
