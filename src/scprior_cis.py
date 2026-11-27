"""Apply exploratory dissociated shifts to matched spatial sender controls."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ALIASES = {"Ndufaf": "Ndufaf2", "Rbfox": "Rbfox3"}
METHOD = "scprior_matched"


def sender_states(data, labels, wt, folder):
    path = Path(folder) / "gse274058_exploratory_matched_cis_shifts.npz"
    with np.load(path, allow_pickle=False) as archive:
        genes = archive["genes"].astype(str)
        guides = archive["guide_features"].astype(str)
        shifts = archive["shifts"].copy()
    if shifts.shape != (len(guides), len(genes)) or not np.isfinite(shifts).all():
        raise ValueError("Invalid dissociated shifts")
    frequencies = Counter(genes)
    gene_index = {gene: i for i, gene in enumerate(genes) if frequencies[gene] == 1}
    model_genes = data.genes[data.full_indices].astype(str)
    model_positions = np.asarray([i for i, gene in enumerate(model_genes) if gene in gene_index])
    source_positions = np.asarray([gene_index[model_genes[i]] for i in model_positions])
    locus_to_shift = {}
    for i, guide in enumerate(guides):
        if not guide.endswith("_gRNA"):
            raise ValueError(f"Unexpected guide feature {guide}")
        locus = guide[:-5]
        locus = ALIASES.get(locus, locus)
        if locus in locus_to_shift:
            raise ValueError(f"Duplicate locus {locus}")
        locus_to_shift[locus] = i
    state = wt.clone()
    positions = torch.as_tensor(model_positions, device=data.device)
    for locus, shift_index in locus_to_shift.items():
        rows = torch.as_tensor(np.flatnonzero(labels == locus), device=data.device, dtype=torch.long)
        if not len(rows):
            continue
        target = np.flatnonzero(model_genes == locus)
        if len(target) != 1:
            raise ValueError(f"Target missing or ambiguous in model: {locus}")
        selected = wt.index_select(0, rows)
        delta = torch.as_tensor(shifts[shift_index, source_positions], device=data.device, dtype=wt.dtype)
        selected[:, positions] = (selected[:, positions] + delta).clamp_min(0)
        selected[:, int(target[0])] = 0
        state.index_copy_(0, rows, selected)
    return {METHOD: state}, {
        "fitted_loci": sorted(locus_to_shift),
        "mapped_genes": len(model_positions),
        "units": "linear counts per 10000",
        "intervention": "matched dissociated shift plus hard target zero, clipped at zero",
        "status": "exploratory; animal overlap and cell type annotations unverified",
    }
