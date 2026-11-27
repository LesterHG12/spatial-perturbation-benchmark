"""Repair only disconnected-component zero-mode selection; preserve completed denoiser layers."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import json
from pathlib import Path
import anndata as ad
import h5py
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

np.random.seed(42)
threadpool_limits(4)


def main():
    audit_path = Path("outputs/t01_graph_audit.json")
    original = json.loads(audit_path.read_text())
    assert original["status"] == "passed"
    history = Path("outputs/t01_graph_audit_before_nullmode_repair.json")
    assert not history.exists(), "Repair history exists; inspect before retrying"
    history.write_text(json.dumps(original, indent=2) + "\n")
    original["status"] = "validating_nontrivial_macro_modes"
    audit_path.write_text(json.dumps(original, indent=2) + "\n")
    Path("logs/t01_graph_audit.json").write_text(audit_path.read_text())
    with h5py.File("data/processed/hippo_curated.h5ad", "a") as handle:
        obs = ad.io.read_elem(handle["obs"])
        distances = ad.io.read_elem(handle["obsp/knn_15_distances"])
        spectral = []
        for section in sorted(obs.section_id.unique()):
            rows = np.flatnonzero((obs.section_id == section).to_numpy())
            local = distances[rows][:, rows].tocoo()
            weights = np.exp(-(local.data ** 2) / (2 * 100.0**2)).astype(np.float64)
            adjacency = sparse.csr_matrix((weights, (local.row, local.col)), shape=(len(rows), len(rows)))
            adjacency = adjacency.maximum(adjacency.T)
            components = connected_components(adjacency, directed=False, return_labels=False)
            degrees = np.asarray(adjacency.sum(axis=1)).ravel()
            invroot = 1.0 / np.sqrt(degrees)
            laplacian = sparse.eye(len(rows), format="csr") - adjacency.multiply(invroot[:, None]).multiply(invroot[None, :]).tocsr()
            eigenvalues, eigenvectors = eigsh(laplacian, k=16 + components, sigma=-0.001, which="LM", tol=1e-5,
                                              v0=np.random.default_rng(42).normal(size=len(rows)))
            order = np.argsort(eigenvalues)
            chosen = order[eigenvalues[order] > 1e-9][:16]
            assert len(chosen) == 16
            basis = eigenvectors[:, chosen]
            residual = np.linalg.norm(laplacian @ basis - basis * eigenvalues[chosen])
            assert residual < 1e-5, f"Spectral residual too large: {residual}"
            for column in range(16):
                if basis[np.argmax(np.abs(basis[:, column])), column] < 0:
                    basis[:, column] *= -1
            composition = handle["obsm/macro_basis"][rows, 16:]
            anchors = composition - composition.mean(axis=0)
            left, _, right = np.linalg.svd(basis.T @ anchors, full_matrices=False)
            basis = basis @ (left @ right)
            assert np.allclose(basis.T @ basis, np.eye(16), atol=1e-4)
            handle["obsm/macro_basis"][rows, :16] = basis.astype(np.float32)
            spectral.append({"section_id": str(section), "n_spatial_components": int(components),
                             "computed_eigenvalues": eigenvalues[order].tolist(), "nontrivial_eigenvalues": eigenvalues[chosen].tolist(),
                             "spectral_residual": float(residual), "alignment": "composition-anchored orthogonal Procrustes; all null modes excluded"})
            print(f"Verified {section}: {components} null modes excluded, 16 positive modes retained", flush=True)
        assert np.isfinite(handle["obsm/macro_basis"][:]).all()
    original.update({"status": "passed", "spectral_audit": spectral, "nullmode_repair": "All component null modes excluded; denoising and splits preserved"})
    for p in ["outputs/t01_graph_audit.json", "logs/t01_graph_audit.json"]:
        Path(p).write_text(json.dumps(original, indent=2) + "\n")
    print("T01 passed after complete non-trivial-mode validation", flush=True)


if __name__ == "__main__":
    main()
