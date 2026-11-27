"""Check the shipped inputs and zero-initialized macro adapters before training."""
import argparse
from pathlib import Path

import torch

from src.t10_cis_pilot import validate_pilot_fit
from src.t11_models import MODELS, T11Model, orthogonality, vanilla_source


def check(reference_dir, fit_dir, device):
    validate_pilot_fit(fit_dir)
    torch.manual_seed(42)
    for kind in MODELS:
        _, checkpoint = vanilla_source(kind, reference_dir)
        original = T11Model(checkpoint).to(device).eval()
        candidate = T11Model(checkpoint, n_macro=32).to(device).eval()
        with torch.no_grad():
            n = 8 if kind == "cellina_gat" else 4
            features = checkpoint["n_features"]
            counts = torch.rand((n, features), device=device) * 4
            spatial = torch.rand_like(counts)
            macro = torch.randn((4, 32), device=device)
            library = torch.full((4,), 1000., device=device)
            if kind == "cellina_gat":
                edges = torch.tensor([[4, 5, 6, 7], [0, 1, 2, 3]], device=device)
                latent = original.base.encode(counts, spatial, edges, 4)
            else:
                latent = original.base.encode(counts, spatial)
            before = original.readout(latent, library, macro)
            after = candidate.readout(latent, library, macro)
            torch.testing.assert_close(before, after, atol=1e-5, rtol=2e-5)
            assert after.shape == (4, checkpoint["n_genes"])
        spatial_latent = latent["qsm"].detach().requires_grad_(True)
        penalty = orthogonality(spatial_latent, macro)
        penalty.backward()
        assert torch.isfinite(spatial_latent.grad).all()
        print(f"{kind}: inherited checkpoint, zero-weight macro parity, and orthogonality gradient passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    check(args.reference_dir, args.fit_dir, args.device)
