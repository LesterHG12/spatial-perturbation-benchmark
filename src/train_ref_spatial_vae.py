"""Train the standalone reference VAE on the frozen Mouse 2 control fold."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.phase2_runtime import FrozenData, deadline_check, save_json
from src.ref_spatial_vae import RefSpatialVAE, ref_vae_loss
from src.t05_quality import RULE, assert_training_sanity, quality_gates, zone_diagnostic_flag
from src.t05_train_observational_models import probe, validate

MOUSE = "GSM9659883"
NAME = "refspatialvae"


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use at least one epoch and a batch size of at least two")
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "training_resume.pt"
    checkpoint = out / f"{NAME}_{MOUSE}.pt"
    run_id = {
        "heldout_mouse": MOUSE, "batch_size": args.batch_size,
        "seal_sha256": hashlib.sha256(Path("outputs/phase3_resume_seal.json").read_bytes()).hexdigest(),
        "code_sha256": {
            name: hashlib.sha256(Path("src", name).read_bytes()).hexdigest()
            for name in ("ref_spatial_vae.py", "train_ref_spatial_vae.py", "phase2_runtime.py",
                         "t05_train_observational_models.py")
        },
    }
    audit_path = out / "training_audit.json"
    if audit_path.is_file() and checkpoint.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["run_id"] == run_id and audit["status"] == "passed":
            assert_training_sanity(audit)
            print(json.dumps(audit), flush=True)
            return

    data = FrozenData(MOUSE, sparse_targets=True)
    # The reference model uses precomputed one-hop means, so only roots are needed.
    train, val = {"roots": data.train}, {"roots": data.val}
    assert (len(data.train), len(data.val), len(data.features), len(data.genes)) == (96300, 77816, 3045, 28990)
    model_kwargs = dict(n_features=len(data.features), n_genes=len(data.genes), n_domains=len(data.domain_names))
    model = RefSpatialVAE(**model_kwargs).to(data.device)
    disc = list(model.discriminator.parameters())
    disc_ids = {id(p) for p in disc}
    vae = [p for p in model.parameters() if id(p) not in disc_ids]
    optimizer = torch.optim.Adam(vae, lr=1e-3)
    disc_optimizer = torch.optim.Adam(disc, lr=1e-3)
    frequency = np.bincount(data.domains[data.train], minlength=model_kwargs["n_domains"])
    weights = torch.as_tensor(1 / np.sqrt(np.maximum(frequency, 1)), device=data.device, dtype=torch.float32)
    weights /= weights.mean()
    rng = np.random.default_rng(42)
    history, best, stale = [], float("inf"), 0
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["run_id"] != run_id:
            raise ValueError("Training inputs or configuration changed. Choose a fresh run directory.")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        disc_optimizer.load_state_dict(state["disc_optimizer"])
        history, best, stale = state["history"], state["best"], state["stale"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device=data.device)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Resume file requires its best checkpoint at {checkpoint}")
        del state

    for epoch in range(len(history), args.epochs):
        if epoch >= 20 and stale >= 12:
            break
        deadline_check()
        started = time.monotonic()
        model.train()
        order = rng.permutation(len(data.train))
        total_loss, total_cells = 0., 0
        for start in range(0, len(order), args.batch_size):
            deadline_check()
            rows = order[start:start + args.batch_size]
            ids, latent, decoded = data.forward(model, train, rows)
            target = data.target_counts(ids)
            labels = torch.as_tensor(data.domains[train["roots"][rows]], dtype=torch.long, device=data.device)
            for parameter in disc:
                parameter.requires_grad_(True)
            disc_optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model.discriminator(latent["z"].detach()), labels, weight=weights).backward()
            disc_optimizer.step()
            for parameter in disc:
                parameter.requires_grad_(False)
            objective, _, _ = ref_vae_loss(model, latent, decoded, target, min(1., (epoch + 1) / 20))
            domain_loss = F.cross_entropy(model.s_classifier(latent["s"]), labels, weight=weights)
            intrinsic_loss = F.cross_entropy(model.discriminator(latent["z"]), labels, weight=weights)
            loss = objective + domain_loss - intrinsic_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reference VAE training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae, 10.)
            optimizer.step()
            total_loss += loss.item() * len(rows)
            total_cells += len(rows)
        # Validation uses the original full-gene pseudobulk reconstruction metric.
        metrics = validate(model, data, val, args.batch_size, vae_objective=ref_vae_loss)
        if not np.isfinite(metrics["val_loss"]):
            raise FloatingPointError("Non-finite reference VAE validation loss")
        history.append({"epoch": epoch + 1, "train_loss": total_loss / total_cells,
                        "seconds": time.monotonic() - started, **metrics})
        weights_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if metrics["val_loss"] < best - 1e-4:
            best, stale = metrics["val_loss"], 0
            save_checkpoint(checkpoint, {
                "kind": NAME, "state_dict": weights_cpu, **model_kwargs,
                "heldout": MOUSE, "epoch": epoch + 1, "validation": metrics,
                "feature_indices": data.features, "full_gene_indices": data.full_indices,
                "run_id": run_id,
            })
        else:
            stale += 1
        save_checkpoint(latest, {
            "run_id": run_id, "state_dict": weights_cpu, "optimizer": optimizer.state_dict(),
            "disc_optimizer": disc_optimizer.state_dict(), "history": history, "best": best,
            "stale": stale, "rng": rng.bit_generator.state, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device=data.device),
        })
        save_json(out / "training_history.json", history)
        print(json.dumps(history[-1]), flush=True)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    try:
        zone = probe(model, data, train, val, args.batch_size)
    except ValueError as exc:
        zone = {"status": "not_estimable", "reason": str(exc)}
    gates = quality_gates(saved["validation"])
    audit = {
        "task": "T05_reference_for_T10", "model": NAME, "heldout_mouse": MOUSE,
        "status": "passed" if all(gates.values()) else "failed_quality_gate",
        "validation": saved["validation"], "quality_gates": gates, "training_sanity_rule": RULE,
        "run_id": run_id, "zone_probe_is_gating": False, "probe": zone,
        "diagnostic_flags": {"zone_probe_drop_ge_40pct": zone_diagnostic_flag(zone)},
        "best_epoch": saved["epoch"], "epochs_run": len(history), "checkpoint": str(checkpoint),
        "train_cells": len(data.train), "validation_cells": len(data.val),
        "train_targeting_cells": 0, "train_graph_nodes_all_clean": True,
        "validation_use": "clean control loss for early stopping and reconstruction check",
        "architecture": "one-hop mean graph pooling, independent 32D z and 16D s encoders, full-gene NB decoder",
        "precision": "FP32", "macro_basis_in_vanilla": False,
    }
    save_json(audit_path, audit)
    print(json.dumps(audit), flush=True)
    assert_training_sanity(audit)


if __name__ == "__main__":
    main()
