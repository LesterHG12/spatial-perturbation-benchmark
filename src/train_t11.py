"""Warm-start one T11 orthogonality trial and validate it on the clean fold."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.phase2_graphs import make_graph_pack
from src.phase2_runtime import FrozenData, deadline_check, save_json
from src.t05_quality import RECONSTRUCTION_MIN
from src.t11_models import (
    MODELS, MOUSE, PENALTIES, TWIN_WEIGHT, T11Model, encode_control, loss_nb,
    orthogonality, read_inputs, sha256, trial_name, vanilla_source,
)
from src.train_ref_spatial_vae import save_checkpoint


def control_packs(data, model_name):
    if model_name != "cellina_gat":
        return None, None
    path = Path(f"data/processed/phase2_graphs/{MOUSE}_train.npz")
    if not path.is_file():
        print("Building only the missing clean-training GAT graph pack.", flush=True)
        allowed = np.zeros(len(data.obs), dtype=bool)
        allowed[data.train] = True
        pack = make_graph_pack(data.graph, data.train, allowed)
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, **pack)
        temp.replace(path)
        del pack
    return data.load_pack("train"), data.load_pack("val")


@torch.inference_mode()
def validation(data, model, macro, pack, batch_size):
    model.eval()
    prediction = torch.zeros(len(data.genes), dtype=torch.float64, device=data.device)
    truth = torch.zeros_like(prediction)
    spatial_means = []
    nll_sum = 0.
    for start in range(0, len(data.val), batch_size):
        deadline_check()
        rows = np.arange(start, min(start + batch_size, len(data.val)))
        cells = data.val[rows]
        latent = encode_control(model, data, cells, pack, rows)
        library = data.library[cells]
        decoded = model.decode(latent, library, macro[cells], deterministic=True)
        counts = data.target_counts(torch.as_tensor(cells))
        _, nll, _ = loss_nb(model, latent, decoded, counts)
        nll_sum += float(nll) * len(rows)
        prediction += (decoded["px_rate"] / library[:, None].clamp_min(1)).sum(0, dtype=torch.float64)
        truth += (counts / library[:, None].clamp_min(1)).sum(0, dtype=torch.float64)
        spatial_means.append(latent["qsm"])
    return {
        "val_loss": nll_sum / len(data.val),
        "val_recon_pearson": float(np.corrcoef(prediction.cpu().numpy(), truth.cpu().numpy())[0, 1]),
        "val_orthogonality": float(orthogonality(torch.cat(spatial_means), macro[data.val])),
    }


def train(args):
    out = args.run_dir / args.model / trial_name(args.penalty)
    out.mkdir(parents=True, exist_ok=True)
    path, vanilla = vanilla_source(args.model, args.reference_dir)
    identity = {
        "model": args.model, "heldout_mouse": MOUSE, "lambda_orth": args.penalty,
        "batch_size": args.batch_size, "epochs": args.epochs, "device": args.device, "vanilla_sha256": sha256(path),
        "input_sha256": sha256(args.inputs), "seal_sha256": sha256("outputs/phase3_resume_seal.json"),
        "model_code_sha256": sha256("src/t11_models.py"),
        "trainer_code_sha256": sha256("src/train_t11.py"),
    }
    audit_path = out / "audit.json"
    best_path, latest = out / "best.pt", out / "resume.pt"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text())
        if audit["identity"] != identity or not best_path.is_file():
            raise ValueError(f"Existing trial differs from requested inputs: {out}")
        print(json.dumps(audit), flush=True)
        return

    if args.device == "cpu":
        from src.t11_cpu_data import CpuT11Data
        data = CpuT11Data(MOUSE)
    else:
        data = FrozenData(MOUSE, sparse_targets=True)
    np.testing.assert_array_equal(vanilla["full_gene_indices"], data.full_indices)
    macro, mate, coef = read_inputs(args.inputs, data)
    train_pack, val_pack = control_packs(data, args.model)
    root_pos = np.full(len(data.obs), -1, dtype=np.int64)
    root_pos[data.train] = np.arange(len(data.train))
    model = T11Model(vanilla, n_macro=macro.shape[1]).to(data.device)
    adversarial_weight, spatial_weight = vanilla.get("scales") or (1., 1.)
    del vanilla
    discriminator = list(model.base.discriminator.parameters())
    disc_ids = {id(parameter) for parameter in discriminator}
    fitted = [parameter for parameter in model.parameters() if id(parameter) not in disc_ids]
    optimizer = torch.optim.Adam(fitted, lr=1e-3)
    disc_optimizer = torch.optim.Adam(discriminator, lr=1e-3)
    frequency = np.bincount(data.domains[data.train], minlength=len(data.domain_names))
    domain_weights = torch.as_tensor(1 / np.sqrt(np.maximum(frequency, 1)), device=data.device, dtype=torch.float32)
    domain_weights /= domain_weights.mean()
    rng = np.random.default_rng(42)
    history, best_metric, stale = [], float("inf"), 0
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError(f"Resume inputs changed: {out}")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        disc_optimizer.load_state_dict(state["discriminator"])
        history, best_metric, stale = state["history"], state["best_metric"], state["stale"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu_rng"])
        if data.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=data.device)
        del state

    for epoch in range(len(history), args.epochs):
        if epoch >= 20 and stale >= 12:
            break
        model.train()
        order = rng.permutation(len(data.train))
        totals = np.zeros(3)
        n_cells = 0
        for start in range(0, len(order), args.batch_size):
            deadline_check()
            rows = order[start:start + args.batch_size]
            if len(rows) < 2:
                continue
            cells = data.train[rows]
            linked = np.flatnonzero(mate[cells] >= 0)
            other = mate[cells[linked]]
            combined = np.r_[cells, other]
            latent = encode_control(model, data, combined, train_pack, root_pos[combined])
            main = {key: latent[key][:len(rows)] for key in ("z", "s", "qzm", "qzv", "qsm", "qsv")}
            labels = torch.as_tensor(data.domains[cells], dtype=torch.long, device=data.device)
            for parameter in discriminator:
                parameter.requires_grad_(True)
            disc_optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model.base.discriminator(main["z"].detach()), labels, weight=domain_weights).backward()
            disc_optimizer.step()
            for parameter in discriminator:
                parameter.requires_grad_(False)

            decoded = model.decode(main, data.library[cells], macro[cells], deterministic=False)
            counts = data.target_counts(torch.as_tensor(cells))
            elbo, _, _ = loss_nb(model, main, decoded, counts)
            cross_cov = orthogonality(main["qsm"], macro[cells])
            if len(linked):
                first = cells[linked]
                target = data.x[first] - data.x[other] - (macro[first] - macro[other]) @ coef
                pair_delta = main["qsm"][linked] - latent["qsm"][len(rows):]
                twin = F.mse_loss(model.twin_head(pair_delta), target)
            else:
                twin = elbo.new_zeros(())
            spatial = F.cross_entropy(model.base.s_classifier(main["s"]), labels, weight=domain_weights)
            intrinsic = F.cross_entropy(model.base.discriminator(main["z"]), labels, weight=domain_weights)
            loss = (elbo + spatial_weight * spatial - adversarial_weight * intrinsic
                    + args.penalty * cross_cov + TWIN_WEIGHT * twin)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite T11 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted, 10.)
            optimizer.step()
            totals += len(rows) * np.asarray([float(loss.detach()), float(cross_cov.detach()), float(twin.detach())])
            n_cells += len(rows)

        metrics = validation(data, model, macro, val_pack, args.batch_size)
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Non-finite clean validation metric")
        loss_mean, orth_mean, twin_mean = totals / n_cells
        record = {"epoch": epoch + 1, "train_loss": loss_mean, "train_orthogonality": orth_mean,
                  "train_twin_mse": twin_mean, **metrics}
        history.append(record)
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        # Eligible epochs are ranked using the same validation NLL for all lambdas.
        eligible = metrics["val_recon_pearson"] >= RECONSTRUCTION_MIN
        if eligible and metrics["val_loss"] < best_metric - 1e-4:
            best_metric, stale = metrics["val_loss"], 0
            save_checkpoint(best_path, {"state_dict": weights, "identity": identity, "validation": record})
        else:
            stale += 1
        save_checkpoint(latest, {"identity": identity, "state_dict": weights, "optimizer": optimizer.state_dict(),
                        "discriminator": disc_optimizer.state_dict(), "history": history,
                        "best_metric": best_metric, "stale": stale, "rng": rng.bit_generator.state,
                        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device=data.device) if data.device.type == "cuda" else None})
        save_json(out / "history.json", history)
        print(json.dumps({"model": args.model, "lambda_orth": args.penalty, **record}), flush=True)

    best = torch.load(best_path, map_location="cpu", weights_only=False)["validation"] if best_path.is_file() else None
    audit = {"identity": identity, "best": best, "eligible": best is not None, "epochs_run": len(history),
             "train_cells": len(data.train), "validation_cells": len(data.val),
             "train_twin_count": int((mate >= 0).sum()), "twin_weight": TWIN_WEIGHT,
             "adversarial_weight": adversarial_weight, "spatial_classification_weight": spatial_weight,
             "macro_dim": macro.shape[1], "precision": "FP32", "raw_coordinates_used_by_model": False}
    save_json(audit_path, audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--penalty", type=float, choices=PENALTIES, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    options = parser.parse_args()
    if options.epochs < 1 or options.batch_size < 2:
        parser.error("Use at least one epoch and a batch size of at least two")
    train(options)
