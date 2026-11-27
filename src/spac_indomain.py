"""Train and evaluate the native observational backbones on the sealed lung cohort."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse

from src.phase2_graphs import make_graph_pack
from src.phase2_models import NativeSpatialModel, vae_loss
from src.phase2_runtime import FrozenData, save_json, seed_all
from src.ref_spatial_vae import RefSpatialVAE, ref_vae_loss
from src.t05_quality import quality_gates
from src.t05_train_observational_models import validate

MODELS = ("cellina_mlp", "cellina_gat", "refspatialvae")
MICE = ("M001", "M002", "M003")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class SpacPanel:
    graph_batch = FrozenData.graph_batch

    def __init__(self, directory, heldout, device, training=True):
        self.device = torch.device(device)
        self.heldout = heldout
        with h5py.File(directory / "panel_input.h5ad", "r") as handle:
            obs = ad.io.read_elem(handle["obs"])
            self.genes = ad.io.read_elem(handle["var"]).index.to_numpy(dtype=str)
            self.counts = ad.io.sparse_dataset(handle["X"])[:].tocsr()
        self.mice = obs.mouse_id.to_numpy(dtype=str)
        self.guides = obs.guide_target.to_numpy(dtype=str)
        self.types = obs.cell_type.to_numpy(dtype=str)
        self.clean = obs.clean_ctrl_candidate.to_numpy(dtype=bool)
        self.negative = obs.guide_negative.to_numpy(dtype=bool)
        self.full_library = obs.full_library.to_numpy(dtype=np.float32)
        self.train = np.flatnonzero(self.clean & (self.mice != heldout))
        self.val = np.flatnonzero(self.clean & (self.mice == heldout))
        if (self.counts.shape != (len(obs), 2787) or set(self.mice) != set(MICE)
                or obs.is_targeting_guide.to_numpy(dtype=bool)[self.clean].any()
                or (self.full_library <= 0).any()):
            raise ValueError("Invalid SPAC-seq count axis, mouse labels, or clean controls")
        with np.load(directory / "panel_geometry.npz", allow_pickle=False) as geometry:
            self.neighbors = geometry["graph"]
            self.centers = geometry["centers"]
            self.controls = geometry["controls"]
            self.source_rows = geometry["source_rows"]
            np.testing.assert_array_equal(self.negative, geometry["guide_negative"])
            np.testing.assert_array_equal(self.source_rows, obs.source_row.to_numpy())
        np.testing.assert_array_equal(self.mice[self.controls], np.broadcast_to(
            self.mice[self.centers, None], self.controls.shape))
        with np.load(directory / "cohort_manifest.npz", allow_pickle=False) as manifest:
            np.testing.assert_array_equal(self.genes, manifest["genes"])
            np.testing.assert_array_equal(self.source_rows[self.centers], manifest["centers"])
            np.testing.assert_array_equal(self.source_rows[self.controls], manifest["controls"])
            np.testing.assert_array_equal(self.mice[self.centers], manifest["mouse"])
            for mouse in MICE:
                np.testing.assert_array_equal(self.source_rows[self.clean & (self.mice == mouse)],
                                              manifest[f"clean_candidates_{mouse}"])
        if len(self.centers) != 602 or self.neighbors.shape != (len(obs), 15):
            raise ValueError("Invalid sealed SPAC-seq center and 15-NN geometry")
        sources, columns = np.where(self.neighbors >= 0)
        destinations = self.neighbors[sources, columns]
        if (self.mice[sources] != self.mice[destinations]).any():
            raise ValueError("A SPAC-seq graph edge crosses mice")
        self.graph = sparse.csr_matrix((np.ones(len(sources), dtype=np.float32),
                                        (sources, destinations)), shape=(len(obs), len(obs)))
        self.domain_names = np.unique(self.types[self.train])
        self.domains = pd.Index(self.domain_names).get_indexer(self.types)
        panel_totals = np.asarray(self.counts.sum(axis=1)).ravel()
        self.zero_panel_rows = int(np.count_nonzero((panel_totals == 0) & self.clean))
        self.library = torch.as_tensor(np.maximum(panel_totals, 1),
                                       dtype=torch.float32, device=device)
        self.lognorm = self.counts.astype(np.float32)
        self.lognorm.data *= np.repeat(10000 / self.full_library, np.diff(self.lognorm.indptr))
        np.log1p(self.lognorm.data, out=self.lognorm.data)
        if training:
            self.prepare_training(sources, destinations)

    def prepare_training(self, sources, destinations):
        keep = self.clean[sources] & self.clean[destinations]
        self.train_edges = int(np.count_nonzero(keep & (self.mice[sources] != self.heldout)))
        controls = np.flatnonzero(self.clean)
        self.control_index = np.full(len(self.mice), -1, dtype=np.int32)
        self.control_index[controls] = np.arange(len(controls))
        source, destination = self.control_index[sources[keep]], self.control_index[destinations[keep]]
        self.clean_graph = sparse.csr_matrix((np.ones(len(source), np.float32), (source, destination)),
                                             shape=(len(controls), len(controls)))
        self.clean_log = torch.from_numpy(self.lognorm[controls].toarray()).to(self.device)
        self.clean_counts = torch.from_numpy(self.counts[controls].toarray()).to(
            self.device, dtype=torch.float32)
        degrees = np.diff(self.clean_graph.indptr)
        self.clean_graph.data /= np.repeat(np.maximum(degrees, 1), degrees)
        adjacency = torch.sparse_csr_tensor(
            torch.as_tensor(self.clean_graph.indptr, device=self.device),
            torch.as_tensor(self.clean_graph.indices, device=self.device),
            torch.as_tensor(self.clean_graph.data, device=self.device),
            size=self.clean_graph.shape, device=self.device)
        self.clean_mean = torch.sparse.mm(adjacency, self.clean_log)

    def pack(self, kind, roots):
        if kind != "cellina_gat":
            return {"roots": roots}
        allowed = np.zeros(len(self.mice), dtype=bool)
        allowed[roots] = True
        return make_graph_pack(self.graph, roots, allowed)

    def target_counts(self, ids):
        return self.clean_counts[self.control_index[ids.cpu().numpy()]]

    def forward(self, model, pack, rows, deterministic=False):
        roots = pack["roots"][rows]
        ids = torch.as_tensor(roots, device=self.device)
        local = self.control_index[roots]
        if model.kind == "cellina_gat":
            nodes, edges, _, _ = self.graph_batch(pack, rows, seed_first=True)
            local = self.control_index[nodes.cpu().numpy()]
            inputs = model.encode(self.clean_counts[local], torch.expm1(self.clean_log[local]),
                                  edges, len(roots))
        else:
            inputs = model.encode(self.clean_counts[local], self.clean_mean[local])
        return ids, inputs, model.decode(inputs, self.library[ids], deterministic)

    def tensor(self, matrix, rows):
        return torch.as_tensor(matrix[rows].toarray(), dtype=torch.float32, device=self.device)


def make_model(model, panel):
    dims = (len(panel.genes), len(panel.genes), len(panel.domain_names))
    if model == "refspatialvae":
        return RefSpatialVAE(*dims).to(panel.device), ref_vae_loss
    return NativeSpatialModel(model, *dims).to(panel.device), vae_loss


def atomic_checkpoint(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def train(args, panel, model, objective, destination):
    train_pack = panel.pack(args.model, panel.train)
    val_pack = panel.pack(args.model, panel.val)
    discriminator = list(model.discriminator.parameters())
    disc_ids = {id(parameter) for parameter in discriminator}
    parameters = [parameter for parameter in model.parameters() if id(parameter) not in disc_ids]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    disc_optimizer = torch.optim.Adam(discriminator, lr=1e-3)
    frequency = np.bincount(panel.domains[panel.train], minlength=len(panel.domain_names))
    weights = torch.as_tensor(1 / np.sqrt(frequency), device=panel.device, dtype=torch.float32)
    weights /= weights.mean()
    labels = torch.as_tensor(panel.domains, device=panel.device)
    identity = {
        "inputs": {name: file_sha(args.input_dir / name) for name in
                   ("panel_input.h5ad", "panel_geometry.npz", "cohort_manifest.npz")},
        "code": {str(path): file_sha(path) for path in
                 map(Path, ("src/spac_indomain.py", "src/phase2_models.py", "src/ref_spatial_vae.py"))},
        "model": args.model, "heldout": args.heldout, "batch_size": args.batch_size,
    }
    checkpoint = destination / "best.pt"
    resume_path = destination / "resume.pt"
    random = np.random.default_rng(42)
    history, best, stale, scales = [], float("inf"), 0, None
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["identity"] != identity or not checkpoint.is_file():
            raise ValueError("Checkpoint identity or best checkpoint failed validation")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        disc_optimizer.load_state_dict(state["disc_optimizer"])
        history, best, stale, scales = (state[k] for k in ("history", "best", "stale", "scales"))
        random.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    for epoch in range(len(history), args.epochs):
        if epoch >= 20 and stale >= 12:
            break
        start = monotonic()
        model.train()
        order = random.permutation(len(panel.train))
        loss_total, steps = torch.zeros((), device=panel.device), 0
        reference = args.model == "refspatialvae"
        calibration = torch.zeros(3, device=panel.device)
        for offset in range(0, len(order), args.batch_size):
            rows = order[offset:offset + args.batch_size]
            if len(rows) < 2:
                continue
            ids, latent, decoded = panel.forward(model, train_pack, rows)
            target = panel.target_counts(ids)
            for parameter in discriminator:
                parameter.requires_grad_(True)
            disc_optimizer.zero_grad(set_to_none=True)
            if epoch > 0 or reference:
                F.cross_entropy(model.discriminator(latent["z"].detach()), labels[ids],
                                weight=weights).backward()
                torch.nn.utils.clip_grad_norm_(discriminator, 10)
                disc_optimizer.step()
            for parameter in discriminator:
                parameter.requires_grad_(False)
            reconstruction, nb, _ = objective(model, latent, decoded, target,
                                              min(1., (epoch + int(reference)) / 20))
            intrinsic = F.cross_entropy(model.discriminator(latent["z"]), labels[ids], weight=weights)
            spatial = F.cross_entropy(model.s_classifier(latent["s"]), labels[ids], weight=weights)
            if reference:
                loss = reconstruction + spatial - intrinsic
            elif epoch == 0:
                calibration += torch.stack((nb.detach(), intrinsic.detach(), spatial.detach()))
                loss = reconstruction
            else:
                loss = reconstruction + scales[1] * spatial - scales[0] * intrinsic
            if epoch > 0 or reference:
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite observational training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 10)
                optimizer.step()
            loss_total += loss.detach() * len(rows)
            steps += len(rows)
        if epoch == 0 and not reference:
            scales = (calibration[0] / calibration[1:].clamp_min(1e-6)).tolist()
        metrics = validate(model, panel, val_pack, args.batch_size, vae_objective=objective)
        if not np.isfinite(metrics["val_loss"]):
            raise FloatingPointError("Nonfinite observational validation loss")
        record = {"epoch": epoch + 1, "train_loss": float(loss_total / steps),
                  "epoch_seconds": monotonic() - start, **metrics}
        history.append(record)
        model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if metrics["val_loss"] < best - 1e-4 or best == float("inf"):
            best, stale = metrics["val_loss"], 0
            atomic_checkpoint(checkpoint, {"identity": identity, "model": model_state, "record": record})
        else:
            stale += 1
        atomic_checkpoint(resume_path, {"identity": identity, "model": model_state,
                                        "optimizer": optimizer.state_dict(),
                                        "disc_optimizer": disc_optimizer.state_dict(),
                                        "history": history, "best": best, "stale": stale,
                                        "scales": scales, "numpy_rng": random.bit_generator.state,
                                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
        save_json(destination / "history.json", history)
        print(json.dumps(record), flush=True)
    return torch.load(checkpoint, map_location="cpu", weights_only=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--heldout", required=True, choices=MICE)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 128 if args.model == "cellina_gat" else 512
    if args.batch_size < 2 or args.epochs < 3:
        parser.error("batch size must be at least 2 and at least 3 epochs are required")
    return args


def main():
    args = parse_args()
    seed_all()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU in the Slurm allocation")
    destination = args.out_dir / ("pilot" if args.pilot else "training") / args.heldout / args.model
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "run.lock").open("a") as lock:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panel = SpacPanel(args.input_dir, args.heldout, "cuda")
        model, objective = make_model(args.model, panel)
        print(json.dumps({"model": args.model, "train_nodes": len(panel.train),
                          "val_nodes": len(panel.val), "train_edges": panel.train_edges,
                          "heldout_mouse": args.heldout, "gpu": torch.cuda.get_device_name(0),
                          "n_genes": len(panel.genes)}), flush=True)
        state = train(args, panel, model, objective, destination)
        checks = quality_gates(state["record"])
        save_json(destination / "audit.json", {
            "model": args.model, "heldout": args.heldout, "train_nodes": len(panel.train),
            "train_mice": sorted(set(panel.mice[panel.train])), "val_nodes": len(panel.val),
            "train_edges": panel.train_edges, "domain_labels": "published SPAC-seq cell types",
            "decoder_library": "2,787-gene panel counts, minimum 1 for empty count rows",
            "empty_panel_clean_rows": panel.zero_panel_rows, "validation": state["record"],
            "validation_gate": checks, "zone_probe": "unavailable, no independently annotated regions",
            "pilot": args.pilot,
        })
        if not args.pilot and not all(checks.values()):
            raise RuntimeError("Observational reconstruction Pearson failed the 0.85 gate")


if __name__ == "__main__":
    main()
