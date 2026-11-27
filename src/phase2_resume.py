"""Verify completed control-only checkpoints before retaining them across pods."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t05_quality import assert_training_sanity
MODEL_HASH_SCHEME="selected_method_source_lf_v1"


def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def method_hash(source,kind):
    source=source.replace("\r\n","\n")
    tree=ast.parse(source)
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="NativeSpatialModel")
    names={"__init__","spatialprop_forward"} if kind=="spatialprop" else {"__init__","encode","decode","predict_counterfactual"}
    # ast.dump changed its empty-field representation in Python 3.13. Hash
    # selected source spans instead: identical on local 3.13 and pod 3.12,
    # preserving indentation and every executable token. Only CRLF is normalized.
    selected=[ast.get_source_segment(source,node) for node in cls.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(selected)==len(names)
    assert all(isinstance(segment,str) and segment for segment in selected)
    return hashlib.sha256("\n".join(selected).encode()).hexdigest()


def verify_job(entry,root):
    import h5py
    import numpy as np
    import torch
    assert entry["model_hash_scheme"]==MODEL_HASH_SCHEME,"Rebuild a legacy version-dependent resume manifest before upload"
    checkpoint=root/entry["checkpoint"];audit_path=root/entry["audit"]
    assert checkpoint.resolve().is_relative_to((root/"outputs").resolve())
    assert audit_path.resolve().is_relative_to((root/"outputs").resolve())
    assert sha(checkpoint)==entry["checkpoint_sha256"] and sha(audit_path)==entry["audit_sha256"]
    audit=json.loads(audit_path.read_text())
    assert_training_sanity(audit)
    assert audit["train_targeting_cells"]==0 and audit["train_graph_nodes_all_clean"] is True
    inputs=json.loads((root/"outputs/phase2_input_audit.json").read_text())
    fold=next(row for row in inputs["folds"] if row["heldout_mouse"]==entry["heldout"])
    assert audit["train_cells"]==fold["train_nodes"] and audit["validation_cells"]==fold["val_nodes"]
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
    assert saved["kind"]==entry["model"] and saved["heldout"]==entry["heldout"]
    assert saved["n_features"]==fold["n_features"] and saved["n_genes"]==inputs["n_all_genes"]
    with h5py.File(root/"data/processed/phase2_input.h5","r") as data:
        features=data["fold_features/"+entry["heldout"]][:]
        assert np.array_equal(saved["feature_indices"],features)
        assert np.array_equal(saved["full_gene_indices"],data["full_gene_indices"][:][features])
    assert method_hash((root/"src/phase2_models.py").read_text(),entry["model"])==entry["model_methods_sha256"],"Model computation changed; checkpoint cannot be silently reused"


def build(root):
    current=(root/"src/phase2_models.py").read_text()
    with tarfile.open(root/"outputs/phase2_payload.tar.gz","r:gz") as archive:
        previous=archive.extractfile("src/phase2_models.py").read().decode()
    entries=[]
    for model in ["cellina_mlp","cellina_gat","spatialprop"]:
        for heldout in ["GSM8449354","GSM9659883","GSM9659884"]:
            audit=root/f"outputs/phase2_training/{model}_{heldout}_audit.json"
            checkpoint=root/f"outputs/phase2_checkpoints/{model}_{heldout}.pt"
            if not audit.exists() or json.loads(audit.read_text())["status"]!="passed":continue
            assert method_hash(previous,model)==method_hash(current,model),"A retained model's computation changed"
            entry={"model":model,"heldout":heldout,"checkpoint":checkpoint.relative_to(root).as_posix(),
                   "audit":audit.relative_to(root).as_posix(),"checkpoint_sha256":sha(checkpoint),"audit_sha256":sha(audit),
                   "model_methods_sha256":method_hash(current,model),"model_hash_scheme":MODEL_HASH_SCHEME}
            verify_job(entry,root);entries.append(entry)
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"jobs":entries,
              "input_sha256":sha(root/"data/processed/phase2_input.h5"),
              "primary_manifest_sha256":sha(root/"outputs/primary_evaluation_loci.json"),
              "split_audit_sha256":sha(root/"outputs/phase2_split_audit.json"),
              "policy":"Retain hash-verified checkpoints with identical data/feature order and unchanged model methods, passing reconstruction >=0.85. Zone probes are logged diagnostics under the explicit user calibration; fitted weights are unchanged."}
    (root/"outputs/phase2_resume_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Verified {len(entries)} completed model/fold checkpoints for resumption.",flush=True)


def verify_all(root,manifest_name="phase2_resume_manifest.json"):
    path=root/"outputs"/manifest_name
    if not path.exists():print("No completed checkpoints supplied.");return
    manifest=json.loads(path.read_text())
    assert sha(root/"data/processed/phase2_input.h5")==manifest["input_sha256"]
    assert sha(root/"outputs/primary_evaluation_loci.json")==manifest["primary_manifest_sha256"]
    assert sha(root/"outputs/phase2_split_audit.json")==manifest["split_audit_sha256"]
    for entry in manifest["jobs"]:verify_job(entry,root)
    print(f"Verified {len(manifest['jobs'])} retained checkpoints; original control splits and quality gates hold.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["build","verify","has"])
    parser.add_argument("--model");parser.add_argument("--heldout")
    parser.add_argument("--manifest",default="phase2_resume_manifest.json",choices=["phase2_resume_manifest.json","phase3_primary_checkpoints.json"])
    args=parser.parse_args()
    if args.action=="build":build(ROOT)
    elif args.action=="verify":verify_all(ROOT,args.manifest)
    else:
        path=ROOT/"outputs/phase2_resume_manifest.json"
        jobs=json.loads(path.read_text())["jobs"] if path.exists() else []
        raise SystemExit(0 if any(entry["model"]==args.model and entry["heldout"]==args.heldout for entry in jobs) else 2)
