"""Check the exact Phase 3-only archive under both supported Python versions."""
import argparse,hashlib,json,platform,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.phase2_resume import method_hash,MODEL_HASH_SCHEME


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True);args=parser.parse_args()
    text={};digests={};names=set()
    with tarfile.open(ROOT/"outputs/phase3_payload.tar.gz","r|gz") as archive:
        for member in archive:
            names.add(member.name)
            stream=archive.extractfile(member)
            if member.name.endswith((".py",".sh",".json")):
                data=stream.read();text[member.name]=data
                if member.name.endswith(".py"):compile(data,member.name,"exec")
                if member.name.startswith(("src/","scripts/")) or member.name=="verify_pipeline_contracts.py":
                    assert data==(ROOT/member.name).read_bytes().replace(b"\r\n",b"\n"),f"Stale packaged source: {member.name}"
                digests[member.name]=hashlib.sha256(data).hexdigest()
            else:digests[member.name]=hashlib.file_digest(stream,"sha256").hexdigest()
    seal=json.loads(text["outputs/phase3_resume_seal.json"])
    assert seal["phase2_contract_exit_code"]==0
    for name,expected in seal["files"].items():assert digests[name]==expected,f"Changed sealed input: {name}"
    manifest=json.loads(text["outputs/phase3_primary_checkpoints.json"])
    assert len(manifest["jobs"])==3
    for job in manifest["jobs"]:
        assert job["heldout"]=="GSM9659883" and job["model_hash_scheme"]==MODEL_HASH_SCHEME
        assert method_hash(text["src/phase2_models.py"].decode(),job["model"])==job["model_methods_sha256"]
    required={"scripts/run_phase3_gpu.sh","src/phase3_oracle_input_probe.py","src/verify_phase3_resume.py",
        "src/t07_diag_oracle_cis.py","src/t08_diag_spectral_collapse.py","src/t09_diag_jacobian.py"}
    assert required<=names and "scripts/run_phase2_gpu.sh" not in names
    assert not any(name.endswith(".env") or ".ssh/" in name or name.startswith("outputs/phase2_receiver_deltas/") for name in names)
    result={"status":"passed","python":platform.python_version(),"jobs":len(manifest["jobs"]),
        "sealed_files_verified":len(seal["files"]),"packaged_source_matches_local":True,
        "payload_sha256":json.loads((ROOT/"outputs/phase3_payload_manifest.json").read_text())["sha256"]}
    (ROOT/args.output).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)


if __name__=="__main__":main()
