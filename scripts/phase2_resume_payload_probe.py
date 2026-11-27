"""Check the exact packaged resume fingerprints without allocating compute."""
import argparse
import json
from pathlib import Path
import platform
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phase2_resume import method_hash,MODEL_HASH_SCHEME


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True);args=parser.parse_args()
    with tarfile.open(ROOT/"outputs/phase2_payload.tar.gz","r:gz") as archive:
        required={"src/t05_quality.py","src/t07_diag_oracle_cis.py","src/t08_diag_spectral_collapse.py",
            "src/t09_diag_jacobian.py","src/phase3_native_probe.py","src/summarize_phase3.py","src/phase3_contracts.py",
            "src/complete_phase2_stage.py","data/processed/phase3_input.h5","verify_pipeline_contracts.py",
            "outputs/phase1_center_trans_profiles.h5","outputs/phase2_pre_pod_hygiene.json"}
        assert required<=set(archive.getnames()),"Combined-session payload is missing a required diagnostic or phase-gate input"
        validator=archive.extractfile("src/phase2_resume.py").read()
        assert validator==(ROOT/"src/phase2_resume.py").read_bytes().replace(b"\r\n",b"\n")
        for name in ["src/t05_quality.py","verify_pipeline_contracts.py","scripts/run_phase2_gpu.sh"]:
            assert archive.extractfile(name).read()==(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        source=archive.extractfile("src/phase2_models.py").read().decode("utf-8")
        manifest=json.loads(archive.extractfile("outputs/phase2_resume_manifest.json").read())
        results=[]
        for entry in manifest["jobs"]:
            actual=method_hash(source,entry["model"])
            assert entry["model_hash_scheme"]==MODEL_HASH_SCHEME
            assert actual==entry["model_methods_sha256"],"Packaged source and checkpoint provenance disagree"
            results.append({"model":entry["model"],"heldout":entry["heldout"],"model_methods_sha256":actual})
    report={"python":platform.python_version(),"status":"passed","hash_scheme":MODEL_HASH_SCHEME,"jobs":results,"required_combined_files_present":True}
    (ROOT/args.output).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
