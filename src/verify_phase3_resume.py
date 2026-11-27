"""Verify the already-passed local Phase 2 gate and every reused Phase 3 input."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def verify(root=ROOT,check_checkpoints=True):
    seal=json.loads((root/"outputs/phase3_resume_seal.json").read_text())
    assert seal["phase2_contract_exit_code"]==0
    for name,expected in seal["files"].items():
        path=root/name
        assert path.resolve().is_relative_to(root.resolve())
        with path.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
        assert actual==expected,f"Changed sealed input: {name}"
    assert json.loads((root/"outputs/phase2_contract_result.json").read_text())["exit_code"]==0
    if check_checkpoints:
        from src.phase2_resume import verify_all
        verify_all(root,"phase3_primary_checkpoints.json")
    print("Verified passed Phase 2 contract, original control splits, three primary checkpoints and cached naive/spectral predictions.",flush=True)


if __name__=="__main__":verify()
