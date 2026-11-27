"""Apply the explicit user gate revision while preserving all fitted weights."""
from datetime import datetime,timezone
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.t05_quality import quality_gates,RULE
out=ROOT/"outputs";archive=out/"history/t05_zone_gate_v1";archive.mkdir(parents=True,exist_ok=True)
rows=[]
for path in sorted((out/"phase2_training").glob("*_audit.json")):
    if path.name.endswith("_prediction_audit.json"):continue
    audit=json.loads(path.read_text());checkpoint=ROOT/audit["checkpoint"]
    before=hashlib.file_digest(checkpoint.open("rb"),"sha256").hexdigest()
    shutil.copy2(path,archive/path.name)
    audit["legacy_status"]=audit["status"];audit["legacy_quality_gates"]=audit["quality_gates"]
    audit["quality_gates"]=quality_gates(audit["validation"])
    audit["status"]="passed" if all(audit["quality_gates"].values()) else "failed_quality_gate"
    audit["zone_probe_is_gating"]=False;audit["training_sanity_rule"]=RULE
    probe=audit.get("probe")
    audit["diagnostic_flags"]={"zone_probe_drop_ge_40pct":probe["relative_zone_accuracy_drop"]>=0.4 if probe else None}
    audit["calibration_source"]="Explicit user instruction: reconstruction >=0.85 is the sole T05 sanity gate; retain fitted checkpoints"
    path.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    assert hashlib.file_digest(checkpoint.open("rb"),"sha256").hexdigest()==before
    rows.append({"model":audit["model"],"heldout":audit["heldout_mouse"],"checkpoint_sha256_unchanged":before,"status":audit["status"]})
assert len(rows)==4 and all(row["status"]=="passed" for row in rows)
(out/"phase2_t05_gate_calibration.json").write_text(json.dumps({"at_utc":datetime.now(timezone.utc).isoformat(),"rule":RULE,"retained_checkpoints":rows},indent=2)+"\n")
print("Calibrated four existing audits; all checkpoint bytes unchanged.")
