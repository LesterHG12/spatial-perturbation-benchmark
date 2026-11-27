"""User-calibrated observational training sanity check; probes are diagnostics."""
import math
RECONSTRUCTION_MIN=0.85
RULE="aggregate full-gene validation reconstruction Pearson >= 0.85; zone probe is non-gating"


def quality_gates(validation):
    value=float(validation["val_recon_pearson"])
    return {"val_reconstruction_passed":math.isfinite(value) and value>=RECONSTRUCTION_MIN}


def zone_diagnostic_flag(probe):
    value=probe.get("relative_zone_accuracy_drop") if probe else None
    return bool(value>=0.4) if value is not None and math.isfinite(float(value)) else None


def assert_training_sanity(audit):
    assert audit["status"]=="passed" and all(quality_gates(audit["validation"]).values()),"T05 reconstruction sanity gate failed"
    assert set(audit["quality_gates"])=={"val_reconstruction_passed"} and all(audit["quality_gates"].values())
    assert audit["zone_probe_is_gating"] is False,"Zone probe must remain a logged diagnostic"
    if audit["model"]!="spatialprop":
        assert "probe" in audit,"Missing logged zone-probe diagnostic"
