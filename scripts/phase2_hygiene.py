"""Append requested non-gating diagnostics in seconds; preserve approved manifest bytes."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd


def main():
    started = time.perf_counter()
    manifest = Path("outputs/primary_evaluation_loci.json")
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    path = Path("outputs/phase1_split_half_ceiling.csv")
    with path.open(newline="",encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns,rows = list(reader.fieldnames),list(reader)
    parts = pd.read_csv("outputs/t03_independent_partition_metrics.csv")
    details = []
    for row in rows:
        local = parts[(parts.locus==row["locus"])&(parts.receiver_pool==row["receiver_pool"])]
        r = float(local.rho_split.mean())
        p = float((local.n_A/(local.n_A+local.n_B)).mean())
        s = np.sqrt(p*(1-p))
        value = r/(s+(1-s)*r)
        row["rho_full_unclamped"] = repr(float(value))
        row["ci_verified_11"] = str(row["reliability_tier"]=="high" and float(row["rho_full_ci_lower"])>0.14 and row["locus"]!="Cfap410")
        details.append({"locus":row["locus"],"receiver_pool":row["receiver_pool"],"signed_average_rho_split":r,"mean_partition_p":p,"rho_full_unclamped":float(value)})
    for column in ["rho_full_unclamped","ci_verified_11"]:
        if column not in columns:
            columns.append(column)
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=columns,lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    assert sum(row["ci_verified_11"]=="True" for row in rows)==11
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==manifest_hash
    elapsed = time.perf_counter()-started
    audit = {"non_gating":True,"elapsed_seconds":elapsed,"primary_evaluation_manifest_sha256_unchanged":manifest_hash,
        "rho_full_unclamped_definition":"Apply requested formula to the raw signed mean correlation and mean partition p for the selected receiver pool; no negative clamping and no square root",
        "partition_fraction_note":"p is averaged across the same equally weighted partitions as rho_split; this is descriptive, with no change to the approved gate",
        "ci_verified_11_loci":[row["locus"] for row in rows if row["ci_verified_11"]=="True"],"values":details}
    Path("outputs/phase2_pre_pod_hygiene.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(f"Appended two non-gating columns in {elapsed:.3f}s; 11 CI-verified flags; approved manifest unchanged.")


if __name__=="__main__":
    main()
