"""Inspect metadata only from the authors' Seurat example, without requiring R."""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"

import numpy as np
import rdata

np.random.seed(42)


def main():
    path = Path("external/spatialperturbseq/inst/extdata/object.RDS")
    parsed = rdata.parser.parse_file(path)
    attribute = parsed.object.attributes
    metadata = None
    while attribute is not None and attribute.info.type == rdata.parser.RObjectType.LIST:
        tag = attribute.tag
        if tag is not None and tag.value is not None and getattr(tag.value, "value", None) == b"meta.data":
            metadata = rdata.conversion.convert(attribute.value[0])
            break
        attribute = attribute.value[1]
    assert metadata is not None, "No Seurat meta.data slot found"
    report = {
        "path": str(path), "n_cells": len(metadata), "columns": list(metadata.columns),
        "categorical_values": {c: list(map(str, metadata[c].unique())) for c in metadata if metadata[c].nunique() < 60},
        "first_cell_ids": list(map(str, metadata.index[:5])),
    }
    Path("logs").mkdir(exist_ok=True)
    Path("logs/author_example_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    metadata.to_parquet("data/processed/author_example_metadata.parquet")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
