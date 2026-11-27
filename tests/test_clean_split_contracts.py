"""Regression checks for the user-amended contamination and animal-holdout gates."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from verify_pipeline_contracts import assert_clean_niche_audit,assert_primary_evaluation_scope


class CleanSplitContracts(unittest.TestCase):
    def setUp(self):
        Path(".cache/tests").mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=".cache/tests")
        self.root = Path(self.directory.name)
        self.audit = {
            "train_mice": ["GSM8449354", "GSM9659884"], "test_pert_mice": ["GSM9659883"],
            "train_targeting_guide_cells": 0, "train_min_dist_to_targeting_um": [80.001, 123.0],
            "train_edge_min_dist_to_targeting_um": [80.001, 90.0],
            "train_edges_touching_targeting_or_exposed_cells": 0, "n_train_nodes": 2, "n_train_edges": 2,
        }
        all_loci = [f"g{i}" for i in range(17)]
        self.evaluation = {"high_loci":all_loci[:3],"all_loci":all_loci,
                           "primary_evaluation":[{"locus":g,"receiver_pool":"All"} for g in all_loci[:3]]}
        (self.root/"primary_evaluation_loci.json").write_text(json.dumps(self.evaluation))
        rows = []
        for model in ["global_mean", "receiver_type_mean", "systema_pan_centroid", "linear_ncem", "vanilla_cellina"]:
            rows += [{"model":model,"locus":g,"receiver_pool":"All","evaluation_scope":"primary_high"} for g in all_loci[:3]]
            rows += [{"model":model,"locus":g,"receiver_pool":"All","evaluation_scope":"supplementary_all"} for g in all_loci]
        pd.DataFrame(rows).to_csv(self.root / "phase2_zero_shot_metrics.csv", index=False)

    def tearDown(self):
        self.directory.cleanup()

    def verify(self, audit):
        (self.root / "phase2_split_audit.json").write_text(json.dumps(audit))
        with contextlib.redirect_stdout(io.StringIO()):
            assert_clean_niche_audit(audit)
            assert_primary_evaluation_scope(str(self.root),pd.read_csv(self.root/"phase2_zero_shot_metrics.csv"))

    def test_valid_held_out_animal_with_clean_training_nodes(self):
        self.verify(self.audit)

    def test_low_tier_primary_evaluation_is_rejected(self):
        path = self.root/"phase2_zero_shot_metrics.csv"
        table = pd.read_csv(path)
        table.loc[0,"locus"] = "g16"
        table.to_csv(path,index=False)
        with self.assertRaisesRegex(AssertionError,"Low-tier"):
            self.verify(self.audit)

    def test_unverified_receiver_pool_is_rejected(self):
        path = self.root/"phase2_zero_shot_metrics.csv"
        table = pd.read_csv(path)
        table.loc[0,"receiver_pool"] = "Glial"
        table.to_csv(path,index=False)
        with self.assertRaisesRegex(AssertionError,"receiver pool"):
            self.verify(self.audit)

    def test_any_node_at_boundary_is_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["train_min_dist_to_targeting_um"] = [110.0, 80.0]
        with self.assertRaisesRegex(AssertionError, "TRAIN NODES"):
            self.verify(audit)

    def test_any_edge_endpoint_at_boundary_is_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["train_edge_min_dist_to_targeting_um"] = [79.9]
        with self.assertRaisesRegex(AssertionError, "TRAIN EDGES"):
            self.verify(audit)

    def test_targeting_cell_is_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["train_targeting_guide_cells"] = 1
        with self.assertRaisesRegex(AssertionError, "ZERO-SHOT"):
            self.verify(audit)

    def test_animal_overlap_is_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["train_mice"].append("GSM9659883")
        with self.assertRaisesRegex(AssertionError, "ANIMAL LEAKAGE"):
            self.verify(audit)

    def test_contaminated_rotation_is_rejected(self):
        audit = copy.deepcopy(self.audit)
        audit["leave_one_mouse_out_audits"] = [{
            "train_mice": ["a"], "test_pert_mice": ["b"], "train_targeting_guide_cells": 0,
            "train_min_dist_to_targeting_um": 100.0, "train_edge_min_dist_to_targeting_um": 50.0}]
        with self.assertRaisesRegex(AssertionError, "rotation"):
            self.verify(audit)


if __name__ == "__main__":
    unittest.main()
