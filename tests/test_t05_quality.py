import unittest
from src.t05_quality import quality_gates,assert_training_sanity,zone_diagnostic_flag

class TrainingGate(unittest.TestCase):
    def test_inclusive_reconstruction_boundary_and_nonfinite_rejection(self):
        self.assertTrue(quality_gates({"val_recon_pearson":0.85})["val_reconstruction_passed"])
        for value in [0.8499,float("nan"),float("inf")]:
            self.assertFalse(quality_gates({"val_recon_pearson":value})["val_reconstruction_passed"])

    def test_imperfect_disentanglement_is_logged_without_blocking(self):
        audit={"model":"cellina_mlp","status":"passed","validation":{"val_recon_pearson":0.99},
               "quality_gates":{"val_reconstruction_passed":True},"zone_probe_is_gating":False,
               "probe":{"z_balanced_accuracy":0.435,"zs_balanced_accuracy":0.570,"relative_zone_accuracy_drop":0.237}}
        assert_training_sanity(audit)
        audit["zone_probe_is_gating"]=True
        with self.assertRaises(AssertionError):assert_training_sanity(audit)

    def test_non_estimable_probe_does_not_add_a_training_gate(self):
        probe={"status":"not_estimable","relative_zone_accuracy_drop":None}
        audit={"model":"cellina_gat","status":"passed","validation":{"val_recon_pearson":0.9},
               "quality_gates":{"val_reconstruction_passed":True},"zone_probe_is_gating":False,"probe":probe}
        assert_training_sanity(audit);self.assertIsNone(zone_diagnostic_flag(probe))
