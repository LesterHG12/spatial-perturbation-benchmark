import unittest
import json
import numpy as np
from scipy import stats
from src.reliability import weighted_correlation, spearman, feasible_partitions, ash_normal_mixture, spearman_brown, unequal_full_reliability, calibrated_high


class Reliability(unittest.TestCase):
    def test_unequal_adjustment_is_reliability_not_square_root_ceiling(self):
        r = np.array([0.1,0.25,1.0])
        np.testing.assert_allclose(unequal_full_reliability(r,10,10),2*r/(1+r))
        expected = 0.15/(0.3+0.7*0.15)
        self.assertAlmostEqual(float(unequal_full_reliability(0.15,9,1)),expected)
        self.assertAlmostEqual(float(unequal_full_reliability(0.15,1,9)),expected)
        self.assertEqual(float(unequal_full_reliability(-0.1,1,9)),0)
        self.assertTrue(np.isnan(unequal_full_reliability(0.1,0,10)))

    def test_gate_uses_both_thresholds_in_same_pool_and_strict_split_floor(self):
        np.testing.assert_array_equal(calibrated_high([0.08,0.081,0.2],[0.5,0.25,0.249]),[False,True,False])
        self.assertFalse(calibrated_high([0.07,0.2],[0.4,0.1]).any())

    def test_partition_specific_count_adjustment_precedes_averaging(self):
        r, a, b = np.array([0.1,0.2]),np.array([1,5]),np.array([9,5])
        expected = np.mean([0.1/(0.3+0.7*0.1),0.2/(0.5+0.5*0.2)])
        self.assertAlmostEqual(float(unequal_full_reliability(r,a,b).mean()),expected)
        self.assertNotAlmostEqual(expected,float(unequal_full_reliability(r.mean(),a.mean(),b.mean())),places=5)

    def test_equal_weight_spearman_matches_scipy_with_ties(self):
        x, y = np.array([0,0,2,3,4]), np.array([3,0,2,2,5])
        self.assertAlmostEqual(spearman(x,y,np.ones(5)), stats.spearmanr(x,y).statistic)

    def test_correlation_invariance_and_undefined_constant(self):
        x, y, w = np.array([1,2,5,6]), np.array([2,8,3,6]), np.array([2,4,1,3])
        self.assertAlmostEqual(weighted_correlation(x,y,w),weighted_correlation(x*4+100,y*2-5,w))
        self.assertTrue(np.isnan(weighted_correlation(np.ones(4),y)))

    def test_spearman_brown_attenuation(self):
        half, full = spearman_brown(np.array([0,0.25,1,-0.5]))
        np.testing.assert_allclose(half,[0,0.5,1,0])
        np.testing.assert_allclose(full,[0,np.sqrt(0.4),1,0])

    def test_partition_keeps_animals_whole_and_rejects_missing_locus(self):
        mouse = np.array(["m1","m1","m2","m2","m2","m3","m3","m3"])
        locus = np.array([0,1,0,1,2,0,1,2])
        partitions = feasible_partitions(mouse,locus,3)
        self.assertEqual(len(partitions),2)
        self.assertTrue(all(a != ["m1"] for a,b in partitions))
        self.assertTrue(all(set(a).isdisjoint(b) for a,b in partitions))

    def test_ash_zero_observations_and_monotone_likelihood(self):
        posterior,audit = ash_normal_mixture(np.zeros(17),np.linspace(0.1,0.5,17))
        np.testing.assert_allclose(posterior,0)
        self.assertGreaterEqual(audit["minimum_loglik_increment"],-1e-8)
        json.dumps(audit)  # Both EM-converged and simplex-polished fits must save.

    def test_ash_shrinks_toward_zero_and_preserves_precise_effects(self):
        x = np.array([-1,-0.2,0,0.1,0.8])
        post,_ = ash_normal_mixture(x,np.array([0.1,0.4,0.2,0.5,0.1]))
        self.assertTrue((np.abs(post) <= np.abs(x)+1e-10).all())
        self.assertTrue((post*x >= 0).all())
        precise,_ = ash_normal_mixture(x,np.full(5,1e-4))
        np.testing.assert_allclose(precise,x,atol=0.001)


if __name__ == "__main__":
    unittest.main()
