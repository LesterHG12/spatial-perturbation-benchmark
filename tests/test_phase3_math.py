import unittest
import numpy as np
import torch
from src.phase3_math import spectral_bases,fractions_from_coefficients,exact_column_mass
from src.phase3_native_probe import verify_factorization


class DiagnosticMath(unittest.TestCase):
    def test_exact_gram_contraction_equals_materialized_jacobian(self):
        torch.manual_seed(42);a=torch.randn(3,17,4,dtype=torch.float64);b=torch.randn(3,4,9,dtype=torch.float64)
        torch.testing.assert_close(exact_column_mass(a,b),torch.bmm(a,b).square().sum(1))

    def test_orthogonal_spectral_partition_and_translation_invariance(self):
        rng=np.random.default_rng(42);xy=rng.normal(size=(160,2))*1000;regions=np.where(xy[:,0]>0,"CA1","DG")
        q,region,ranges=spectral_bases(xy,regions)
        q2,_,_=spectral_bases(xy+[25000,-18000],regions)
        np.testing.assert_allclose(q@q.T,q2@q2.T,atol=1e-7)
        y=q[:,3:6]@rng.normal(size=(3,8));coef=q.T@y
        result=fractions_from_coefficients(np.square(y).sum(),coef,region.T@y,ranges)
        self.assertAlmostEqual(result["macro_energy_fraction"],1.,places=7)
        self.assertAlmostEqual(sum(result[k+"_energy_fraction"] for k in ["macro","meso","micro","residual"]),1.,places=7)

    def test_zero_shift_is_explicit_not_nan(self):
        result=fractions_from_coefficients(0,np.zeros((4,2)),np.zeros((2,2)),{"macro":(0,2),"meso":(2,3),"micro":(3,4)})
        self.assertTrue(result["zero_shift"]);self.assertEqual(result["macro_energy_fraction"],0)

    def test_native_cellina_mlp_exact_jacobian(self):
        torch.set_num_threads(2);verify_factorization("cellina_mlp","cpu")

    def test_native_spatialprop_exact_jacobian(self):
        torch.set_num_threads(2);verify_factorization("spatialprop","cpu")
