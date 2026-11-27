"""Independent closed-form checks of the new pooled-expression estimator."""
from pathlib import Path
import tempfile
import unittest
import anndata as ad
import h5py
import numpy as np
from scipy import sparse
from src.ceiling_data import PoolData


class PooledSufficientStatistics(unittest.TestCase):
    def test_block_resampling_and_delta_variance_agree_with_closed_form(self):
        Path(".cache/tests").mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=".cache/tests") as directory:
            path = Path(directory)/"profiles.h5"
            with h5py.File(path,"w") as output:
                group = output.create_group("All")
                for name,values in {"centers":np.arange(4),"controls":np.zeros((4,10),int),"precision":np.ones(4)}.items():
                    group.create_dataset(name,data=values)
                for name,values in {"center_mouse":["m1","m2","m1","m2"],"center_section":["s1","s2","s1","s2"],"center_locus":["A","A","safe_harbour_ntc","safe_harbour_ntc"]}.items():
                    ad.io.write_elem(group,name,np.array(values,str))
                case = np.array([[1,3],[9,1],[1,1],[1,3]],float)
                for name,values in {"case_linear":case,"control_linear":np.ones((4,2)),"delta_mean_lognorm":np.log1p(case)-np.log(2)}.items():
                    ad.io.write_elem(group,name,sparse.csr_matrix(values))
            with h5py.File(path,"r") as source:
                data = PoolData(source,"All",["A","safe_harbour_ntc"])
                effect,counts,_,variance,neff = data.aggregate([0,1],True)
                self.assertEqual(counts.tolist(),[2,2])
                np.testing.assert_allclose(neff,[2,2])
                self.assertAlmostEqual(effect[0,0],np.log2((5+1e-6)/(1+1e-6)))
                self.assertAlmostEqual(variance[0,0],16/(5+1e-6)**2/np.log(2)**2)
                repeated,n,_ = data.aggregate([0,0,1])
                self.assertEqual(n.tolist(),[3,3])
                self.assertAlmostEqual(repeated[0,0],np.log2((11/3+1e-6)/(1+1e-6)))
                self.assertAlmostEqual(repeated[0,1],np.log2((7/3+1e-6)/(1+1e-6)))


if __name__=="__main__":
    unittest.main()
