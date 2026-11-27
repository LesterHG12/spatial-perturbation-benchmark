import tempfile,unittest
from pathlib import Path
import h5py,numpy as np
from src.phase3_naive_cache import pooled_log2fc


class NaivePredictionPooling(unittest.TestCase):
    def test_permuted_case_rows_preserve_weighted_linear_pooling(self):
        controls=np.array([[1,4],[3,1],[2,2]],np.float32)
        delta=np.array([[1,-8],[2,3],[-4,4]],np.float32)
        labels=np.array([0,1,0]);weights=np.array([1.,3.,2.]);order=np.array([2,0,1])
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory)/"pred.h5","w") as output:
                output["global_case_indices"]=np.array([11,7,20])[order]
                output["cellina_mlp/hard_zero"]=np.stack([delta[order]]*3)
                result=pooled_log2fc(output,"cellina_mlp","hard_zero",0,np.array([11,7,20]),controls,weights,labels,2)
        cases=np.maximum(controls+delta,0)
        expected=np.vstack([np.log2((np.average(cases[labels==g],weights=weights[labels==g],axis=0)+1e-6)/
                                   (np.average(controls[labels==g],weights=weights[labels==g],axis=0)+1e-6)) for g in range(2)])
        np.testing.assert_array_equal(result,expected)


if __name__=="__main__":unittest.main()
