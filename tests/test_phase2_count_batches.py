"""Host count storage must preserve the exact ordered full-gene batch targets."""
import unittest
import torch
from src.phase2_runtime import FrozenData


class CountBatches(unittest.TestCase):
    def test_host_counts_keep_gene_and_batch_order(self):
        data=FrozenData.__new__(FrozenData)
        data.device=torch.device("cpu")
        data.counts=torch.tensor([[1,0,3],[0,9,0],[5,4,1]],dtype=torch.int16)
        ids=torch.tensor([2,0,2])
        result=data.target_counts(ids)
        self.assertEqual(result.dtype,torch.float32)
        torch.testing.assert_close(result,torch.tensor([[5.,4.,1.],[1.,0.,3.],[5.,4.,1.]]))


if __name__=="__main__":unittest.main()
