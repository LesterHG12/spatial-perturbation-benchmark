"""Verify native sparse GIN execution preserves outputs and gradients."""
import copy
import unittest
import torch
from src.phase2_models import NativeSpatialModel


class SparseNativeGIN(unittest.TestCase):
    def test_csr_matches_original_coo_outputs_input_and_parameter_gradients(self):
        torch.set_num_threads(2)
        original=NativeSpatialModel("spatialprop",10,20,4).eval()
        fused=copy.deepcopy(original)
        def reject_dense_edge_messages(module,inputs):
            self.fail("Sparse GIN must bypass E-by-F message materialization")
        for convolution in [fused.module.conv1,*fused.module.convs]:
            convolution.register_message_forward_pre_hook(reject_dense_edge_messages)
        x=torch.log1p(torch.arange(60,dtype=torch.float32).reshape(6,10)%5)
        x[[0,3]]=0
        a=x.clone().requires_grad_();b=x.clone().requires_grad_()
        # Include a repeated edge to test weighted coalescing as well.
        edges=torch.tensor([[0,1,2,2,3,4,5,5,1],[1,0,1,0,4,3,4,3,0]])
        batch=torch.tensor([0,0,0,1,1,1]);roots=torch.tensor([0,3])
        expected=original.module(a,edges,batch,center_cell_idx=torch.tensor([0,0]))
        actual=fused.spatialprop_forward(b,edges,batch,roots)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        expected.square().sum().backward();actual.square().sum().backward()
        torch.testing.assert_close(b.grad,a.grad,rtol=1e-5,atol=1e-6)
        for (name,p),(name2,q) in zip(original.named_parameters(),fused.named_parameters()):
            self.assertEqual(name,name2)
            self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:torch.testing.assert_close(q.grad,p.grad,rtol=1e-5,atol=1e-6)


if __name__=="__main__":unittest.main()
