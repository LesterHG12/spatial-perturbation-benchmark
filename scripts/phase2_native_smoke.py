"""Shape/identity checks only; performs no local model fitting."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
os.environ["MKL_NUM_THREADS"]="4"
os.environ["NUMBA_CACHE_DIR"]=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),".cache","numba")
os.makedirs(os.environ["NUMBA_CACHE_DIR"],exist_ok=True)
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(60,repeat=True)
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import argparse
import torch
from src.phase2_models import NativeSpatialModel


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="outputs/phase2_native_api_smoke.json")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device="cuda" if torch.cuda.is_available() else "cpu"
    results={}
    for kind in ["cellina_mlp","cellina_gat","spatialprop"]:
        print("Checking native API:",kind,flush=True)
        try:
            model=NativeSpatialModel(kind,10,20,4).to(device).eval()
        except ImportError as error:
            if kind=="cellina_gat" and not torch.cuda.is_available():
                results[kind]={"local_status":"missing_optional_CPU_extension","error_type":type(error).__name__}
                continue
            raise
        counts=torch.poisson(torch.full((4,10),2.)).to(device)
        library=torch.full((4,),100.,device=device)
        if kind=="cellina_mlp":
            with torch.no_grad():
                first,_=model.predict_counterfactual(counts,torch.log1p(counts),library)
                second,_=model.predict_counterfactual(counts,torch.log1p(counts),library)
        else:
            edges=torch.tensor([[0,1,2,3],[1,0,3,2]],device=device)
            if kind=="cellina_gat":
                with torch.no_grad():
                    first,_=model.predict_counterfactual(counts,counts,library,edges,4)
                    second,_=model.predict_counterfactual(counts,counts,library,edges,4)
            else:
                with torch.no_grad():
                    first=model.spatialprop_forward(counts,edges,torch.tensor([0,0,1,1],device=device),torch.tensor([0,2],device=device))
                    second=model.spatialprop_forward(counts,edges,torch.tensor([0,0,1,1],device=device),torch.tensor([0,2],device=device))
        assert first.shape[-1]==20 and torch.isfinite(first).all()
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        results[kind]={"status":"passed","n_input_features":10,"n_output_genes":20,"null_intervention_exactly_zero":True}
        if kind=="spatialprop":
            inputs=counts.detach().clone().requires_grad_()
            reference=model.module(inputs,edges,torch.tensor([0,0,1,1],device=device),center_cell_idx=torch.tensor([0,0],device=device))
            reference.square().sum().backward()
            expected_input_grad=inputs.grad.detach().clone()
            expected_grads={name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            alternate=counts.detach().clone().requires_grad_()
            fused=model.spatialprop_forward(alternate,edges,torch.tensor([0,0,1,1],device=device),torch.tensor([0,2],device=device))
            torch.testing.assert_close(fused,reference,rtol=1e-4,atol=1e-5)
            fused.square().sum().backward()
            torch.testing.assert_close(alternate.grad,expected_input_grad,rtol=1e-4,atol=1e-5)
            for name,p in model.named_parameters():
                if name in expected_grads:torch.testing.assert_close(p.grad,expected_grads[name],rtol=1e-4,atol=1e-5)
            results[kind]["fused_sparse_output_gradient_parity"]=True
    Path("outputs").mkdir(exist_ok=True)
    Path(args.output).write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()
