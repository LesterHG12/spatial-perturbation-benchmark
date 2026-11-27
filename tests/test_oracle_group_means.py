import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import h5py,pandas as pd
import numpy as np
import torch
from src.phase3_runtime import copy_empirical_group_mean,oracle_sender_states


class EmpiricalOracleMean(unittest.TestCase):
    def test_production_width_and_four_row_group_match_explicit_reference(self):
        torch.set_num_threads(2)
        source=(torch.arange(1807*3045,dtype=torch.float32).reshape(1807,3045)%97)/11
        destination=torch.full_like(source,-1);rows=np.array([0,17,38,199])
        copy_empirical_group_mean(destination,source,rows)
        expected=source[torch.tensor(rows)].mean(0)
        for row in rows:torch.testing.assert_close(destination[row],expected)
        self.assertEqual(destination.shape,(1807,3045));self.assertTrue(torch.all(destination[1]==-1))

    def test_strided_destination_singleton_and_empty_groups(self):
        source=torch.arange(35,dtype=torch.float32).reshape(5,7)
        destination=torch.zeros(7,5).T
        copy_empirical_group_mean(destination,source,np.array([3]))
        torch.testing.assert_close(destination[3],source[3])
        before=destination.clone();copy_empirical_group_mean(destination,source,np.array([],dtype=int))
        torch.testing.assert_close(destination,before)

    def test_oracle_masks_and_animal_ntc_boundaries_against_numpy(self):
        actual=np.arange(30,dtype=np.float32).reshape(6,5)/7
        wt=torch.ones((6,5))*3
        data=SimpleNamespace(heldout="GSM9659883",device="cpu",x=torch.log1p(torch.tensor(actual)),
            full_indices=np.arange(5),features=np.arange(5),obs=pd.DataFrame({
                "cell_type":["a","a","a","b","a","a"],
                "mouse_id":["GSM9659883"]*4+["GSM8449354","GSM9659883"]}))
        labels=np.array(["Lrrk2"]*5+["safe_harbour_ntc"])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"masks.h5"
            with h5py.File(path,"w") as handle:
                handle["lr_mask"]=np.array([1,0,0,1,0],bool)
                handle["strict_intracellular_mask"]=np.array([0,1,1,0,0],bool)
            handle=h5py.File(path,"r")
            with patch("src.phase3_runtime.h5py.File",return_value=handle):
                states,_=oracle_sender_states(data,np.arange(6),labels,wt)
        expected=np.full((6,5),3.,np.float32);expected[:3]=actual[:3].mean(0);expected[3]=actual[3]
        np.testing.assert_allclose(states["oracle_full"],expected,atol=1e-6)
        for name,mask in [("oracle_secretome_surfaceome",[1,0,0,1,0]),("oracle_intracellular",[0,1,1,0,0])]:
            reference=np.where(np.array(mask,bool)[None],expected,wt.numpy())
            np.testing.assert_allclose(states[name],reference,atol=1e-6)
