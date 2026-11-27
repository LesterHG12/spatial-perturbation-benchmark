import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from src.trans_pools import single_target_labels, receiver_pool_mask, pooled_effect
from src.ceiling_data import guarded_spatial_blocks


class TransPools(unittest.TestCase):
    def test_single_target_allows_safe_coguide_but_never_second_knockout(self):
        guides = sparse.csr_matrix([[1,0,0],[1,0,2],[1,1,0],[0,0,2],[0,0,0]])
        labels,n = single_target_labels(guides,["A","B","safe_harbour_ntc"])
        self.assertEqual(labels.tolist(),["A","A","MultiTarget","safe_harbour_ntc","Unassigned"])
        self.assertEqual(n.tolist(),[1,1,2,0,0])

    def test_lineage_masks_exclude_both_guide_flags_and_other_lineages(self):
        obs = pd.DataFrame({"cell_type":["CA1_Pyr","Astrocyte","Interneuron","OPC","Cortical_Pyr"],
            "guide_umi_count":[0,0,1,0,0],"is_perturbed":[False,False,False,True,False],"analysis_eligible":[True]*5})
        self.assertEqual(receiver_pool_mask(obs,"All").tolist(),[True,True,False,False,True])
        self.assertEqual(receiver_pool_mask(obs,"Neuronal").tolist(),[True,False,False,False,False])
        self.assertEqual(receiver_pool_mask(obs,"Glial").tolist(),[False,True,False,False,False])

    def test_pseudobulk_lfc_pools_linear_means_before_log(self):
        case,control = sparse.csr_matrix([[1.0],[9.0]]),sparse.csr_matrix([[1.0],[1.0]])
        result = pooled_effect(case,control,np.array([1,1]))
        self.assertAlmostEqual(float(result[0]),np.log2((5+1e-6)/(1+1e-6)))
        self.assertNotAlmostEqual(float(result[0]),np.log2(9)/2,places=2)

    def test_spatial_cores_separate_entire_supports_and_drop_boundary_crossing(self):
        # Four widely separated clouds; no receiver edge crosses its own cloud.
        xy = np.array([[0,0],[10,0],[1600,0],[1610,0],[0,1600],[10,1600],[1600,1600],[1610,1600]],float)
        centers = np.array([0,2,4,6])
        controls = np.repeat(centers[:,None]+1,10,axis=1)
        graph = sparse.csr_matrix((np.ones(8),(np.arange(8),np.array([1,0,3,2,5,4,7,6]))),shape=(8,8))
        kept,groups,arms,audit = guarded_spatial_blocks(xy,centers,controls,graph,np.ones(8,bool),1200,300)
        self.assertEqual(len(kept),4)
        self.assertGreaterEqual(audit["min_cross_half_support_distance_um"],300)
        # Add a distant receiver to a center: it must be excluded as a unit.
        changed = graph.tolil();changed[0,3]=1
        kept2,_,_,_ = guarded_spatial_blocks(xy,centers,controls,changed.tocsr(),np.ones(8,bool),1200,300)
        self.assertNotIn(0,kept2)


if __name__=="__main__":
    unittest.main()
