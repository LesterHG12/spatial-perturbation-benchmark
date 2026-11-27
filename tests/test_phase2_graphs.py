import unittest
import numpy as np
from scipy import sparse
from src.phase2_graphs import make_graph_pack,batch_graphs


class CleanGraphPacks(unittest.TestCase):
    def test_exact_two_hops_exclude_exposed_context_and_allow_only_focal_sender(self):
        graph=sparse.csr_matrix((np.ones(5),(np.arange(5),np.arange(1,6))),shape=(6,6))
        allowed=np.array([True,True,False,True,True,True])
        pack=make_graph_pack(graph,[0,3],allowed)
        self.assertEqual(pack["nodes"][pack["node_ptr"][0]:pack["node_ptr"][1]].tolist(),[0,1])
        self.assertEqual(pack["nodes"][pack["node_ptr"][1]:].tolist(),[3,4,5])
        special=make_graph_pack(graph,[0],allowed,center_exception=[2])
        self.assertEqual(special["nodes"].tolist(),[0,1,2])
        self.assertNotIn(3,special["nodes"])

    def test_disjoint_batch_offsets_preserve_message_direction_and_zero_root_index(self):
        graph=sparse.csr_matrix((np.ones(3),([0,1,2],[1,2,3])),shape=(4,4))
        pack=make_graph_pack(graph,[0,1],np.ones(4,bool))
        nodes,edge,batch,roots=batch_graphs(pack["node_ptr"],pack["edge_ptr"],pack["nodes"],pack["src"],pack["dst"],np.array([1,0]))
        self.assertEqual(nodes[roots].tolist(),[1,0])
        self.assertTrue((batch[edge[0]]==batch[edge[1]]).all())
        self.assertTrue(all(graph[nodes[d],nodes[s]] for s,d in edge.T))


if __name__=="__main__":unittest.main()
