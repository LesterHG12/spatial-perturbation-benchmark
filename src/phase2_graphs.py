"""Exact two-hop directed neighborhood packs, with explicit clean-node masks."""
import numpy as np
from numba import njit


@njit(cache=True)
def _pack(indptr, indices, roots, allowed, center_exception, counts_only, node_ptr, edge_ptr):
    n = len(indptr)-1
    seen,local = np.zeros(n,np.int64),np.zeros(n,np.int32)
    sizes,edges = np.zeros(len(roots),np.int64),np.zeros(len(roots),np.int64)
    if counts_only:
        nodes_out,src_out,dst_out = np.empty(0,np.int32),np.empty(0,np.int16),np.empty(0,np.int16)
    else:
        nodes_out = np.empty(node_ptr[-1],np.int32)
        src_out,dst_out = np.empty(edge_ptr[-1],np.int16),np.empty(edge_ptr[-1],np.int16)
    for k in range(len(roots)):
        root,stamp = roots[k],k+1
        exception = center_exception[k]
        nodes = np.empty(241,np.int32)
        nodes[0],seen[root],local[root] = root,stamp,0
        total,frontier_start,frontier_end = 1,0,1
        for hop in range(2):
            for p in range(frontier_start,frontier_end):
                cell = nodes[p]
                for q in range(indptr[cell],indptr[cell+1]):
                    neighbor = indices[q]
                    if (allowed[neighbor] or neighbor==exception) and seen[neighbor]!=stamp:
                        seen[neighbor],local[neighbor] = stamp,total
                        nodes[total] = neighbor
                        total += 1
            frontier_start,frontier_end = frontier_end,total
        sizes[k] = total
        e = 0
        for destination in range(total):
            cell = nodes[destination]
            for q in range(indptr[cell],indptr[cell+1]):
                neighbor = indices[q]
                if seen[neighbor]==stamp and neighbor!=cell:
                    if not counts_only:
                        src_out[edge_ptr[k]+e],dst_out[edge_ptr[k]+e] = local[neighbor],destination
                    e += 1
        edges[k] = e
        if not counts_only:
            nodes_out[node_ptr[k]:node_ptr[k+1]] = nodes[:total]
    return sizes,edges,nodes_out,src_out,dst_out


def make_graph_pack(graph,roots,allowed,center_exception=None):
    graph = graph.tocsr()
    assert np.diff(graph.indptr).max()<=15, "Exact two-hop capacity assumes the canonical 15-NN graph"
    roots = np.asarray(roots,np.int32)
    allowed = np.asarray(allowed,bool)
    exceptions = np.full(len(roots),-1,np.int32) if center_exception is None else np.asarray(center_exception,np.int32)
    assert allowed[roots].all(), "A focal receiver/training root is ineligible"
    empty = np.zeros(len(roots)+1,np.int64)
    sizes,edges,_,_,_ = _pack(graph.indptr,graph.indices,roots,allowed,exceptions,True,empty,empty)
    node_ptr,edge_ptr = np.r_[0,np.cumsum(sizes)],np.r_[0,np.cumsum(edges)]
    _,_,nodes,src,dst = _pack(graph.indptr,graph.indices,roots,allowed,exceptions,False,node_ptr,edge_ptr)
    assert np.all(allowed[nodes] | np.repeat(exceptions,np.diff(node_ptr)).__eq__(nodes))
    return {"roots":roots,"exception":exceptions,"node_ptr":node_ptr,"edge_ptr":edge_ptr,"nodes":nodes,"src":src,"dst":dst}


@njit(cache=True)
def batch_graphs(node_ptr,edge_ptr,nodes,src,dst,rows):
    nv,ne = 0,0
    for row in rows:
        nv += node_ptr[row+1]-node_ptr[row]
        ne += edge_ptr[row+1]-edge_ptr[row]
    output = np.empty(nv,np.int64)
    edge = np.empty((2,ne),np.int64)
    batch,root_positions = np.empty(nv,np.int64),np.empty(len(rows),np.int64)
    ni,ei = 0,0
    for b in range(len(rows)):
        row = rows[b]
        start,end = node_ptr[row],node_ptr[row+1]
        first,last = edge_ptr[row],edge_ptr[row+1]
        size = end-start
        root_positions[b] = ni
        output[ni:ni+size] = nodes[start:end]
        batch[ni:ni+size] = b
        for j in range(last-first):
            edge[0,ei+j],edge[1,ei+j] = ni+src[first+j],ni+dst[first+j]
        ni,ei = ni+size,ei+last-first
    return output,edge,batch,root_positions
