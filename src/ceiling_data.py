"""Sparse pooled-expression sufficient statistics and guarded spatial blocks."""
import anndata as ad
import numpy as np
from scipy.spatial import cKDTree
from src.trans_pools import PSEUDOCOUNT


class PoolData:
    def __init__(self, handle, pool, loci, rows=None, groups=None):
        source = handle[pool]
        n = len(source["centers"])
        rows = np.arange(n) if rows is None else np.asarray(rows, int)
        self.pool, self.loci = pool, np.asarray(loci, str)
        self.centers = source["centers"][:][rows]
        self.controls = source["controls"][:][rows]
        self.mouse = ad.io.read_elem(source["center_mouse"])[rows].astype(str)
        self.section = ad.io.read_elem(source["center_section"])[rows].astype(str)
        labels = ad.io.read_elem(source["center_locus"])[rows].astype(str)
        self.locus = np.array([list(loci).index(label) for label in labels])
        self.case = ad.io.read_elem(source["case_linear"])[rows].tocsr()
        self.control = ad.io.read_elem(source["control_linear"])[rows].tocsr()
        self.delta_log = ad.io.read_elem(source["delta_mean_lognorm"])[rows].tocsr()
        self.weights = source["precision"][:][rows].astype(float)
        self.group = self.section if groups is None else np.asarray(groups, str)
        self.group_names = np.unique(self.group)
        self.group_rows = [np.flatnonzero(self.group == name) for name in self.group_names]
        self.group_mouse = np.array([self.mouse[rows[0]] for rows in self.group_rows])
        self.n_genes = self.case.shape[1]
        shape = (len(self.group_names), len(loci), self.n_genes)
        self.sum_case = np.zeros(shape)
        self.sum_control = np.zeros(shape)
        self.sum_log = np.zeros(shape)
        self.sum_w = np.zeros(shape[:2])
        self.n_centers = np.zeros(shape[:2], int)
        for j, rows in enumerate(self.group_rows):
            for g in range(len(loci)):
                selected = rows[self.locus[rows] == g]
                self.n_centers[j,g] = len(selected)
                if len(selected):
                    w = self.weights[selected]
                    self.sum_w[j,g] = w.sum()
                    self.sum_case[j,g] = np.asarray(self.case[selected].T @ w).ravel()
                    self.sum_control[j,g] = np.asarray(self.control[selected].T @ w).ravel()
                    self.sum_log[j,g] = np.asarray(self.delta_log[selected].T @ w).ravel()

    def aggregate(self, group_indices, variance=False):
        group_indices = np.asarray(group_indices, int)
        total_w = self.sum_w[group_indices].sum(axis=0)
        counts = self.n_centers[group_indices].sum(axis=0)
        denominator = total_w[:,None]
        a = np.divide(self.sum_case[group_indices].sum(axis=0), denominator, out=np.full((len(self.loci),self.n_genes),np.nan), where=denominator>0)
        b = np.divide(self.sum_control[group_indices].sum(axis=0), denominator, out=np.full_like(a,np.nan), where=denominator>0)
        log_delta = np.divide(self.sum_log[group_indices].sum(axis=0), denominator, out=np.full_like(a,np.nan), where=denominator>0)
        effect = np.log2((a+PSEUDOCOUNT)/(b+PSEUDOCOUNT))
        if not variance:
            return effect, counts, log_delta
        var = np.zeros_like(effect)
        neff = np.zeros(len(self.loci))
        rows = np.concatenate([self.group_rows[j] for j in group_indices])
        for g in range(len(self.loci)):
            selected = rows[self.locus[rows] == g]
            if not len(selected):
                var[g] = np.nan
                continue
            w = self.weights[selected]
            neff[g] = w.sum()**2/(w @ w)
            x, y = self.case[selected], self.control[selected]
            va = np.maximum(np.asarray(x.multiply(x).T @ w).ravel()/w.sum()-a[g]**2,0)/max(neff[g]-1,1)
            vb = np.maximum(np.asarray(y.multiply(y).T @ w).ravel()/w.sum()-b[g]**2,0)/max(neff[g]-1,1)
            cov = (np.asarray(x.multiply(y).T @ w).ravel()/w.sum()-a[g]*b[g])/max(neff[g]-1,1)
            var[g] = np.maximum(va/(a[g]+PSEUDOCOUNT)**2 + vb/(b[g]+PSEUDOCOUNT)**2 - 2*cov/((a[g]+PSEUDOCOUNT)*(b[g]+PSEUDOCOUNT)),0)/(np.log(2)**2)
        return effect, counts, log_delta, var, neff


def guarded_spatial_blocks(xy, centers, controls, graph, receiver_mask, core_um=1200.0, gap_um=300.0):
    """Fixed PCA-frame grid; entire case/control receiver support stays in a core.

    A center is never moved to improve locus coverage. All blocks have a 300um
    empty guard band, including across the checkerboard halves.
    """
    source_points = np.unique(np.r_[centers, controls.ravel()])
    origin = xy[source_points].mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((xy[source_points]-origin).T))
    for j in range(2):
        if axes[np.argmax(np.abs(axes[:,j])),j] < 0:
            axes[:,j] *= -1
    projected = (xy-origin) @ axes
    projected -= projected[source_points].min(axis=0)
    pitch = core_um+gap_um
    tile = np.floor(projected/pitch).astype(int)
    inside = ((projected-tile*pitch >= 0) & (projected-tile*pitch < core_um)).all(axis=1)
    kept, group, arms, support_sets = [], [], [], [set(),set()]
    graph = graph.tocsr()
    for j, center in enumerate(centers):
        nodes = np.r_[center,controls[j]]
        receivers = np.concatenate([graph.indices[graph.indptr[c]:graph.indptr[c+1]] for c in nodes])
        support = np.unique(np.r_[nodes,receivers[receiver_mask[receivers]]])
        if not inside[support].all() or not (tile[support] == tile[center]).all():
            continue
        arm = int(tile[center].sum()%2)
        kept.append(j)
        group.append(f"tile_{tile[center,0]}_{tile[center,1]}")
        arms.append(arm)
        support_sets[arm].update(support.tolist())
    distance = None
    if all(support_sets):
        left, right = [np.array(sorted(values),int) for values in support_sets]
        distance = float(cKDTree(xy[left]).query(xy[right])[0].min())
        assert distance >= gap_um-1e-6, f"Spatial support gap {distance} < {gap_um}"
    return np.array(kept,int), np.array(group,str), np.array(arms,int), {
        "core_um":core_um,"gap_um":gap_um,"min_cross_half_support_distance_um":distance,
        "n_retained_centers":len(kept),"n_support_cells_by_half":[len(s) for s in support_sets],
        "support_policy":"center, ten matched controls and all their guide-negative receivers must lie in the same guarded core",
        "partition_policy":"PCA frame fitted to Mouse2 case/control positions only; fixed geometry and checkerboard parity, no gene expression or outcome selection"}
