"""
FOP-OPTICS: Finding of the Ordering Peaks Based on OPTICS.

Core implementation of the FOP-OPTICS algorithm from:
Tang et al. (2021) - Intelligent Data Analysis 25, 1453-1471.

Key innovations:
1. Adaptive eps per cluster via Demarcation Points (DP) from the Cluster-Ordering
2. Automatic determination of cluster count from reachability-plot peaks
3. Noise recognition via density-mutation detection (parameter mu)
4. k-NN optimization for O(n) time complexity
"""

import numpy as np
from typing import Optional, List, Tuple, Dict
from sklearn.base import BaseEstimator, ClusterMixin
from .optics import optics_ordering
from .utils import normalize_to_01


class FOP_OPTICS(BaseEstimator, ClusterMixin):
    """
    FOP-OPTICS clustering algorithm.

    Parameters
    ----------
    min_pts : int, default=5
        Minimum number of points to form a core point (MinPts).
        Range typically [5, 50]; has little influence within this range.
    c_num : int or None, default=None
        Number of clusters. If None, must be inferred from reachability-plot
        or provided later. Corresponds to Cnum in the paper.
    mu : float, default=0.2
        Noise control rate. The last mu fraction of points in each cluster
        (sorted by ascending RD) are tested for noise.
        * 0.0 = no noise detection
        * 0.2 = default (20% of points tested)
        Increase if dataset is noisy.
    alpha : float, default=2.0
        Exponent controlling influence of SLPP, DC, IC in the DP score M.
        Default value per Tang et al.
    gamma : int or None, default=None
        Local neighbor radius for finding Local Peak Points (LPP).
        If None, defaults to min_pts * 2 (as per Table 2 in paper).
    k_nn : int or None, default=None
        Number of nearest neighbors for k-NN optimization.
        If None, defaults to min_pts * 2.
    eps : float or None, default=None
        Maximum radius for OPTICS neighborhood search. If None, determined
        automatically from k-NN distances.
    metric : str, default='euclidean'
        Distance metric.

    Attributes
    ----------
    labels_ : np.ndarray of shape (n_samples,)
        Cluster labels for each point. -1 indicates noise.
    cluster_ordering_ : np.ndarray
        Indices of points in OPTICS cluster-ordering.
    reachability_distances_ : np.ndarray
        Reachability-distances for points in the ordering.
    demarcation_points_ : list of dict
        Each dict contains 'order' (position in CO), 'rd' (reachability-distance),
        and 'eps' (adaptive eps for the cluster).
    lpp_set_ : list of dict
        Local Peak Points found in the CO.
    """

    def __init__(
        self,
        min_pts: int = 5,
        c_num: Optional[int] = None,
        mu: float = 0.2,
        alpha: float = 2.0,
        gamma: Optional[int] = None,
        k_nn: Optional[int] = None,
        eps: Optional[float] = None,
        metric: str = "euclidean",
    ):
        self.min_pts = min_pts
        self.c_num = c_num
        self.mu = mu
        self.alpha = alpha
        self.gamma = gamma if gamma is not None else min_pts * 2
        self.k_nn = k_nn if k_nn is not None else min_pts * 2
        self.eps = eps
        self.metric = metric

        # Results
        self.labels_ = None
        self.cluster_ordering_ = None
        self.reachability_distances_ = None
        self.demarcation_points_ = None
        self.lpp_set_ = None

    def fit(self, X: np.ndarray) -> "FOP_OPTICS":
        """
        Fit the FOP-OPTICS model to data X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        self : FOP_OPTICS
            Fitted model.
        """
        n_samples = X.shape[0]

        # Step 1: Generate Cluster-Ordering via OPTICS
        ordering, reach_dist = optics_ordering(
            X,
            min_pts=self.min_pts,
            eps=self.eps,
            k_nn=self.k_nn,
            metric=self.metric,
        )
        self.cluster_ordering_ = ordering
        self.reachability_distances_ = reach_dist

        # If c_num not provided, try to estimate from reachability plot
        if self.c_num is None:
            self.c_num = self._estimate_cnum(reach_dist)

        # Step 2: Find Local Peak Points (LPP) from CO
        lpp_set_raw = self._find_local_peaks(reach_dist, self.gamma)
        # Filter out LPPs with non-finite RD (INF or NaN)
        lpp_set = [lpp for lpp in lpp_set_raw if np.isfinite(lpp['rd'])]
        self.lpp_set_ = lpp_set

        # Step 3: Determine Demarcation Points (Algorithm 1)
        dp_set = self._determine_dp(reach_dist, lpp_set, n_samples, self.c_num)
        self.demarcation_points_ = dp_set

        # Step 4: Assign labels using adaptive eps per cluster
        self.labels_ = self._assign_labels(
            ordering, reach_dist, dp_set, n_samples
        )

        # Step 5: Noise recognition (Algorithm 2)
        if self.mu > 0:
            self.labels_ = self._noise_recognition(
                ordering, reach_dist, dp_set, self.labels_, self.mu
            )

        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    # ------------------------------------------------------------------
    # Helper: estimate number of clusters from reachability plot
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_cnum(reach_dist: np.ndarray) -> int:
        """
        Estimate number of clusters from reachability-distances.
        Simple heuristic: count large valleys in the reachability plot.
        Falls back to sqrt(n) / 2 as a rough estimate.
        """
        n = len(reach_dist)
        if n < 10:
            return 1
        # Use median as threshold for "valley" detection
        threshold = np.median(reach_dist[np.isfinite(reach_dist)])
        # Find runs of values below threshold
        below = reach_dist < threshold
        # Count transitions from above to below
        transitions = np.diff(below.astype(int))
        num_valleys = max(1, np.sum(transitions == 1))
        # Cap to reasonable number
        return min(num_valleys, int(np.sqrt(n)))

    # ------------------------------------------------------------------
    # Step 2: Find Local Peak Points (LPP) — Definition 8 & Algorithm 1, lines 3-8
    # ------------------------------------------------------------------
    @staticmethod
    def _find_local_peaks(
        reach_dist: np.ndarray, gamma: int
    ) -> List[Dict[str, float]]:
        """
        Find Local Peak Points (LPP) in the Cluster-Ordering.

        For each sliding window of size gamma over CO, take the point with
        maximum RD as a Local Peak Point.

        Parameters
        ----------
        reach_dist : np.ndarray
            Reachability-distances in cluster-ordering.
        gamma : int
            Local neighbor radius (window size).

        Returns
        -------
        lpp_set : list of dict
            Each dict: {'order': int, 'rd': float}.
        """
        n = len(reach_dist)
        lpp_set = []
        seen_orders = set()

        i = 0
        while i < n - gamma:
            window = reach_dist[i:i + gamma]
            local_max_idx = i + np.argmax(window)
            if local_max_idx not in seen_orders:
                seen_orders.add(local_max_idx)
                lpp_set.append({
                    'order': local_max_idx,
                    'rd': reach_dist[local_max_idx]
                })
            i += gamma

        return lpp_set

    # ------------------------------------------------------------------
    # Step 3: Determine Demarcation Points — Algorithm 1, lines 9-32
    # ------------------------------------------------------------------
    def _determine_dp(
        self,
        reach_dist: np.ndarray,
        lpp_set: List[Dict],
        n_samples: int,
        c_num: int,
    ) -> List[Dict]:
        """
        Algorithm 1: Determine Demarcation Points (DP) from LPP set.

        Each DP's reachability-distance becomes the adaptive eps for its cluster.

        Parameters
        ----------
        reach_dist : np.ndarray
            Reachability-distances in CO.
        lpp_set : list of dict
            Local Peak Points.
        n_samples : int
            Total number of points.
        c_num : int
            Desired number of clusters.

        Returns
        -------
        dp_set : list of dict
            Demarcation Points, sorted by order in CO.
        """
        if not lpp_set:
            return []

        # Line 9: Sort LS in descending LPV order
        ls_sorted = sorted(lpp_set, key=lambda x: x['rd'], reverse=True)

        # Line 3: Add element with largest FINITE RD in CO to DPS
        finite_rds = np.where(np.isfinite(reach_dist))[0]
        if len(finite_rds) == 0:
            max_rd_idx = ls_sorted[0]['order']
        else:
            max_rd_idx = finite_rds[np.argmax(reach_dist[finite_rds])]
        dp_set = [{'order': max_rd_idx, 'rd': reach_dist[max_rd_idx]}]
        dp_orders = {max_rd_idx}

        # Threshold for SLPP condition (line 14)
        len_threshold = n_samples / c_num

        mset = []  # (lpp_dict, M_score)

        # Line 10: Iterate over LS
        for ls_i in ls_sorted:
            if ls_i['order'] in dp_orders:
                continue

            # Line 11: Count number of divided CO segments with current DPS
            dp_sorted = sorted(dp_set, key=lambda x: x['order'])
            c = len(dp_sorted) + 1  # number of segments = |DPS| + 1 (first point in CO is a DP implicitly? No, DP count = segments)
            # Actually line 11: C is number of divided CO with points in DPS
            # If we have k DPs, they divide CO into k+1 segments, but the paper
            # seems to treat C as the number of DPs + 1 (clusters formed so far)
            c = len(dp_set) + 1  # segments

            # Line 12: Sort DPS in ascending LPO order (done above)

            # Line 13: Compute SLPP_i via Eq. (3)
            slpp_i = self._compute_slpp(ls_i, dp_sorted)

            # Line 14: If SLPP > len(D)/Cnum and C < Cnum → add directly
            if slpp_i > len_threshold and c < c_num:
                dp_set.append(dict(ls_i))
                dp_orders.add(ls_i['order'])
                if len(dp_set) == c_num:
                    # Line 16-17: reached desired number
                    # Sort by order before returning
                    dp_set.sort(key=lambda x: x['order'])
                    return dp_set
            else:
                # Lines 19-23: Compute DC, IC, M for later selection
                dc_i = self._compute_dc(ls_i, reach_dist, dp_sorted)
                ic_i = self._compute_ic(ls_i, reach_dist, dp_sorted)
                # Normalize to [0,1] before computing M (Eq. 7 applied to SLPP, DC, IC)
                # We'll normalize all collected values at once later
                mset.append({
                    'lpp': ls_i,
                    'slpp': slpp_i,
                    'dc': dc_i,
                    'ic': ic_i,
                })

        # Lines 25-30: While C < Cnum, pick LPP with max M from MSet
        if mset and len(dp_set) < c_num:
            # Normalize SLPP, DC, IC across all candidates
            slpp_vals = np.array([m['slpp'] for m in mset])
            dc_vals = np.array([m['dc'] for m in mset])
            ic_vals = np.array([m['ic'] for m in mset])

            slpp_norm = normalize_to_01(slpp_vals)
            dc_norm = normalize_to_01(dc_vals)
            ic_norm = normalize_to_01(ic_vals)

            # Eq. (6): M_i = LPV_i × (SLPP + DC + IC)^alpha
            for idx, m in enumerate(mset):
                lpv = m['lpp']['rd']
                combined = slpp_norm[idx] + dc_norm[idx] + ic_norm[idx]
                m['M'] = lpv * (combined ** self.alpha)

            # Sort by M descending
            mset.sort(key=lambda x: x['M'], reverse=True)

            while len(dp_set) < c_num and mset:
                best = mset.pop(0)
                if best['lpp']['order'] not in dp_orders:
                    dp_set.append(dict(best['lpp']))
                    dp_orders.add(best['lpp']['order'])

        # Sort by order before returning
        dp_set.sort(key=lambda x: x['order'])
        return dp_set

    @staticmethod
    def _compute_slpp(lpp: Dict, dp_sorted: List[Dict]) -> float:
        """
        Compute SLPP via Eq. (3):
        SLPP_i = min(|LPO_i - LPO_j|) for j = 1,...,i-1 (larger LPV, already in DP).
        If no larger LPV points exist, return a large value.
        """
        order_i = lpp['order']
        if not dp_sorted:
            return float('inf')
        spans = [abs(order_i - dp['order']) for dp in dp_sorted]
        return min(spans)

    @staticmethod
    def _compute_dc(
        lpp: Dict,
        reach_dist: np.ndarray,
        dp_sorted: List[Dict],
    ) -> float:
        """
        Compute Depth of Cluster via Eq. (4).

        Find two closest DPs with larger LPV on left and right of LPP.
        The clusters formed are the RD segments between those DPs and LPP.
        DC_i = LPV_i - max(mean(C_left), mean(C_right))
        """
        order_i = lpp['order']
        lpv_i = lpp['rd']

        # Find left and right bounding DPs (closest DPs with larger LPV)
        left_dp = None
        right_dp = None
        for dp in sorted(dp_sorted, key=lambda x: x['order']):
            if dp['rd'] > lpv_i:
                if dp['order'] < order_i:
                    if left_dp is None or dp['order'] > left_dp['order']:
                        left_dp = dp
                elif dp['order'] > order_i:
                    if right_dp is None or dp['order'] < right_dp['order']:
                        right_dp = dp

        means = []
        if left_dp is not None:
            left_seg = reach_dist[left_dp['order']:order_i]
            if len(left_seg) > 0:
                means.append(np.nanmean(left_seg))
        if right_dp is not None:
            right_seg = reach_dist[order_i:right_dp['order']]
            if len(right_seg) > 0:
                means.append(np.nanmean(right_seg))

        if not means:
            return 0.0

        return max(0.0, lpv_i - max(means))

    @staticmethod
    def _compute_ic(
        lpp: Dict,
        reach_dist: np.ndarray,
        dp_sorted: List[Dict],
    ) -> float:
        """
        Compute Irrelevance of Clusters via Eq. (5).

        IC_i = (LPV_i - mean(C_left)) × (LPV_i - mean(C_right))
        Measures how different the two adjacent clusters are from each other.
        """
        order_i = lpp['order']
        lpv_i = lpp['rd']

        # Find left and right bounding DPs
        left_dp = None
        right_dp = None
        for dp in sorted(dp_sorted, key=lambda x: x['order']):
            if dp['rd'] > lpv_i:
                if dp['order'] < order_i:
                    if left_dp is None or dp['order'] > left_dp['order']:
                        left_dp = dp
                elif dp['order'] > order_i:
                    if right_dp is None or dp['order'] < right_dp['order']:
                        right_dp = dp

        left_diff = 0.0
        right_diff = 0.0

        if left_dp is not None:
            left_seg = reach_dist[left_dp['order']:order_i]
            if len(left_seg) > 0:
                left_diff = lpv_i - np.nanmean(left_seg)
        if right_dp is not None:
            right_seg = reach_dist[order_i:right_dp['order']]
            if len(right_seg) > 0:
                right_diff = lpv_i - np.nanmean(right_seg)

        product = left_diff * right_diff
        if np.isnan(product) or np.isinf(product):
            return 0.0
        return max(0.0, product)

    # ------------------------------------------------------------------
    # Step 4: Assign labels
    # ------------------------------------------------------------------
    def _assign_labels(
        self,
        ordering: np.ndarray,
        reach_dist: np.ndarray,
        dp_set: List[Dict],
        n_samples: int,
    ) -> np.ndarray:
        """
        Assign cluster labels using DP reachability-distances as adaptive eps.

        Each DP's RD is the eps for its cluster. Points with RD > eps are noise.
        """
        labels = np.full(n_samples, -1, dtype=int)

        if not dp_set:
            # No DP found: everything is one cluster or noise
            for idx in ordering:
                labels[idx] = 0
            return labels

        # DP orders define cluster boundaries in CO.
        # Each DP corresponds to the point with highest RD in a cluster.
        # The DP's left side (valley) forms the cluster; the DP's RD is the
        # max allowed RD for points in that cluster.
        # Segments between DPs define clusters.

        dp_orders = sorted([dp['order'] for dp in dp_set])

        # Build segments from consecutive DPs.
        # We want EXACTLY c_num clusters. Each DP defines a boundary between
        # clusters. With k = len(dp_orders) DPs, we get k+1 segments naturally.
        # We merge the last two segments if we have too many.
        segments = []
        prev = 0
        for o in dp_orders:
            segments.append((prev, o))
            prev = o
        segments.append((prev, len(ordering)))

        # If we have more segments than c_num, merge the last two
        desired_clusters = min(len(dp_set), len(segments))
        if len(segments) > desired_clusters and len(segments) >= 2:
            # Merge the last two segments
            merged_start = segments[-2][0]
            merged_end = segments[-1][1]
            segments = segments[:-2] + [(merged_start, merged_end)]

        # eps for each segment: the maximum finite RD within the segment,
        # or the RD of the DP at the right boundary, whichever is larger.
        # This ensures all points in the segment have a chance to belong.
        for cluster_id, (start, end) in enumerate(segments):
            if start >= len(ordering) or end <= start:
                continue

            seg_rds = reach_dist[start:end]
            finite_seg_rds = seg_rds[np.isfinite(seg_rds)]

            if len(finite_seg_rds) > 0:
                eps_cluster = np.max(finite_seg_rds)
            elif cluster_id < len(dp_set):
                eps_cluster = dp_set[cluster_id]['rd']
            else:
                finite_rds = reach_dist[np.isfinite(reach_dist)]
                eps_cluster = np.max(finite_rds) if len(finite_rds) > 0 else np.inf

            if not np.isfinite(eps_cluster):
                eps_cluster = np.inf

            for pos in range(start, min(end, len(ordering))):
                pt_idx = ordering[pos]
                rd_val = reach_dist[pos]
                if not np.isfinite(rd_val) or rd_val <= eps_cluster:
                    labels[pt_idx] = cluster_id
                else:
                    labels[pt_idx] = -1

        return labels

    # ------------------------------------------------------------------
    # Step 5: Noise recognition — Algorithm 2
    # ------------------------------------------------------------------
    def _noise_recognition(
        self,
        ordering: np.ndarray,
        reach_dist: np.ndarray,
        dp_set: List[Dict],
        labels: np.ndarray,
        mu: float,
    ) -> np.ndarray:
        """
        Algorithm 2: Noise recognition using density-mutation detection.

        For each cluster segment in CO, sort points by ascending RD,
        compute Oeps(P_i) via Eq. (8), detect mutation point A where
        Oeps(P_i) / Meps > 1/mu, and label points with RD > RD(A) as noise.

        Parameters
        ----------
        ordering : np.ndarray
            Point indices in cluster-ordering.
        reach_dist : np.ndarray
            Reachability-distances in CO.
        dp_set : list of dict
            Demarcation points.
        labels : np.ndarray
            Current cluster labels.
        mu : float
            Noise control rate.

        Returns
        -------
        labels : np.ndarray
            Updated labels with noise (-1).
        """
        if mu == 0:
            return labels

        # Divide CO into segments by DP orders
        dp_orders = sorted([dp['order'] for dp in dp_set])

        segments = []
        prev = 0
        for dp_o in dp_orders:
            segments.append((prev, dp_o))
            prev = dp_o
        segments.append((prev, len(ordering)))

        for cluster_id, (start, end) in enumerate(segments):
            if end - start < 3:
                continue

            # Get points in this segment
            seg_orders = np.arange(start, end)
            seg_rds = reach_dist[start:end]
            seg_point_indices = ordering[start:end]

            # Sort by ascending RD (Algorithm 2, line 9)
            sorted_idx = np.argsort(seg_rds)
            sorted_rds = seg_rds[sorted_idx]
            sorted_pts = seg_point_indices[sorted_idx]

            l_subco = len(sorted_rds)
            o_minpts = max(1, int(np.ceil(l_subco * 0.05)))  # line 10

            if l_subco <= 2 * o_minpts:
                continue

            # Compute Oeps for each point via Eq. (8) (lines 10-12)
            oeps_set = []
            for i in range(o_minpts, l_subco - o_minpts):
                oeps_val = sorted_rds[i + o_minpts] - sorted_rds[i - o_minpts]
                oeps_set.append({
                    'idx_in_sorted': i,
                    'rd': sorted_rds[i],
                    'pt_original': sorted_pts[i],
                    'oeps': oeps_val,
                })

            if not oeps_set:
                continue

            # Median of Oeps values (line 13)
            oeps_vals_array = np.array([o['oeps'] for o in oeps_set])
            meps = np.median(oeps_vals_array)

            if meps == 0:
                continue

            # Find the first mutation point where Oeps(P) / Meps > 1/mu (line 14)
            mutation_point = None
            for o in oeps_set:
                if o['oeps'] / meps > 1.0 / mu:
                    mutation_point = o
                    break

            if mutation_point is not None:
                # Update eps for this cluster: RD of the mutation point (lines 15-17)
                eps_new = mutation_point['rd']
                # Points with RD > eps_new are noise
                for o in oeps_set:
                    if o['rd'] > eps_new:
                        labels[o['pt_original']] = -1

        return labels
