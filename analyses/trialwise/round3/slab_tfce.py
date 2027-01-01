"""Exact two-tailed TFCE by a descending component tree. Requires a C++11 compiler."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from feedback import check
from group_searchlight import corrected, flips, studentize

# Each vertex starts a new component. Previous components touching that vertex
# finish at its height, and point to it in a tree. Union-find path compression
# must not alter the tree used to propagate the integral back to the leaves.
_KERNEL = r"""
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

extern "C" void enhance(int n, const int *adj, const double *t, double *out) {
    std::vector<int> order(n), parent(n,-1), next(n,-1), extent(n,1);
    std::vector<double> h(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i=0; i<n; ++i) h[i] = std::abs(t[i]);
    std::sort(order.begin(), order.end(), [&](int a, int b) {return h[a] > h[b];});
    for (int i=0; i<n; ++i) h[i] = h[i]*h[i]*h[i]/3;
    for (int i : order) {
        parent[i] = i;
        for (int j=0; j<26; ++j) {
            int r = adj[26*i+j];
            if (r<0 || parent[r]<0 || (t[i]>0)!=(t[r]>0)) continue;
            while (parent[r]!=r) {
                parent[r] = parent[parent[r]];
                r = parent[r];
            }
            if (r==i) continue;
            out[r] = std::sqrt(double(extent[r]))*(h[r]-h[i]);
            extent[i] += extent[r];
            parent[r] = next[r] = i;
        }
    }
    for (int k=n-1; k>=0; --k) {
        int i = order[k];
        if (next[i]==-1) out[i] = std::sqrt(double(extent[i]))*h[i];
        else out[i] += out[next[i]];
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    # The loaded image remains resident on Unix after the private build is removed.
    with TemporaryDirectory() as d:
        lib = Path(d) / "enhance.so"
        subprocess.run(
            [
                "c++",
                "-std=c++11",
                "-shared",
                "-fPIC",
                "-O3",
                "-x",
                "c++",
                "-",
                "-o",
                lib,
            ],
            input=_KERNEL,
            text=True,
            check=True,
        )
        fun = ctypes.CDLL(str(lib)).enhance
        array = np.ctypeslib.ndpointer
        vector = array(np.float64, ndim=1, flags="C_CONTIGUOUS")
        fun.argtypes = [
            ctypes.c_int,
            array(np.int32, ndim=2, flags="C_CONTIGUOUS"),
            vector,
            vector,
        ]
        fun.restype = None
        return fun


def neighbors(mask):
    check(mask.ndim == 3 and mask.dtype == bool and mask.any(), "Invalid support")
    grid = np.full(mask.shape, -1, dtype=np.int32)
    grid[mask] = np.arange(mask.sum())
    padded = np.pad(grid, 1, constant_values=-1)
    xyz = np.argwhere(mask) + 1
    adj = np.empty((len(xyz), 26), dtype=np.int32)
    steps = (s for s in product((-1, 0, 1), repeat=3) if any(s))
    for j, step in enumerate(steps):
        adj[:, j] = padded[tuple((xyz + step).T)]
    return adj


def enhancer(mask):
    """Return the absolute TFCE score, with opposite signs never connected."""
    adj = neighbors(mask)
    kernel = _kernel()

    def apply(t):
        t = np.ascontiguousarray(t, dtype=float)
        check(t.shape == (len(adj),) and np.isfinite(t).all(), "Invalid statistic")
        out = np.empty_like(t)
        kernel(len(t), adj, t, out)
        return out

    return apply


def inference(values, mask, workers):
    """One randomization distribution per map, common support and both signs."""
    n, m = values.shape
    check(m == mask.sum() and np.isfinite(values).all(), "Incomplete maps")
    norm = np.linalg.norm(values, axis=0)
    check(
        np.all(norm > 0) and np.all(np.ptp(values, axis=0) > 0), "Degenerate contrast"
    )
    x = np.ascontiguousarray(values / norm)
    signs = flips(n, limit=5000, seed=81236)
    score = enhancer(mask)

    def block(start):
        stats = studentize(signs[start : start + 8] @ x, n)
        maxima = []
        for i, row in enumerate(stats):
            enhanced = score(row)
            if i + start == 0:
                observed[:] = row, enhanced
            maxima.append(enhanced.max())
        return maxima

    observed = np.empty((2, m))
    with ThreadPoolExecutor(workers) as pool:
        null = np.concatenate(list(pool.map(block, range(0, len(signs), 8))))
    t, tfce = observed
    check(len(null) == len(signs) and null[0] == tfce.max(), "Missing identity")
    p = corrected(tfce, null)
    return t, tfce, p, null


def peaks(mask, affine, t, tfce, p, effect):
    """Report one peak for every surviving same-sign component, in RAS mm."""
    ijk = np.argwhere(mask)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    rows = []
    for sign in (1, -1):
        keep = np.zeros_like(mask)
        keep[mask] = (sign * t > 0) & (p <= 0.05)
        labels, count = ndimage.label(keep, np.ones((3, 3, 3)))
        labels = labels[mask]
        for k in range(1, count + 1):
            idx = np.flatnonzero(labels == k)
            order = np.lexsort((*xyz[idx].T[::-1], -np.abs(t[idx]), -tfce[idx]))
            j = idx[order[0]]
            rows.append(
                dict(
                    sign="positive" if sign == 1 else "negative",
                    voxels=len(idx),
                    x=xyz[j, 0],
                    y=xyz[j, 1],
                    z=xyz[j, 2],
                    mean=effect[j],
                    t=t[j],
                    tfce=tfce[j],
                    p_fwe=p[j],
                )
            )
    return sorted(rows, key=lambda r: (-r["tfce"], r["x"], r["y"], r["z"]))
