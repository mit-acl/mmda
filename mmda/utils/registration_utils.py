import numpy as np
from scipy.spatial.transform import Rotation as Rot
from typing import List

import clipperpy

from mmda.utils.object import Object
from mmda.utils.object_registration import ObjectRegistration

class DistReg(ObjectRegistration):
    
    def __init__(self, sigma, epsilon, mindist=0.0, dim=3):
        super().__init__(dim)
        self.sigma = sigma
        self.epsilon = epsilon
        self.mindist = mindist
    
    def register(self, map1: List[Object], map2: List[Object]):
        if len(map1) == 0 or len(map2) == 0:
            return np.array([[]])
        clipper = self._setup_clipper()
        clipper, A_init = self._clipper_score_all_to_all(clipper, map1, map2) # all to all associations
        clipper.solve()
        Ain = clipper.get_selected_associations()

        associated_centroids = []
        for corr in Ain:
            centroid_1 = map1[corr[0]].center
            centroid_2 = map2[corr[1]].center
            associated_centroids.append(np.asarray([centroid_1[0], centroid_1[1], centroid_1[2], centroid_2[0], centroid_2[1], centroid_2[2]]))
        return Ain, np.asarray(associated_centroids).squeeze(axis=-1)
    
    
    def _setup_clipper(self):
        iparams = clipperpy.invariants.EuclideanDistanceParams()
        iparams.sigma = self.sigma
        iparams.epsilon = self.epsilon
        iparams.mindist = self.mindist
        
        invariant = clipperpy.invariants.EuclideanDistance(iparams)
        params = clipperpy.Params()
        clipper = clipperpy.CLIPPER(invariant, params)
        return clipper
    
    def _object_to_clipper_list(self, object: Object):
        return object.center.reshape(-1)[:self.dim].tolist()
    

    def get_affinity_matrix_and_Aall(self, map1: List[Object], map2: List[Object]):
        if len(map1) == 0 or len(map2) == 0:
            return np.array([[]]), []
        clipper = self._setup_clipper()
        clipper, A_init = self._clipper_score_all_to_all(clipper, map1, map2) # not all to all associations

        return clipper.get_affinity_matrix(), A_init


def xyz_rpy_to_transform(xyzrpy, degrees=False):
    """
    Converts a Nx6 array of xyzrpy to a list of 4x4 transformation matrices.

    Args:
        xyzrpy (np.ndarray, shape=(n,6)): Poses
        degrees (bool, optional): Whether in degrees. Defaults to False.
    """
    assert xyzrpy.ndim == 2 and xyzrpy.shape[1] == 6, "Input must be (N, 6)"
    T = np.array([np.eye(4) for _ in range(xyzrpy.shape[0])])
    rpy = xyzrpy[:,3:]
    ypr = rpy[:,[2,1,0]]
    T[:,:3,:3] = Rot.from_euler('ZYX', ypr, degrees=degrees).as_matrix()
    T[:, :3,3] = xyzrpy[:,:3]
    return T

def transform_to_xyz_rpy(T, degrees=False):
    """
    Converts a list of 4x4 transformation matrices to a Nx6 array of xyzrpy.

    Args:
        T (np.ndarray, shape=(n,4,4)): Transformation matrices.
        degrees (bool, optional): Whether to return angles in degrees. Defaults to False.
    """
    assert T.ndim == 3 and T.shape[1:] == (4, 4), "Input must be (N, 4, 4)"
    n = T.shape[0]
    xyz = T[:,:3,3]
    rpy = Rot.from_matrix(T[:,:3,:3]).as_euler('XYZ', degrees=degrees)
    return np.hstack((xyz, rpy.reshape(n, 3)))


def compute_relative_transform(pairs):
    assert pairs.shape[1:] == (2, 3), "Input must be (N, 2, 3)"

    src = pairs[:, 0, :]  # (N, 3) source points
    dst = pairs[:, 1, :]  # (N, 3) target points

    # Compute centroids
    centroid_src = np.mean(src, axis=0)
    centroid_dst = np.mean(dst, axis=0)

    # Center the points
    src_centered = src - centroid_src
    dst_centered = dst - centroid_dst

    # Compute covariance matrix
    H = src_centered.T @ dst_centered

    # SVD
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure right-handed coordinate system (det(R)=1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Translation
    t = centroid_dst - R @ centroid_src

    # Homogeneous transformation
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def BronKerbosch(R, P, X, graph, cliques):
    """
    See https://en.wikipedia.org/wiki/Bron%E2%80%93Kerbosch_algorithm#With_pivoting
    """
    if not P and not X:
        cliques.append(R)
        return
    u = next(iter(P.union(X)))
    for v in P - graph[u]:
        BronKerbosch(R.union({v}), P.intersection(graph[v]), X.intersection(graph[v]), graph, cliques)
        P.remove(v)
        X.add(v)


def find_maximal_cliques(graph):
    """
    graph: dict {node: set(neighbors)}
    returns: list of sets, each set is a maximal clique
    """
    cliques = []
    BronKerbosch(set(), set(graph.keys()), set(), graph, cliques)
    return cliques


