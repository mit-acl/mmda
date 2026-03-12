from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pickle
from typing import Optional, List
from functools import cached_property

import clipperpy

from mmda.point_cloud.point_cloud import PointCloud
from mmda.utils.registration_utils import xyz_rpy_to_transform, transform_to_xyz_rpy

@dataclass
class RegistrationResult:
    """Container for registration outputs."""
    associations: List[List[tuple]]      # Nx2 array of point correspondences
    transformations: List[np.ndarray]   # 4x4 homogeneous transform
    weights: List[float] = None                # Weights for each transformation
    rmse: List[float] = None                         # Root Mean Square Error of alignment
    losses: List[float] = None                       # Loss values (if applicable)
    runtime: float = None                     # Runtime in seconds
    iterations: Optional[int] = None    # Number of iterations (if applicable)]

    # TODO: should we make this a frozen dataclass? If so we can use cached property
    @property
    def xyzrpy(self):
        if len(self.transformations) == 0:
            return np.empty((0, 6))
        return transform_to_xyz_rpy(np.array(self.transformations))

    def _convert_associations(self):
        if self.associations is None:
            return None

        converted = []
        for group in self.associations:
            new_group = []
            for item in group:
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    new_group.append((int(item[0]), int(item[1])))
                elif hasattr(item, "__getitem__") and len(item) == 2:
                    new_group.append((int(item[0]), int(item[1])))
                else:
                    raise TypeError(f"Unsupported association type: {type(item)} -> {item}")
            converted.append(new_group)
        return converted
    
    def to_pickle(self, filepath: str):
        safe_copy = RegistrationResult(
            associations=self._convert_associations(),
            transformations=[np.array(t) for t in self.transformations],
            weights=list(self.weights) if self.weights is not None else None,
            rmse=list(self.rmse) if self.rmse is not None else None,
            losses=list(self.losses) if self.losses is not None else None,
            runtime=self.runtime,
            iterations=self.iterations
        )

        with open(filepath, "wb") as f:
            pickle.dump(safe_copy, f)

    @classmethod
    def from_pickle(cls, filepath: str):
        with open(filepath, "rb") as f:
            return pickle.load(f)
        


class Registration(ABC):
    """
    Abstract base class for point cloud registration methods.
    Inherit from this class and implement the `register` method.
    """

    @abstractmethod
    def register(
        self,
        source: PointCloud,
        target: PointCloud,
    ) -> RegistrationResult:
        """
        Aligns source point cloud to target point cloud. Transformation is T^target_source
        """
        pass

    def register_MCA(self, source: PointCloud, target: PointCloud,
        M: np.ndarray, C: np.ndarray, A_put: np.ndarray
    ) -> RegistrationResult:
        """
        Aligns source point cloud to target point cloud using provided affinity and constraint matrices.
        Transformation is T^target_source
        """
        raise NotImplementedError

    def _setup_clipper(self):
        raise NotImplementedError

    def _pcd_to_clipper_array(self, pcd: PointCloud):
        return pcd.get_points().T

    def _clipper_score_all_to_all(self, clipper, source: PointCloud, target: PointCloud):
        A_init = clipperpy.utils.create_all_to_all(len(source), len(target))

        source_cl = self._pcd_to_clipper_array(source)
        target_cl = self._pcd_to_clipper_array(target)

        clipper.score_pairwise_and_single_consistency(source_cl, target_cl, A_init)
        return clipper, A_init
    
    def get_MCA(self, source: PointCloud, target: PointCloud):
        clipper = self._setup_clipper()
        clipper, A_init = self._clipper_score_all_to_all(clipper, source, target)
        M = clipper.get_affinity_matrix()
        C = clipper.get_constraint_matrix()
        return M, C, A_init