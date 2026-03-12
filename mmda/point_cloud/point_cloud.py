import numpy as np
import open3d as o3d

class PointCloud:
    def __init__(self, points, segments=None, colors=None,
                 fpfh_features=None, ratio_features=None, cosine_features=None):
        """
        Initialize a PointCloud object.

        Args:
            points (np.ndarray, shape=(n,3)): 3D coordinates of points
            ratio_features (np.ndarray, shape=(n, r)): ratio features
            cosine_features (np.ndarray, shape=(n, c)): cosine features
        """
        self.points = np.array(points)
        if ratio_features is None:
            ratio_features = []        
        if cosine_features is None:
            cosine_features = []
        self.ratio_features = np.array(ratio_features)
        self.cosine_features = np.array(cosine_features)
        
        self.fpfh_features = fpfh_features
        self.segments = segments
        self.colors = colors

    def __len__(self):
        return len(self.points)

    @classmethod
    def from_ply(cls, file_path):
        """Load point cloud from a PLY file."""
        pcd = o3d.io.read_point_cloud(file_path)
        points = np.asarray(pcd.points)
        return cls(points)
    
    @property
    def normalized_features(self):
        assert self.fpfh_features is not None, "FPFH features are not set."
        feature_norm = np.linalg.norm(self.fpfh_features.data, axis=0, keepdims=True)
        if np.any(feature_norm == 0):
            raise ValueError("Feature normalization failed due to zero norm. " + 
                             "Call `rm_featureless()` to remove points without features first.")
        return self.fpfh_features.data / feature_norm

    def translate(self, translation_vector):
        """Translate the point cloud by a given vector."""
        self.points += np.array(translation_vector)

    def rotate(self, rotation_matrix):
        """Rotate the point cloud using a rotation matrix."""
        self.points = np.dot(rotation_matrix, self.points.T).T

    def transform(self, T):
        """Apply both translation and rotation to the point cloud."""
        assert T.shape == (4, 4), "Transformation matrix must be 4x4"
        translation_vector = T[:3, 3]
        rotation_matrix = T[:3, :3]
        self.rotate(rotation_matrix)
        self.translate(translation_vector)

    def copy_and_transform(self, T):
        """Create a copy of the point cloud and apply a transformation."""
        copy = PointCloud(self.points.copy(),
                          self.ratio_features.copy(),
                          self.cosine_features.copy())
        copy.transform(T)
        return copy

    def scale(self, scaling_factor):
        """Scale the point cloud by a given factor."""
        self.points *= scaling_factor

    def get_points(self):
        """Return the points in the point cloud."""
        return self.points
    
    def get_ratio_features(self):
        """Return the ratio features of the point cloud."""
        return self.ratio_features
    
    def get_cosine_features(self):
        """Return the cosine features of the point cloud."""
        return self.cosine_features
    
    def to_o3d(self):
        """Convert to Open3D point cloud format."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)
        return pcd

def downsampled_point_cloud(pcd: PointCloud, voxel_size: float):
    """
    Downsample the point cloud using a voxel grid filter.
    
    Args:
        voxel_size (float): Size of the voxel grid for downsampling.
    """
    pcd_down = (pcd.to_o3d()).voxel_down_sample(voxel_size)
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return PointCloud(points=np.asarray(pcd_down.points), fpfh_features=pcd_fpfh.data)

def rm_featureless(pcd: PointCloud):
    """
    Remove points from the point cloud that do not have features.
    """    
    feature_norm = np.linalg.norm(pcd.fpfh_features, axis=0)
    non_zero_idx = np.where(feature_norm != 0.0)[0]
    if len(non_zero_idx) == len(pcd.points):
        return
    
    # Remove points with zero features
    pcd.points = np.asarray(pcd.points)[non_zero_idx]

    # Remove corresponding features
    pcd.fpfh_features = pcd.fpfh_features[:, non_zero_idx]

    return
