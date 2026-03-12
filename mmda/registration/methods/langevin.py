import numpy as np
import time

from collections import defaultdict
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn.functional as F

import clipperpy

from mmda.utils.object import Object
from mmda.utils.registration_utils import DistReg
from mmda.registration import Registration, RegistrationResult
from mmda.point_cloud import PointCloud
from mmda.utils.registration_utils import compute_relative_transform
from mmda.point_cloud.point_cloud import rm_featureless


class LangevinDynamics():
    def __init__(self, M, C, d, dim, device='cpu'):
        self.device = device
        self.M = torch.from_numpy(M).float().to(device)
        self.C = torch.from_numpy(C).float().to(device)
        self.d = d
        assert d >= dim, "d must be greater than or equal to dim"
        self.Md = self.M - d * self.C
        self.dim = dim

    def grad_particles(self, X):
        """
        X: shape (n, d) where each row is a particle x_i
        M: shape (d, d)
        
        Returns:
        grad: shape (n, d), where row i is grad(x_i).
        """
        return 2.0 * (X @ self.Md) 

    def updateParticles(self, u, stepsize, n_iter, adagrad=False, alpha = 0.9, debug=False):
        u = self.update(theta=u, n_iter=n_iter, stepsize=stepsize, adagrad=adagrad, alpha=alpha, debug=debug)
        return u
    
    @torch.no_grad()
    def update(self, theta, n_iter = 1000, stepsize = 1e-3, alpha = 0.9, adagrad=False, debug=False):
        fudge_factor = 1e-6
        historical_grad = 0
        for iter in range(n_iter):
            logpgrad = self.grad_particles(theta)
            
            direct = 1 / 2 * logpgrad + torch.randn_like(theta) * np.sqrt(stepsize)
            
            if adagrad:
                # adagrad 
                if iter == 0:
                    historical_grad = historical_grad + direct ** 2
                else:
                    historical_grad = alpha * historical_grad + (1 - alpha) * (direct ** 2)
                adj_grad = torch.divide(direct, fudge_factor + torch.sqrt(historical_grad))
                theta = theta + stepsize * adj_grad
            else:
                theta = theta + stepsize * direct

            ######### -------------------- Projection -------------------- #########
            theta = torch.clamp(theta, min=0.0)
            norm = torch.norm(theta, dim=1, keepdim=True).clamp(min=1e-6)
            theta = theta / norm
            ######### --------------------             -------------------- #########

        return theta

class LDRegistration(Registration):
    def __init__(self, 
                 n_particles,
                 n_iter,
                 step_size,
                 alpha=0.9,
                 adagrad=True, 
                 device='cuda',
                 sigma=0.4,
                 epsilon=0.6,
                 mindist=0.2,
                 feature_dim=0,
                 cos_min=0.0,
                 cos_max=1.0,
                 knn=1,
                 max_init_associations=5000,
                 normalize_features=True,
                 method='dist_reg'):
        
        super().__init__()

        self.n_particles = n_particles
        self.n_iter = n_iter
        self.step_size = step_size
        self.alpha = alpha
        self.adagrad = adagrad
        self.device = device

        self.knn = knn
        self.normalize_features = normalize_features
        self.max_init_associations = max_init_associations

        if method == 'dist_reg':
            self.clipper_setup = DistReg(sigma, epsilon)
        elif method == 'lidar':
            iparams = clipperpy.invariants.ROMANParams()
            iparams.point_dim = 3
            iparams.ratio_feature_dim = 0
            iparams.cos_feature_dim = feature_dim
            iparams.sigma = sigma
            iparams.epsilon = epsilon
            iparams.mindist = mindist
            iparams.distance_weight = 1.0
            iparams.ratio_weight = 1.0
            iparams.cosine_weight = 1.0
            iparams.cosine_min = cos_min
            iparams.cosine_max = cos_max
            self.clipper_setup = self._setup_clipper(iparams)
        
        self.method = method
        print("Set up Langevin with parameters: ")
        print(f"n_particles: {n_particles}, n_iter: {n_iter}, step_size: {step_size}, adagrad: {adagrad}, alpha: {alpha}")
    def _setup_clipper(self, iparams):
        invariant = clipperpy.invariants.ROMAN(iparams)
        params = clipperpy.Params()
        clipper = clipperpy.CLIPPERPairwiseAndSingle(invariant, params)
        return clipper
    
    def _knn(self, query, reference):
        """
        Find the k nearest neighbors of each point in query in reference
        query: np.array of shape (n, d)
        reference: np.array of shape (m, d)
        """
        nbrs = NearestNeighbors(n_neighbors=self.knn, algorithm='kd_tree').fit(reference)
        _, indices = nbrs.kneighbors(query) # dimensions: (n, k)
        return indices
    
    def _clipper_score(self, pcd_s: PointCloud, pcd_t: PointCloud):
        if self.normalize_features:
            pcd1_features = pcd_s.normalized_features
            pcd2_features = pcd_t.normalized_features
        else:
            pcd1_features = pcd_s.fpfh_features
            pcd2_features = pcd_t.fpfh_features

        pcd1_indices = self._knn(pcd1_features.T, pcd2_features.T)
        pcd2_indices = self._knn(pcd2_features.T, pcd1_features.T)
        pairs_set = set()
        for i, idx in enumerate(pcd1_indices):
            for j in idx:
                pairs_set.add((i, j))
        for j, idx in enumerate(pcd2_indices):
            for i in idx:
                pairs_set.add((i, j))
        
        A_put = np.array(list(pairs_set)).astype(np.int32)
                
        if A_put.shape[0] > self.max_init_associations:
            rand_indices = np.random.choice(A_put.shape[0], self.max_init_associations, replace=False)
            A_put = A_put[rand_indices, :]
        
        points1 = pcd_s.points.T # shape (3, n1)
        points2 = pcd_t.points.T # shape (3, n2)
        
        if pcd1_features.shape[-1] > 0:
            points1 = np.concatenate((points1, pcd1_features), axis=0)
            points2 = np.concatenate((points2, pcd2_features), axis=0)
        
        self.clipper_setup.score_pairwise_and_single_consistency(points1, points2, A_put)
        return A_put
    
    def register(self, source: PointCloud, target: PointCloud) -> RegistrationResult:
        if self.method == 'dist_reg':
            source_object_list = [Object(source.points[i]) for i in range(len(source.points))]
            target_object_list = [Object(target.points[i]) for i in range(len(target.points))]
            M, A_put = self.clipper_setup.get_affinity_matrix_and_Aall(source_object_list, target_object_list)
        elif self.method == 'lidar':
            A_put = self._clipper_score(source, target)
            M = self.clipper_setup.get_affinity_matrix()
        else:
            raise ValueError(f"Unknown method: {self.method}")
        C = (M == 0).astype(int)
        return self.register_MCA(source, target, M, C, A_put)

        
    def register_MCA(self, source: PointCloud, target: PointCloud,
            M: np.ndarray, C: np.ndarray, A_put: np.ndarray) -> RegistrationResult:
        
        ### Overwrite
        C = (M == 0).astype(int)
        dim = M.shape[0]
        ld_solver = LangevinDynamics(M, C, dim, dim, device=self.device)
        u = torch.rand(self.n_particles, dim).to(self.device)
        u = ld_solver.updateParticles(u, stepsize=self.step_size, n_iter=self.n_iter, 
                                      adagrad=self.adagrad, alpha=self.alpha, debug=False)

        ### Postprocess the particles
        Md_u = u @ ld_solver.Md                                # (n_particles, n)
        omega_hat = torch.round((Md_u * u).sum(dim=1))         # (n_particles,)
        omega_hat = omega_hat.clamp(min=0, max=u.size(1)).to(torch.long)
        _, sorted_idx = torch.sort(u, dim=1, descending=True)  # (n_particles, n)
        associations = []
        if isinstance(A_put, torch.Tensor):
            A_cpu = A_put.detach().cpu().numpy()
        else:
            A_cpu = np.asarray(A_put)  # works for lists or numpy

        sorted_idx_cpu = sorted_idx.cpu().numpy()

        for i in range(u.size(0)):
            k = int(omega_hat[i].item())
            if k == 0:
                associations.append(tuple())
                continue
            sel = sorted_idx_cpu[i, :k]
            ass = tuple(map(tuple, A_cpu[sel]))
            associations.append(ass)
        
        ### Merge duplicate
        results = {}
        for i in range(len(associations)):
            if tuple(associations[i]) in results:
                results[tuple(associations[i])] += 1
            else:
                results[tuple(associations[i])] = 1

        merged_dict = defaultdict(int)
        for key, value in results.items():
            normalized_key = tuple(sorted(key))
            merged_dict[normalized_key] += value 

        merged_dict = dict(merged_dict)    
        sorted_values = sorted(merged_dict.items(), key=lambda item: item[1])
        ###

        ### Get relative transformations
        relative_transformations = []
        associations_all = []
        sorted_values_list = list(sorted_values)
        for i in range(len(sorted_values_list)):
            associations = sorted_values_list[i][0]
            if len(associations) < 3:
                continue
            association_pairs = []
            for j in range(len(associations)):
                association_pairs.append(np.asarray([np.asarray([source.points[associations[j][0], 0], source.points[associations[j][0], 1], source.points[associations[j][0], 2]]),
                                        np.asarray([target.points[associations[j][1], 0], target.points[associations[j][1], 1], target.points[associations[j][1], 2]])]))
            association_pairs = np.asarray(association_pairs)
            T = compute_relative_transform(association_pairs)
            relative_transformations.append(T)
            associations_all.append(list(associations))

        return RegistrationResult(
            associations=associations_all,
            transformations=np.asarray(relative_transformations),
            rmse=None,
            runtime=None,
            iterations=self.n_iter
        )