import numpy as np
import math
import time
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors

import clipperpy

from mmda.utils.registration_utils import DistReg
from mmda.utils.object import Object
from mmda.registration import Registration, RegistrationResult
from mmda.point_cloud import PointCloud
from mmda.utils.registration_utils import compute_relative_transform


@contextmanager
def timing(debug, storage):
    if debug:
        start = time.time()
        yield
        end = time.time()
        storage.append(end - start)
    else:
        yield

class SVGD():

    def __init__(self, M, C, d, dim, device='cpu'):
        self.device = device
        self.M = torch.from_numpy(M).float().to(device)
        self.C = torch.from_numpy(C).float().to(device)
        self.d = d
        self.Md = self.M - d * self.C
        self.dim = dim

    def log_prob_particles(self, X):
        return torch.diagonal(X @ self.Md @ X.T)

    def grad_particles(self, X):
        """
        X: shape (n, d) where each row is a particle x_i
        M: shape (d, d)
        
        Returns:
        grad: shape (n, d), where row i is grad(x_i).
        """
        return 2.0 * (X @ self.Md) 

    def rbf_kernel(self, theta, sigma):
        """
        Compute RBF kernel matrix and its gradient.
        Args:
            theta: Tensor of shape (n_particles, dim)
            sigma: Bandwidth parameter (use median trick if sigma < 0)
        Returns:
            Kxy: (n, n) kernel matrix
            dxkxy: (n, d) gradient of kernel w.r.t. particles
        """
        ### Avoid taking the square root
        x2 = (theta * theta).sum(dim=1, keepdim=True)   # shape (n, 1)
        pairwise_dists = x2 - 2.0 * theta @ theta.T                 # shape (n, n)
        pairwise_dists += x2.T  

        ### 
        if sigma < 0:
            # Get upper triangle without diagonal to avoid zeros
            dists = pairwise_dists[~torch.eye(dists.shape[0], dtype=bool, device=dists.device)]
            median = torch.median(dists)
            sigma = torch.sqrt(0.5 * median + 1e-6)

        Kxy = torch.exp( - pairwise_dists / (2 * sigma**2) )  # RBF kernel

        dxkxy = -torch.matmul(Kxy, theta)
        dxkxy += theta * torch.sum(Kxy, dim=1, keepdim=True)
        dxkxy /= (sigma**2)

        return Kxy, dxkxy
    

    def updateParticles(self, u, delta_d, stepsize, n_iter, sigma=0.1, adagrad=False, alpha = 0.9, debug=False):
        while self.d <= self.dim:
            u = self.update(theta=u, n_iter=n_iter, stepsize=stepsize, bandwidth=sigma, adagrad=adagrad, alpha=alpha, debug=debug)
            self.d += delta_d
            self.Md = self.M - self.d * self.C
        return u
    
    @torch.no_grad()
    def update(self, theta, n_iter: int, stepsize=1e-3, bandwidth=-1, adagrad=False, alpha = 0.9, debug=False):
        """
        Run SVGD updates.
        Args:
            x0: Initial particles (torch.Tensor) of shape (n, d)
            lnprob: Function that returns gradients of log-probability wrt x
            n_iter: Number of SVGD iterations
            stepsize: Learning rate
            bandwidth: Kernel bandwidth (-1 to use median trick)
            alpha: Momentum term
            debug: Whether to print debug info
        Returns:
            Updated particles (torch.Tensor)
        """
        n_particles, _ = theta.shape

        timings_lnprob = []
        timings_kernel = []
        timings_grad = []
        timing_post_process = []
        
        if adagrad: # adagrad with momentum
            fudge_factor = 1e-6
            historical_grad = None

        for iter in range(n_iter):
            # if debug and (iter + 1) % 1000 == 0:
            #     print(f"Iter {iter + 1}")

            # Compute gradient of log-probability
            with timing(debug, timings_lnprob):
                lnpgrad = self.grad_particles(theta)

            # Kernel and its gradient
            with timing(debug, timings_kernel):
                kxy, dxkxy = self.rbf_kernel(theta, sigma=bandwidth)
            
            with timing(debug, timings_grad):
                grad_theta = (torch.matmul(kxy, lnpgrad) + dxkxy) / n_particles
            
            if not adagrad:
                theta = theta + stepsize * grad_theta
            else:
                if iter == 0:
                    historical_grad = grad_theta.pow(2)
                else:
                    # historical_grad = alpha * historical_grad + (1 - alpha) * grad_theta ** 2
                    historical_grad.mul_(alpha).addcmul_(grad_theta, grad_theta, value=(1 - alpha))

                adj_grad = grad_theta / (fudge_factor + torch.sqrt(historical_grad))
                # inv_std = torch.rsqrt(historical_grad + fudge_factor)

                # Gradient step
                theta = theta + stepsize * adj_grad
                # theta.addcmul_(grad_theta, inv_std, value=stepsize)

            # CLIPPER Projection
            with timing(debug, timing_post_process):
                theta = torch.clamp(theta, min=0.0)
                norm = torch.norm(theta, dim=1, keepdim=True).clamp(min=1e-6)
                theta = theta / norm

        if debug:
            print("Timings (lnprob): ", " Sum: ", sum(timings_lnprob), " Avegrage: ", sum(timings_lnprob) / len(timings_lnprob))
            print("Timings (kernel): ", " Sum: ", sum(timings_kernel), " Avegrage: ", sum(timings_kernel) / len(timings_kernel))
            print("Timings (grad): ", " Sum: ", sum(timings_grad), " Avegrage: ", sum(timings_grad) / len(timings_grad))
            print("Timings (post_process): ", " Sum: ", sum(timing_post_process), " Avegrage: ", sum(timing_post_process) / len(timing_post_process))
        return theta

class SVGDRegistration(Registration):
    def __init__(self, 
                 n_particles,
                 n_iter,
                 step_size,
                 alpha=0.9,
                 adagrad=True,
                 kernel_sigma=0.01,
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
        self.kernel_sigma = kernel_sigma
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
        
        print("Set up SVGD CLIPPER with parameters: ")
        print("Number of particles: ", n_particles)
        print("Number of iterations: ", n_iter)
        print("Step size: ", step_size)
        print("Alpha (momentum): ", alpha)
        print("Adagrad: ", adagrad)
        print("Kernel sigma: ", kernel_sigma)
        print("Device: ", device)
        print("KNN: ", knn)
        print("Max initial associations: ", max_init_associations)
        print("Normalize features: ", normalize_features)
        print("Method: ", method)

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
            # feature_diff shape feature_len x num_assoc
            feature_diff = pcd1_features[:,A_put[:,0]] - pcd2_features[:,A_put[:,1]]
            # 1 x num_assoc
            feature_dist = np.linalg.norm(feature_diff, axis=0).reshape(-1)
            # select max_associations with closest feature distances
            A_put = A_put[np.argpartition(feature_dist, self.max_init_associations)[:self.max_init_associations], :]
        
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

        # print("Number of initial associations: ", A_put.shape[0])
        C = (M == 0).astype(int)
        return self.register_MCA(source, target, M, C, A_put)
    
    def register_MCA(self, source: PointCloud, target: PointCloud, 
                     M: np.ndarray, C: np.ndarray, A_put: np.ndarray) -> RegistrationResult:
        C = (M == 0).astype(int)
        dim = M.shape[0]
        ######################### Initialize delta d #########################
        eigenvalues, _ = np.linalg.eigh(M)
        max_index = np.argmax(eigenvalues)
        max_eigenvalue = eigenvalues[max_index]
        # print("Maximum Eigenvalue:", max_eigenvalue)
        self.delta_d = max_eigenvalue
        ######################################################################
        svgd_solver = SVGD(M, C, 0.0, dim, device=self.device)
        u = torch.rand(self.n_particles, dim).to(self.device)
        u = svgd_solver.updateParticles(u, delta_d=self.delta_d, stepsize=self.step_size, 
                                        n_iter=self.n_iter, sigma=self.kernel_sigma, 
                                        adagrad=self.adagrad, alpha=self.alpha, debug=False)

        ### Postprocess the particles
        Md_u = u @ svgd_solver.Md                                # (n_particles, n)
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
        ###
        
        return RegistrationResult(
            associations=associations_all,
            transformations=np.asarray(relative_transformations),
            rmse=None,
            runtime=None,
            iterations=self.n_iter
        )