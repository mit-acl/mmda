import numpy as np


from mmda.utils.object import Object
from mmda.utils.registration_utils import DistReg

from mmda.point_cloud.point_cloud import PointCloud
from mmda.utils.registration_utils import compute_relative_transform
from mmda.registration import Registration, RegistrationResult


class MaximalCliqueRegistrationDistribution(Registration):

    def __init__(self, sigma, epsilon, threshold):
        super().__init__()
        self.threshold = threshold
        self.clipper = DistReg(sigma=sigma, epsilon=epsilon)
    
    def iter_cliques_networkx(self, M: np.ndarray, threshold: float = 0.0):
        import networkx as nx

        n = int(M.shape[0])
        assert M.shape[0] == M.shape[1], "M must be square."
        if n == 0:
            return []

        print(f"Running BK with threshold {threshold}")

        G = nx.Graph()
        for i in range(n):
            for j in range(i + 1, n):
                if M[i, j] >= threshold:
                    G.add_edge(i, j)

        yield from nx.find_cliques(G)
    
    def register(
        self,
        source: PointCloud,
        target: PointCloud,
    ) -> RegistrationResult:
        source_object_list = [Object(source.points[i]) for i in range(len(source.points))]
        target_object_list = [Object(target.points[i]) for i in range(len(target.points))]
        M, A_put = self.clipper.get_affinity_matrix_and_Aall(source_object_list, target_object_list)

        return self.register_MA(source, target, M, A_put)

    def register_MA(
        self,
        source: PointCloud,
        target: PointCloud,
        M: np.ndarray,
        A_put: np.ndarray,
    ) -> RegistrationResult:

        all_associations = []
        relative_transformations = []
        transformations_weights = []

        for clique in self.iter_cliques_networkx(M, threshold=self.threshold):
            size = len(clique)

            if size < 3: continue

            u = np.zeros(M.shape[0])
            for v in clique:
                u[v] = 1.0

            associations = []
            for idx in np.argwhere(u > 0):
                associations.append(A_put[idx])

            association_pairs = np.asarray([
                source.points[[ass[0][0] for ass in associations], :],
                target.points[[ass[0][1] for ass in associations], :]
            ]).transpose(1, 0, 2) # (2, N, 3) -> (N, 2, 3)

            T = compute_relative_transform(association_pairs)

            relative_transformations.append(T)
            transformations_weights.append(size)
            # all_associations.append(associations)

        transformations_weights = np.asarray(transformations_weights)
        # transformations_weights = np.exp(transformations_weights)

        maximal_clique_dist = RegistrationResult(
            associations=all_associations,
            transformations=relative_transformations,
            weights=transformations_weights,
            rmse=None,
            runtime=None,
            iterations=0
        )

        return maximal_clique_dist
