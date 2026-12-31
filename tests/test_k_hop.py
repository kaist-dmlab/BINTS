"""CPU-only regression and reachability oracle for BINTS."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from data_loader import k_hop_matrix, load_datasets


class KHopTests(unittest.TestCase):
    def test_three_paths_do_not_erase_two_hop_connection(self):
        graph = np.eye(5, dtype=np.float32)
        for i in (1, 2, 3):
            graph[0, i] = graph[i, 0] = graph[i, 4] = graph[4, i] = 1
        self.assertEqual(k_hop_matrix(graph, 2)[0, 4], 1)

    def test_random_graphs_match_independent_floyd_warshall_oracle(self):
        rng = np.random.default_rng(187)
        checks = 0
        for directed in (False, True):
            for _ in range(100):
                graph = (rng.random((8, 8)) < .35).astype(np.float32)
                if not directed:
                    graph = np.maximum(graph, graph.T)
                np.fill_diagonal(graph, 1)
                distances = np.where(graph > 0, 1, 100)
                np.fill_diagonal(distances, 0)
                for k in range(len(graph)):
                    distances = np.minimum(distances, distances[:, k, None] + distances[None, k, :])
                for hops in (0, 1, 2, 3, 5):
                    np.testing.assert_array_equal(k_hop_matrix(graph, hops), distances <= hops)
                    checks += graph.size
        self.assertEqual(checks, 64000)

    def test_native_loader_decay_uses_shortest_original_path(self):
        # Path 0->1->2->3->4: a 4-hop edge must not become reachable
        # in 3 hops simply because the 2-hop pass created a shortcut.
        n = 6
        graph = np.eye(n, dtype=np.float32)
        for i in range(4):
            graph[i, i + 1] = graph[i + 1, i] = 1
        graph[0, 1] = .75  # preserve existing weighted edge
        graph_before = graph.copy()

        def listdir(path):
            return ["01.npy", "02.npy"]

        def load(path):
            if "adj_matrix" in path:
                return graph
            if "od_npy_dataset" in path:
                return np.zeros((n, n, 1), dtype=np.float32)
            return np.zeros((n, 1, 1), dtype=np.float32)

        with patch("data_loader.os.listdir", side_effect=listdir), \
                patch("data_loader.os.path.isdir", return_value=True), \
                patch("data_loader.os.path.isfile", return_value=True), \
                patch("data_loader.np.load", side_effect=load):
            _, _, _, augmented = load_datasets("nyc", khop=3)
        self.assertEqual(float(augmented[0, 1]), .75)
        self.assertAlmostEqual(float(augmented[0, 2]), np.exp(-1), places=6)
        self.assertAlmostEqual(float(augmented[0, 3]), np.exp(-2), places=6)
        self.assertEqual(float(augmented[0, 4]), 0)
        self.assertEqual(float(augmented[0, 5]), 0)
        np.testing.assert_array_equal(graph, graph_before)
        np.testing.assert_array_equal(augmented.diag(), np.ones(n))


if __name__ == "__main__":
    unittest.main()
