import unittest

import numpy as np

from endpoint_bounds import constrain_endpoints


class EndpointBoundsTests(unittest.TestCase):
    def test_snap_only_second_endpoint_and_only_close_to_edge(self):
        points = np.array([[.01, .01, .51, .96], [.1, .2, .5, .94]])
        sizes = np.array([[800, 600], [800, 600]])
        result = constrain_endpoints(points, sizes, .05)
        np.testing.assert_allclose(result[0], [.01, .01, .51, 1])
        np.testing.assert_allclose(result[1], points[1])
        self.assertEqual(points[0, 3], .96)

    def test_choose_nearest_edge_in_pixels_on_wide_image(self):
        points = np.array([[-.02, 1.2, .02, .97]])
        result = constrain_endpoints(points, np.array([[1000, 400]]), .05)
        np.testing.assert_allclose(result[0], [0, 1, .02, 1])
