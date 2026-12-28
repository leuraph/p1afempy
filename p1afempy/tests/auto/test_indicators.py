import unittest
from p1afempy import mesh, solvers, indicators
import p1afempy.refinement as refinement
import p1afempy.io_helpers as io_helpers
from pathlib import Path
import numpy as np
import example_setup


class IndicatorTest(unittest.TestCase):

    def test_compute_eta_z_affine(self) -> None:
        coordinates, elements, _ = mesh.get_unit_square_mesh(3, 2)
        x = 2. * coordinates[:, 0] - 3. * coordinates[:, 1] + 1.

        eta_z = indicators.compute_eta_z(x, coordinates, elements)

        # The gradient is constant, so recovery must reproduce it exactly.
        np.testing.assert_allclose(eta_z, np.zeros(len(elements)), atol=1e-28)

    def test_compute_eta_z_unequal_areas(self) -> None:
        coordinates = np.array([[0, 0], [1, 0], [2, 1], [0, 1]],
                               dtype=np.uint32)
        elements = np.array([[1, 2, 0], [2, 3, 0]], dtype=np.uint64)
        x = np.array([0., 1., 0., 0.])

        eta_z = indicators.compute_eta_z(x, coordinates, elements)

        # The gradients are (1, -2) and (0, 0). Areas 1/2 and 1 give the
        # shared vertices the recovered gradient (1, -2)/3. The integral
        # of (phi_0 + phi_2)^2 on each triangle is half its area.
        np.testing.assert_allclose(eta_z, [5 / 9, 5 / 18])

    def test_compute_eta_z_interior_vertex(self) -> None:
        coordinates = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.],
                                [0.5, 0.5]])
        elements = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        x = np.array([[0.], [0.], [0.], [0.], [1.]])

        eta_z = indicators.compute_eta_z(x, coordinates, elements)

        # The four gradients cancel at the centre. On the bottom triangle
        # the gradient errors at the vertices are (-1, 1), (1, 1), (0, 2).
        np.testing.assert_allclose(eta_z, np.full(4, 0.5))

    def test_compute_eta_z_unused_vertex(self) -> None:
        coordinates, elements, _ = mesh.get_unit_square_mesh(1, 1)
        x = np.array([0., 1., 0., 0.])

        # Restricting to the first triangle leaves vertex 2 unused.
        with np.errstate(divide='raise', invalid='raise'):
            eta_z = indicators.compute_eta_z(x, coordinates, elements[:1])

        np.testing.assert_array_equal(eta_z, [0.])

    def test_compute_eta_r(self) -> None:
        path_to_coordinates = Path(
            'tests/data/laplace_example/coordinates.dat')
        path_to_elements = Path('tests/data/laplace_example/elements.dat')
        path_to_neumann = Path('tests/data/laplace_example/neumann.dat')
        path_to_dirichlet = Path('tests/data/laplace_example/dirichlet.dat')
        path_to_matlab_indicators = Path(
            'tests/data/laplace_example/indicators.dat')

        coordinates, elements = io_helpers.read_mesh(
            path_to_coordinates=path_to_coordinates,
            path_to_elements=path_to_elements)
        neumann_bc = io_helpers.read_boundary_condition(
            path_to_boundary=path_to_neumann)
        dirichlet_bc = io_helpers.read_boundary_condition(
            path_to_boundary=path_to_dirichlet)
        boundary_conditions = [dirichlet_bc, neumann_bc]

        n_refinements = 2
        for _ in range(n_refinements):
            marked_elements = np.arange(elements.shape[0])
            coordinates, elements, boundary_conditions, _ = \
                refinement.refineNVB(coordinates=coordinates,
                                     elements=elements,
                                     marked_elements=marked_elements,
                                     boundary_conditions=boundary_conditions)

        x, energy = solvers.solve_laplace(
            coordinates=coordinates, elements=elements,
            dirichlet=boundary_conditions[0],
            neumann=boundary_conditions[1],
            f=example_setup.f, g=example_setup.g, uD=example_setup.uD)

        ref_indicators = indicators.compute_eta_r(
            x=x,
            coordinates=coordinates,
            elements=elements,
            dirichlet=boundary_conditions[0],
            neumann=boundary_conditions[1],
            f=example_setup.f, g=example_setup.g)

        indicators_matlab = np.loadtxt(path_to_matlab_indicators)

        self.assertTrue(np.allclose(ref_indicators, indicators_matlab))
        pass


if __name__ == '__main__':
    unittest.main()
