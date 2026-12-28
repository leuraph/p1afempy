import numpy as np
from p1afempy import data_structures
from p1afempy import mesh


# TODO refactor: make boundary(conidtions) optional
def compute_eta_r(x: np.ndarray,
                  coordinates: data_structures.CoordinatesType,
                  elements: data_structures.ElementsType,
                  dirichlet: data_structures.BoundaryType,
                  neumann: data_structures.BoundaryType,
                  f: data_structures.BoundaryConditionType,
                  g: data_structures.BoundaryConditionType) -> np.ndarray:
    """
    computes residual-based error estimator for finite element
    solution of Laplace problem with mixed Dirichlet-Neumann
    boundary conditions.
    For details, see chapter 6.2 in the original paper.

    parameters
    ----------
    x: np.ndarray
        the current solution iterate
    coordinates: data_structures.CoordinatesType
        coordinates of the mesh
    elements: elements: data_structures.ElementsType
        elements of the mesh
    dirichlet: data_structures.BoundaryType
    neumann: data_structures.BoundaryType
    f: data_structures.BoundaryConditionType
        function representing Dirichlet BC.
    g: data_structures.BoundaryConditionType
        function representing Neumann BC.

    returns
    -------
    etaR: np.ndarray
        the Mx1 array of squared refinement indicators,
        where M denotes the number of elements.
    """
    boundary_conditions = [dirichlet, neumann]
    element2edges, edge2nodes, boundaries_to_edges = \
        mesh.provide_geometric_data(elements=elements,
                                    boundaries=boundary_conditions)

    # vector of element volumes 2*|T|
    area2 = 2. * mesh.get_area(coordinates=coordinates,
                               elements=elements)

    # compute curl
    d21, d31 = mesh.get_directional_vectors(coordinates=coordinates,
                                            elements=elements)
    tmp1 = x[elements[:, 1]] - x[elements[:, 0]]
    tmp2 = x[elements[:, 2]] - x[elements[:, 0]]
    u21 = np.column_stack([tmp1, tmp1])
    u31 = np.column_stack([tmp2, tmp2])
    curl = (d31 * u21 - d21 * u31) / np.column_stack([area2, area2])

    # compute edge terms hE*(duh/dn) for uh
    dudn21 = np.sum(d21 * curl, axis=1)
    dudn13 = -np.sum(d31 * curl, axis=1)
    dudn32 = -(dudn13 + dudn21)
    etaR = np.bincount(
        element2edges.flatten(order='F'),
        np.hstack([dudn21, dudn32, dudn13]),
        minlength=edge2nodes.shape[0])

    # incorporate Neumann data
    if neumann.size > 0:
        cn1 = coordinates[neumann[:, 0], :]
        cn2 = coordinates[neumann[:, 1], :]
        gmE = g((cn1+cn2) / 2.)
        neumann2edges = boundaries_to_edges[1]
        etaR[neumann2edges] = etaR[neumann2edges] - np.sqrt(np.sum(
            np.square(cn2-cn1),
            axis=1)) * gmE

    # incorporate Dirichlet data
    dirichlet2edges = boundaries_to_edges[0]
    etaR[dirichlet2edges] = 0
    # assemble edge contributions of indicators
    etaR = np.sum(np.square(etaR[element2edges]), axis=1)
    # add volume residual to indicators
    fsT = f((coordinates[elements[:, 0]]+(d21+d31) / 3.))
    etaR = etaR + np.square(0.5 * area2 * fsT)
    return etaR


def compute_eta_z(x: np.ndarray,
                  coordinates: data_structures.CoordinatesType,
                  elements: data_structures.ElementsType) -> np.ndarray:
    """
    Compute the Zienkiewicz-Zhu (ZZ) indicators for a P1 function.

    The Clément interpolant recovers a continuous P1 gradient by averaging
    the element gradients at each vertex, weighted by the triangle areas.

    parameters
    ----------
    x: np.ndarray
        Nodal values of the P1 function, of shape (N,) or (N, 1).
    coordinates: data_structures.CoordinatesType
        Coordinates of the N vertices.
    elements: data_structures.ElementsType
        Vertex indices of the M counterclockwise triangles.

    returns
    -------
    eta_z: np.ndarray
        Squared L2 norm of the gradient recovery error on each triangle,
        of shape (M,). The global estimator is np.sqrt(eta_z.sum()).
    """
    coordinates = np.asarray(coordinates, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(coordinates))
    d21, d31 = mesh.get_directional_vectors(coordinates, elements)
    area2 = d21[:, 0] * d31[:, 1] - d21[:, 1] * d31[:, 0]

    # Element gradients multiplied by twice the triangle area.
    u21 = x[elements[:, 1]] - x[elements[:, 0]]
    u31 = x[elements[:, 2]] - x[elements[:, 0]]
    weighted_dx = d31[:, 1] * u21 - d21[:, 1] * u31
    weighted_dy = d21[:, 0] * u31 - d31[:, 0] * u21

    vertices = elements.ravel().astype(np.intp, copy=False)

    def patch_sum(values: np.ndarray) -> np.ndarray:
        # Each triangle contributes once to each of its three vertices.
        return np.bincount(vertices, weights=np.repeat(values, 3))

    patch_area2 = patch_sum(area2)
    eta_z = np.zeros(len(elements))
    for weighted_derivative in (weighted_dx, weighted_dy):
        # A subset of the mesh may leave some vertices unused.
        recovered = np.divide(
            patch_sum(weighted_derivative), patch_area2,
            out=np.zeros_like(patch_area2, dtype=float), where=patch_area2 > 0)
        derivative = weighted_derivative / area2
        error = derivative[:, None] - recovered[elements]

        # The local P1 mass matrix is |T|/12 times (I + ones(3, 3)).
        eta_z += np.sum(error**2, axis=1) + np.sum(error, axis=1)**2
    return area2 * eta_z / 24.
