import numpy as np
import chaospy as cp

if __name__ == '__main__':
    # define target function
    def f(list):
        return list[0]*list[1]*list[2] + np.sin(list[1] + list[3]) - np.exp(-list[4])*list[0] + list[4] ** 2 - list[0]
    # create the multivariate distribution
    distr1 = cp.Uniform()
    distr2 = cp.Uniform()
    distr3 = cp.Uniform()
    distr4 = cp.Uniform()
    distr5 = cp.Uniform()

    distr_5D = cp.J(distr1, distr2, distr3, distr4, distr5)

    # quad deg 1D
    quad_deg_1D_vec = [1, 2, 3, 4]

    # vector to hold number of quad nodes
    quad_full_len       = np.zeros(len(quad_deg_1D_vec), dtype=int)
    quad_sparse_len     = np.zeros(len(quad_deg_1D_vec), dtype=int)
    
    # vector to hold results
    integral_full   = np.zeros(len(quad_deg_1D_vec))
    integral_sparse = np.zeros(len(quad_deg_1D_vec))

    # for different number of quadrature degree compute full and sparse grid quadratue
    for i, quad_deg_1D in enumerate(quad_deg_1D_vec): 

        # get the non-sparse quadrature nodes and weight
        nodes, weights = cp.generate_quadrature(quad_deg_1D, distr_5D, rule="G")
        quad_full_len[i] = nodes.shape[1]
        # get the sparse quadrature nodes and weight
        nodes_sparse, weights_sparse = cp.generate_quadrature(quad_deg_1D, distr_5D, rule="G", sparse=True)
        quad_sparse_len[i] = nodes_sparse.shape[1]
        # compute integral for both
        integral_full[i] = sum([weights[j] * f(nodes[:,j]) for j in range(len(weights))])
        integral_sparse[i] = sum([weights_sparse[j] * f(nodes_sparse[:,j]) for j in range(len(weights_sparse))])

    # visualize result using print or plot 
    np.set_printoptions(precision=16)
    print(f"Full grid with {quad_full_len[0]} nodes: {integral_full[0]}")
    print(f"Sparse grid with {quad_sparse_len[0]} nodes: {integral_sparse[0]}")
    print("\r")
    print(f"Full grid with {quad_full_len[1]} nodes: {integral_full[1]}")
    print(f"Sparse grid with {quad_sparse_len[1]} nodes: {integral_sparse[1]}")
    print("\r")
    print(f"Full grid with {quad_full_len[2]} nodes: {integral_full[2]}")
    print(f"Sparse grid with {quad_sparse_len[2]} nodes: {integral_sparse[2]}")
    print("\r")
    print(f"Full grid with {quad_full_len[3]} nodes: {integral_full[3]}")
    print(f"Sparse grid with {quad_sparse_len[3]} nodes: {integral_sparse[3]}")
