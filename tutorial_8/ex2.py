import numpy as np
import chaospy as cp
from scipy.integrate import odeint

# to use the odeint function, we need to transform the second order differential equation
# into a system of two linear equations
def model(w, t, p):
	x1, x2 		= w
	c, k, f, w 	= p

	f = [x2, f*np.cos(w*t) - k*x1 - c*x2]

	return f

# discretize the oscillator using the odeint function
def discretize_oscillator_odeint(model, atol, rtol, init_cond, args, t, t_interest):
	sol = odeint(model, init_cond, t, args=(args,), atol=atol, rtol=rtol)

	return sol[t_interest, 0]

if __name__ == '__main__':
    # relative and absolute tolerances for the ode int solver
    atol = 1e-10
    rtol = 1e-10

    # the parameters are no longer deterministic
    c_left      = 0.08
    c_right     = 0.12
    k_left      = 0.03
    k_right     = 0.04
    f_left      = 0.08
    f_right     = 0.12
    y0_left     = 0.45
    y0_right    = 0.55
    y1_left     = -0.05
    y1_right    = 0.05

    # w is deterministic
    w = 1.00

    # create uniform distribution object
    distr_c     = cp.Uniform(c_left, c_right)
    distr_k     = cp.Uniform(k_left, k_right)
    distr_f     = cp.Uniform(f_left, f_right)
    distr_y0    = cp.Uniform(y0_left, y0_right)
    distr_y1    = cp.Uniform(y1_left, y1_right)

    # create the multivariate distribution
    distr_5D = cp.J(distr_c, distr_k, distr_f, distr_y0, distr_y1)

    # quad deg 1D
    quad_deg_1D = 5
    poly_deg_1D = 5

    # time domain setup
    t_max       = 20.
    dt          = 0.01
    grid_size   = int(t_max/dt) + 1
    t           = np.array([i*dt for i in range(grid_size)])
    t_interest  = len(t)//2

    # create the orthogonal polynomials
    poly = cp.generate_expansion(poly_deg_1D, distr_5D, normed=True)

    #################### full grid computations #####################
    # get the non-sparse quadrature nodes and weight
    nodes, weights = cp.generate_quadrature(quad_deg_1D, distr_5D, rule="G")    
    # create vector to save the solution
    sol_vec = np.ones(nodes.shape[1])
    # perform sparse pseudo-spectral approximation, i.e. compute ODE solution for each node
    for i in range(nodes.shape[1]):
        init_cond = nodes[3:5 ,i]
        params = nodes[:,i][:3]
        params = tuple(np.append(params, w))
        sol_vec[i] = discretize_oscillator_odeint(model, atol, rtol, init_cond, params, t, t_interest)
    # obtain the gpc approximation
    poly_val = cp.call(poly, nodes)
    weighted_f = sol_vec * weights
    coef = poly_val @ weighted_f
    
    # compute statistics
    ##################################################################
    print(f"Number of nodes: {nodes.shape[1]}")
    print(f"Expected Value for full grid: {coef[0]}")
    print(f"Variance for full grid: {sum(coef[1:] **2)}")
    #################### sparse grid computations #####################
    # get the sparse quadrature nodes and weight
    nodes_sparse, weights_sparse = cp.generate_quadrature(quad_deg_1D, distr_5D, rule="G", sparse=True)
    # create vector to save the solution
    sol_vec_sparse = np.ones(nodes_sparse.shape[1])
    # perform sparse pseudo-spectral approximation, i.e. compute ODE solution for each node
    for i in range(nodes_sparse.shape[1]):
        init_cond = nodes_sparse[3:5, i]
        params = nodes_sparse[:,i][:3]
        params = tuple(np.append(params, w))
        sol_vec_sparse[i] = discretize_oscillator_odeint(model, atol, rtol, init_cond, params, t, t_interest)
    # obtain the gpc approximation
    poly_val_sparse = cp.call(poly, nodes_sparse)
    weighted_f_sparse = sol_vec_sparse * weights_sparse
    coef_sparse = poly_val_sparse @ weighted_f_sparse
    # compute statistics
    ##################################################################
    print(f"Number of sparse nodes: {nodes_sparse.shape[1]}")
    print(f"Expected Value for sparse grid: {coef_sparse[0]}")
    print(f"Variance for sparse grid: {sum(coef_sparse[1:] ** 2)}")
    # visualize result via print or plot
   