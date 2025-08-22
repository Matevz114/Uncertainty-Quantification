import numpy as np
import chaospy as cp
from scipy.integrate import odeint
from matplotlib.pyplot import *

# to use the odeint function, we need to transform the second order differential equation
# into a system of two linear equations
def model(w, t, p):
	x1, x2 		= w
	c, k, f, w 	= p

	f = [x2, f*np.cos(w*t) - k*x1 - c*x2]

	return f

# discretize the oscillator using the odeint function
def discretize_oscillator_odeint(model, atol, rtol, init_cond, args, t, t_interest=None):
    sol = odeint(model, init_cond, t, args=(args,), atol=atol, rtol=rtol)
    if t_interest==None:
        return np.transpose(sol[:, 0])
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
    distr5d = cp.J(distr_c, distr_k, distr_f, distr_y0, distr_y1)
    # quad deg 1D
    quad_deg_1D = 3
    poly_deg_1D = 3

    # time domain setup
    t_max       = 10.
    dt          = 0.01
    grid_size   = int(t_max/dt) + 1
    t           = np.array([i*dt for i in range(grid_size)])
    t_interest  = -1

    # create the orthogonal polynomials
    pols = cp.generate_expansion(poly_deg_1D, distr5d, normed=True)
    #################### full grid computations #####################
    # get the non-sparse quadrature nodes and weight
    nodes, weights = cp.generate_quadrature(quad_deg_1D, distr5d, rule="G", sparse=False)
    # create vector to save the solution
    model_on_modes = np.zeros(nodes.shape[1])
    # perform sparse pseudo-spectral approximation
    for i, node in enumerate(nodes.T):
        init_cond = node[3:5]
        args = node[:3]
        model_on_modes[i] = discretize_oscillator_odeint(model, atol, rtol, init_cond=init_cond, args=[*args, w], t=t, t_interest=t_interest)
    # obtain the gpc approximation

    # compute first order and total Sobol' indices
    model_approx = cp.fit_quadrature(pols, nodes=nodes, weights=weights, solves=model_on_modes)
    first_order = cp.Sens_m(model_approx, distr5d)
    total = cp.Sens_t(model_approx, distr5d)
    ##################################################################

    #################### full grid computations #####################
    # get the sparse quadrature nodes and weight
    nodes_sparse, weights_sparse = cp.generate_quadrature(quad_deg_1D, distr5d, rule="G", sparse=True)
    # create vector to save the solution
    model_on_sparse_nodes = np.zeros(nodes_sparse.shape[1])
    # perform sparse pseudo-spectral approximation
    for i, node in enumerate(nodes_sparse.T):
        init_cond = node[3:5]
        args = [*node[:3], w]
        model_on_sparse_nodes[i] = discretize_oscillator_odeint(model, atol, rtol, init_cond=init_cond, args=args, t=t, t_interest=t_interest)
    # obtain the gpc approximation

    # compute first order and total Sobol' indices
    model_approx_sparse = cp.fit_quadrature(pols, nodes=nodes_sparse, weights=weights_sparse, solves=model_on_sparse_nodes)
    first_order_sparse = cp.Sens_m(model_approx_sparse, distr5d)
    total_sparse = cp.Sens_t(model_approx_sparse, distr5d)
    ##################################################################

    # print or plot results

    print('the number of quadrature nodes, i.e. model evaluation, for the full grid is', len(nodes.T))
    print("the first order Sobol' indices are", first_order)
    print("the total Sobol' indices are", total)

    print('the number of quadrature nodes, i.e. model evaluation, for the sparse grid is', len(nodes_sparse.T))
    print("the first order Sobol' indices are", first_order_sparse)
    print("the total Sobol' indices are", total_sparse)

    
    Sobol_indices_x = [1, 2, 3, 4, 5]

    labels = ['c', 'k', 'f', r"$y_0$", r"$y_1$"]
    
    fs_xticks = 200
    fs_yticks = 150
    fs_title = 220
    fs_legend = 130
    fsize = (60,40)
    ms = 70
    lw = 20

    fig1 = figure()
    barlist = bar(Sobol_indices_x, total, align='center')
    barlist[0].set_color('r')
    barlist[1].set_color('b')
    barlist[2].set_color('g')
    barlist[3].set_color('m')   
    barlist[4].set_color('k')
    xticks(Sobol_indices_x, labels)
    #yticks(fontsize=fs_yticks)
    title("Total Sobol' indices on full grid")
    tight_layout()
    #savefig("sens_1o_full.png")
    

    fig2 = figure()
    barlist = bar(Sobol_indices_x,total_sparse, align='center')
    barlist[0].set_color('r')
    barlist[1].set_color('b')
    barlist[2].set_color('g')
    barlist[3].set_color('m')
    barlist[4].set_color('k')
    xticks(Sobol_indices_x, labels)
    #yticks(fontsize=fs_yticks)
    title("Total Sobol' indices on sparse grid")
    tight_layout()
    # #savefig("sens_1o_sparse.png")

    show()

