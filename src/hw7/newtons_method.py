'''Solution to 9.30 of Boyd's Convex Optimisation using newtons method'''
from scipy.linalg import cho_solve, cholesky
import numpy as np
from hw7.descent_methods import backtrack2

n, m = 100, 200
A = np.random.randn(m, n)

def f(x: np.array, A: np.array):
    return -np.sum(np.log(1 - x**2)) - np.sum(np.log(1 - A@x))

def grad_f(x: np.array, A: np.array):
    return 2 * x / (1 - x**2) + np.transpose(A) @ (1 / (1 - A@x))

def hessian_f(x: np.array, A: np.array):
    ''' Returns d,B s.t hessian = diag(d) + B^T B, ie diagonal + low rank form'''
    d = (2 / (1-x**2) + 4*x**2 / (1 - x ** 2) ** 2)
    B = np.diag(1/(1 - A@x)) @ A
    return d , B

def newton_step(x, A):
    '''returns the newton step of f at x
    ie. - hessian ^ -1 * grad f (x) = y
    So we want to solve hessian * y = - gradf for y
    '''
    gradient = grad_f(x, A)
    d, B = hessian_f(x, A)
    return swm_solve(d, B, -gradient)

def swm_solve(d, B, x):
    '''Solves the equation (diag(d) + B^T B)y = x for y'''
    # Sherman - Woodbury Morrison gives us that
    # y = ( D^-1 - D^-1 B^T (Id + BD^-1B^T)^-1 BD^-1) x
    d_inv = 1/d
    z0 = B @ (d_inv * x)
    c = cholesky(np.identity(m) + B @ (d_inv[:, None] * np.transpose(B)), lower=True)
    z1 = cho_solve((c,True), z0)
    z2 = d_inv * (np.transpose(B) @ z1)
    z3 = d_inv * x - z2
    return z3

def newton_decrement(x, newton_step):
    gradient = grad_f(x, A)
    return (-gradient @ newton_step) ** (0.5)

def solve_problem(x0):
    x = x0
    decrement = float('inf')
    while decrement > 0.001:
        step = newton_step(x, A)
        decrement = newton_decrement(x, step)
        print(f"Newton decrement is {decrement}")
        x = backtrack2(lambda x: f(x, A), A, grad_f(x, A), x, step)
    return x, f(x, A)

x0 = np.zeros(n)
x, y = solve_problem(x0)
print(f"The optimal value is {y}")