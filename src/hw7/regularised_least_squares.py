import numpy as np
from scipy.linalg import solve_banded, solve
from scipy.sparse import diags
n = 2000
k = 100
delta, nu = 1, 1
A = np.random.randn(k, n)
b = np.random.randn(k)

main_diag = 2 * np.ones(n)
main_diag[0] = 1
main_diag[-1] = 1
off_diag = - np.ones(n-1)

C = np.zeros((3,n))
C[0, 1:] = off_diag
C[1, :] = main_diag
C[2, :-1] = off_diag

main_diag = nu * np.ones(n) + delta * main_diag # Easy to invert banded PSD matrix
D = C.copy()
D[1,:] = main_diag

#D = D + 1e-6
C = diags(
    [off_diag, main_diag, off_diag],
    offsets = [-1, 0 ,1],
    format ="csr"
)

def f(x):
    return np.linalg.norm(A@x - b) + delta * x.T @ C @ x + nu * np.linalg.norm(x)

def grad_f(x):
    return 2 * (A@x - b).T @ A + delta * x.T @ C.T @ C + nu * x.T

# We want to solve (nu * Id + delta * C + A.T @ A) x = A.T @ b

def solve_problem():
    # We use Sherman - Woodbury - Morrison formula
    # We now want to find (D + A.T @ A) ^ (-1) A.T @ b
    # == D ^ -1 - D ^ -1 @ A.T @ (id + A @ D ^ -1 @ A.T) ^ -1 @ A @ D ^ -1
    print(D, D.shape, (A.T @ b).shape)
    z1 = solve_banded((1,1), D, A.T @ b)
    z2 = A @ z1

    #Now we want to solve (id + A @ D ^ -1 @ A.T) @ z3 = z2

    #To solve this we need B s.t D @ B = A.T
    B = solve_banded((1,1), D, A.T)
    z3 = solve(np.identity(k) + A@B, z2)
    z4 = solve_banded((1,1), D, A.T @ z3)

    return z1 - z4
x = solve_problem()
print(f"The solution is x = {x} with minimum {f(x)}")



    

