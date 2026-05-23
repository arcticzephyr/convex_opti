import numpy as np
from scipy.sparse import diags
from scipy.linalg import solve
import matplotlib.pyplot as plt


class CenteringProblem:
    """Minimises c.T @ x - sum(log(x_i)) s.t A@x = b with feasible start x0
    using Newton's method with backtracking line search."""

    def __init__(self, c, A, b, x0):
        self.c = c
        self.A = A
        self.b = b
        self.x = x0.copy()
        self.w = None
        self.decrements = []

    def solve(self, tol=1e-5):
        """Run Newton's method until the decrement falls below tol."""
        delx, self.w = self._newton_step(self.x)
        decrement = self._newton_dec(self.x, delx)
        self.decrements.append(decrement)
        self.x = self._backtrack(self.x, delx)

        while decrement > tol:
            print(f"decrement is {decrement} for this iteration")
            print(f"current objective is {self.c @ self.x} for this iteration")
            
            delx, self.w = self._newton_step(self.x)
            decrement = self._newton_dec(self.x, delx)
            self.decrements.append(decrement)
            self.x = self._backtrack(self.x, delx)

        self._verify_kkt()
        return self.x, self.w, self._objective(self.x)

    def _newton_step(self, x):
        """Calculates newton step starting from x."""
        print(f"executing newton step with x = {x}")
        D_inverse = diags(x ** 2)
        w = solve(self.A @ D_inverse @ self.A.T,
                  self.A @ x - self.A @ D_inverse @ self.c.T)
        delx = x - D_inverse @ self.c.T - D_inverse @ self.A.T @ w
        return delx, w

    def _newton_dec(self, x, delx):
        """Newton decrement squared."""
        return -delx.T @ self.c.T + delx.T @ (1 / x)

    def _objective(self, x):
        """The objective function value c.T @ x - sum(log(x))."""
        return self.c.T @ x - np.sum(np.log(x))

    def _backtrack(self, x, delx, alpha=0.01, beta=0.5):
        """Backtracking line search along delx from x."""
        initial_grad = self.c.T - 1 / x
        t = 1
        initial = self._objective(x)
        initial_x = x

        while True:
            x_new = initial_x + t * delx
            new_val = self._objective(x_new)
            if not np.isnan(new_val) and new_val <= initial + alpha * np.dot(initial_grad, t * delx):
                return x_new
            t *= beta

    def _verify_kkt(self):
        """Check stationarity and primal feasibility KKT conditions."""
        grad = self.c - 1 / self.x
        stationarity = grad + self.A.T @ self.w   # should be 0
        primal_feas = self.A @ self.x - self.b     # should be 0

        kkt_error = np.concatenate([stationarity, primal_feas])

        print(f"KKT error norm: {np.linalg.norm(kkt_error)}")
        print(f"Feasibility error: {np.linalg.norm(primal_feas)}")


'''# Generate random test data and run
m, n = 100, 10000
A = np.random.randn(m, n)
x0 = np.random.rand(n) + np.ones(n)
b = A @ x0
c = np.random.rand(n)

print(f"Solving centering with x0 = {x0}")
problem = CenteringProblem(c, A, b, x0)
x_opt, w_opt, opt_val = problem.solve()

plt.plot(problem.decrements)
plt.xlabel("iteration no.")
plt.ylabel("newton decrement squared")
plt.show()'''