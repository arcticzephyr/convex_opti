import numpy as np
from centeringstep import CenteringProblem
import matplotlib.pyplot as plt
class FeasibleLPProblem():
    def __init__(self, c, A, b, x0, mu = 1.3):
        self.x = x0.copy()
        self.c = c
        self.A = A
        self.b = b
        self.mu = mu
        self.n = x0.shape[0]
        self.history = [[], []]

    def solve(self):
        tol = 1e-3
        t = self.n * 1e-2
        duality_gap = self.n / t
        inner_problem = CenteringProblem(self.c.copy(), self.A, self.b, self.x)
        inner_problem.solve()
        self.x = inner_problem.x
        while duality_gap > tol:
            print(inner_problem.x)
            print(duality_gap)
            inner_problem.c *= self.mu
            t *= self.mu
            inner_problem.solve()
            self.x = inner_problem.x
            self.history[0].append(len(inner_problem.decrements))
            self.history[1].append(duality_gap)
            duality_gap = self.n / t
    
    def graph_history(self):
        y = np.array(self.history[0])
        x = np.array(self.history[1])
        y = np.cumsum(y)
        plt.step(y, np.log(x), label=f"mu = {self.mu}")
        plt.xlabel("newton steps")
        plt.ylabel("duality gap")
        plt.legend()

if __name__ == "__main__":
    # Generate random test data and run
    m, n = 50, 100
    A = np.random.randn(m, n)
    A[0] += np.ones(n)
    x0 = np.random.rand(n) + np.ones(n)
    b = A @ x0
    c = np.random.rand(n)

    print(f"Solving linear program with x0 = {x0}")
    print(b)

    for mu in [2, 50, 100, 150]:
        problem = FeasibleLPProblem(c, A, b, x0, mu)
        problem.solve()
        problem.graph_history()

    plt.show()

