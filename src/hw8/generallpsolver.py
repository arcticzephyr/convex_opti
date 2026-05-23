import numpy as np
from lpsolverfeasiblestart import FeasibleLPProblem
import matplotlib.pyplot as plt

class LPSolver():
    def __init__(self, A, b, c):
        self.A = A
        self.b = b
        self.c = c
        self.n = c.shape[0]
        self.m = A.shape[0]
        self.x = None
    
    def solve(self):
        """Solve the LP: minimize c^T x subject to A @ x = b, x >= 0"""
        # Phase 1: Find a feasible point
        # Introduce auxiliary variable t >= 0: minimize t subject to A@x + (-1)*t = b - A@1, x >= 0, t >= 0
        # The -1 vector absorbs infeasibility. After shifting x -> x + 1:
        # We need A@x + (-1)*t = b - A@1, x >= 0, t >= 0
        
        # Build phase 1 problem: variables are (x, t) where t is the auxiliary variable
        A_prime = self.A.copy() @ np.hstack((np.identity(self.n), -np.ones((self.n, 1))))  # shape (m, n+1)
        b_prime = self.b.copy() - self.A.copy() @ np.ones(self.n)
        
        # Phase 1 objective: minimize t (last variable)
        c_phase1 = np.zeros(self.n + 1)
        c_phase1[-1] = 1.0
        
        # Find an initial feasible point for phase 1 via least squares
        x0_phase1 = np.linalg.pinv(self.A) @ self.b
        print(f"x0_phase1 is {x0_phase1} and Ax - b = {self.A@x0_phase1 - self.b}")
        if np.min(x0_phase1) > 0:
            x0_phase2 = x0_phase1
        else:
            t0 = 2 - np.min(x0_phase1)
            print(t0)
            y = x0_phase1 + t0 - 1 # ensure y_i >= 1 since x_i + 1 - np.min(x) >= 1
            y0 = np.concatenate((y, np.array([t0])), axis=0)
            print(f"y0 is {y0} and A'y0 = b' = {A_prime@y0 - b_prime}")
            print(f"c is {self.c}")
            phase_one_problem = FeasibleLPProblem(c_phase1, A_prime, b_prime, y0, mu=100)
            phase_one_problem.solve()
            if phase_one_problem.x[-1] > 1:
                return "Constraints infeasible"
            x0_phase2 = phase_one_problem.x[:-1] - phase_one_problem.x[-1] + 1 # x = y - t + 1
        
        phase_two_problem = FeasibleLPProblem(self.c, self.A, self.b, x0_phase2, mu=100)
        self.x = phase_two_problem.x
        return self.x
