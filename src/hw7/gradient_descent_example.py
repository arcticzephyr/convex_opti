'''Solution to 9.30 of Boyd's Convex Optimisation using calculus.py engine'''

from calculus import Tensor, add, log, dot, scalar_mult, mult, project
import numpy as np
import matplotlib.pyplot as plt
from hw7.descent_methods import backtrack

def gradient_descent(f, x: Tensor, x_0: np.array, minimum = None, diff = None):
    ''''''
    x.value = x_0
    f.backward()
    while np.linalg.norm(x.grad) >= 0.001:
        if minimum:
            diff.append(np.log(f.value - minimum))
        backtrack(f, x, -np.ravel(x.grad))
        f.reset_gradients()
        f.backward()
    return


''' Problem Setup from 9.30 Boyd's Optimisation'''
n = 10
m = 4
x = Tensor(dim=n)
A = [Tensor(dim = n) for _ in range(m)] 
for i in range(m):
    A[i].value = np.clip(np.random.normal(0, 1, n), -1, 1)
one = Tensor(dim=1)
one.value = 1

a = add([log(add([one, scalar_mult(-1, dot(A[i], x))])) for i in range(m)])
b = add([log(add([one, scalar_mult(-1, mult(project(x,i), project(x,i)))])) for i in range(n)])

f = scalar_mult(-1, add([a, b]))

gradient_descent(f, x, np.zeros(n))
print(f"Minimum of f is {f.value} at {x.value}")
f.reset_gradients()
# Now we compute graph of f - p* against no. of iterations

min_val = f.value
y = []
gradient_descent(f, x, np.zeros(n), min_val, y)
x = [i for i in range(len(y))]

print(f"Gradient of graph is {(y[-1] - y[0]) / (len(x))}")

plt.plot(x, y)
plt.xlabel("iterations")
plt.ylabel("f - p*")
plt.show()



