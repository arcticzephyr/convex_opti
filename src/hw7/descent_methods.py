import numpy as np
def backtrack(f, x, delx, alpha = 0.5, beta = 0.75):
    '''Backtrack f along delx from x with hyperparameters alpha, beta'''
    t = 1
    initial = f.value
    initial_grad = x.grad
    initial_x = x.value

    while True:
        x.value = initial_x + t * delx
        f.forward()
        new_val = f.value
        if np.isnan(new_val) == False and new_val <= initial + alpha * t * initial_grad @ delx:
            return
        t *= beta

def backtrack2(f, A, initial_grad, x, delx, alpha = 0.5, beta = 0.75):
    '''Backtrack f along delx from x with hyperparameters alpha, beta'''
    t = 1
    initial = f(x)
    initial_x = x

    while True:
        x = initial_x + t * delx
        if np.any(1 - x**2 <= 0) or np.any(1 - A @ x <= 0):
            t *= beta
            continue 
        new_val = f(x)
        if np.isnan(new_val) == False and new_val <= initial + alpha * np.dot(initial_grad, t * delx):
            return x
        t *= beta