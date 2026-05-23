import numpy as np
    
class Tensor():

    def __init__(self, dim=1):
        self.value = np.zeros(dim)
        self.grad = None # store (DL / dx) here where x is node
        self.function = lambda x: 0
        self.children = [] # contains child node, (DParent / D Child) (x)
        self.dim = dim

    def backward(self):
        self.forward()
        self.grad = np.identity(self.dim)
        #print(f"Backward: Node value {self.value}, setting grad to identity {self.grad}")
        self.priv_backward()
    
    def priv_backward(self):
        for child, ratio in self.children:
            grad_contribution = self.grad @ ratio(self.children)
            #print(f"Priv_backward: Propagating to child with current grad {child.grad}, contribution {grad_contribution}")
            if child.grad is None:
                child.grad = grad_contribution
            else:
                child.grad = child.grad + grad_contribution
            child.priv_backward()

    def forward(self):
       if self.children == []:
           return self.value
       inputs = [i[0].forward() for i in self.children]
       self.value = self.function(inputs)
       return self.value

    def reset_gradients(self):
        self.grad = None
        for child, _ in self.children:
            child.reset_gradients()


def add(a: list[Tensor]):
    z = Tensor(dim=a[0].dim)
    z.children = [
        (a[i], lambda x: np.identity(x[i][0].dim)) for i in range(len(a))
    ]
    z.function = lambda x: sum(x)
    return z

def mult(a: Tensor, b : Tensor):
    z = Tensor()
    z.children = [
        (a, lambda x: x[1][0].value),
        (b, lambda x: x[0][0].value)
    ]
    z.function = lambda x: x[0] * x[1]
    return z

def scalar_mult(scalar: float, x: Tensor):
    z = Tensor(dim=x.dim)
    z.children = [
        (x, lambda t: scalar * np.identity(t[0][0].dim))
    ]
    z.function = lambda x: scalar * x[0]
    return z

def log(x: Tensor):
    z = Tensor()
    z.children = [
        (x, lambda t: np.atleast_2d(1/t[0][0].value))
    ]
    z.function = lambda x: np.log(x[0])
    return z

def project(x: Tensor, index: int):
    z = Tensor(dim=1)
    z.children = [
        (x, lambda t: np.eye(t[0][0].dim)[index:index+1])
    ]
    z.function = lambda x: np.array([x[0][index]])
    return z

def dot(x: Tensor, y: Tensor):
    z = Tensor(dim=1)
    z.children = [
        (x, lambda t: np.atleast_2d(t[1][0].value)),
        (y, lambda t: np.atleast_2d(t[0][0].value))
    ]
    z.function = lambda x: np.dot(x[0], x[1])
    return z