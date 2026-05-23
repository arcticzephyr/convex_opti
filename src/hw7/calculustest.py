import pytest
import numpy as np
from calculus import Tensor, add, mult, scalar_mult, log, project


class TestTensorInitialization:
    """Test Tensor class initialization."""
    
    def test_tensor_default_initialization(self):
        """Test tensor initialization with default dimension."""
        t = Tensor()
        assert t.dim == 1
        assert t.value.shape == (1,)
        assert np.allclose(t.value, 0)
    
    def test_tensor_custom_dimension_initialization(self):
        """Test tensor initialization with custom dimension."""
        for dim in [1, 2, 5, 10, 100]:
            t = Tensor(dim=dim)
            assert t.dim == dim
            assert t.value.shape == (dim,)
            assert np.allclose(t.value, 0)
    
    def test_tensor_default_attributes(self):
        """Test default attributes of tensor."""
        t = Tensor(dim=3)
        assert t.children == []
        assert callable(t.function)
        # Default function should return 0
        assert t.function(np.array([1, 2, 3])) == 0
    
    def test_tensor_zero_dimension_initialization(self):
        """Test tensor initialization with zero dimension."""
        t = Tensor(dim=0)
        assert t.dim == 0
        assert t.value.shape == (0,)


class TestTensorBackward:
    """Test Tensor backward pass functionality."""
    
    def test_backward_leaf_node(self):
        """Test backward pass on a leaf node."""
        t = Tensor(dim=1)
        t.value = np.array([2.0])
        t.backward()
    
    def test_backward_leaf_node_multidimensional(self):
        """Test backward pass on multidimensional leaf node."""
        t = Tensor(dim=5)
        t.value = np.ones(5)
        t.backward()
    
    def test_backward_with_single_child_identity(self):
        """Test backward pass with single child using identity mapping."""
        parent = Tensor(dim=2)
        child = Tensor(dim=2)
        child.value = np.array([1.0, 2.0])
        parent.children = [(child, lambda x: np.identity(x[0][0].dim))]
        parent.backward()
    
    def test_backward_with_multiple_children(self):
        """Test backward pass propagates to multiple children."""
        parent = Tensor(dim=1)
        child1 = Tensor(dim=1)
        child2 = Tensor(dim=1)
        child1.value = np.array([5.0])
        child2.value = np.array([7.0])
        parent.children = [
            (child1, lambda x: np.identity(x[0][0].dim)),
            (child2, lambda x: np.identity(x[1][0].dim))
        ]
        parent.backward()
    
    def test_backward_with_scalar_multiplication(self):
        """Test backward pass with scalar multiplication in ratio."""
        parent = Tensor(dim=1)
        child = Tensor(dim=1)
        child.value = np.array([2.0])
        parent.children = [(child, lambda x: 2.0 * np.identity(x[0][0].dim))]
        parent.backward()
    
    def test_backward_triggers_forward_before_grad(self):
        """Test backward calls forward and uses existing leaf values."""
        parent = Tensor(dim=1)
        child = Tensor(dim=1)
        child.value = np.array([3.0])
        parent.children = [(child, lambda x: np.identity(x[0][0].dim))]
        parent.backward()
        
        assert np.allclose(child.value, 3.0)


class TestAddFunction:
    """Test the add() function."""
    
    def test_add_basic_structure(self):
        """Test that add creates proper structure."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = add([a, b])
        
        assert z.dim == 1
        assert len(z.children) == 2
        assert z.children[0][0] is a
        assert z.children[1][0] is b
    
    def test_add_children_count(self):
        """Test add has exactly two children."""
        a = Tensor(dim=3)
        b = Tensor(dim=3)
        z = add([a, b])
        
        assert len(z.children) == 2
    
    def test_add_function_identity_ratios(self):
        """Test that add's ratios are identity matrices."""
        a = Tensor(dim=2)
        b = Tensor(dim=2)
        z = add([a, b])
        ratio_a = z.children[0][1](z.children)
        ratio_b = z.children[1][1](z.children)
        
        assert np.allclose(ratio_a, np.identity(2))
        assert np.allclose(ratio_b, np.identity(2))
    
    def test_add_with_different_dimensions(self):
        """Test add with various tensor dimensions."""
        for dim in [1, 2, 5, 10]:
            a = Tensor(dim=dim)
            b = Tensor(dim=dim)
            z = add([a, b])
            
            assert z.dim == dim
            assert z.children[0][1](z.children).shape == (dim, dim)
            assert z.children[1][1](z.children).shape == (dim, dim)
    
    def test_add_function_computation(self):
        """Test that add's function performs addition."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = add([a, b])
        
        result = z.function([np.array([3.0]), np.array([4.0])])
        assert np.allclose(result, 7.0)
    
    def test_add_function_with_arrays(self):
        """Test add function with multi-element arrays."""
        a = Tensor(dim=3)
        b = Tensor(dim=3)
        z = add([a, b])
        
        result = z.function([np.array([1, 2, 3]), np.array([4, 5, 6])])
        assert np.allclose(result, np.array([5, 7, 9]))


class TestMultFunction:
    """Test the mult() function."""
    
    def test_mult_basic_structure(self):
        """Test that mult creates proper structure."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = mult(a, b)
        
        assert z.dim == 1
        assert len(z.children) == 2
        assert z.children[0][0] is a
        assert z.children[1][0] is b
    
    def test_mult_children_count(self):
        """Test mult has exactly two children."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = mult(a, b)
        
        assert len(z.children) == 2
    
    
    def test_mult_function_computation(self):
        """Test that mult's function performs multiplication."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = mult(a, b)
        
        result = z.function([np.array([3.0]), np.array([4.0])])
        assert np.allclose(result, 12.0)
    
    def test_mult_with_zeros(self):
        """Test mult function with zero values."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = mult(a, b)
        
        result = z.function([np.array([0.0]), np.array([5.0])])
        assert np.allclose(result, 0.0)
    
    def test_mult_with_negative_values(self):
        """Test mult function with negative values."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = mult(a, b)
        
        result = z.function([np.array([-3.0]), np.array([4.0])])
        assert np.allclose(result, -12.0)


class TestScalarMultFunction:
    """Test the scalar_mult() function."""
    
    def test_scalar_mult_basic_structure(self):
        """Test that scalar_mult creates proper structure."""
        x = Tensor(dim=1)
        z = scalar_mult(2.0, x)
        
        assert z.dim == 1
        assert len(z.children) == 1
        assert z.children[0][0] is x
    
    def test_scalar_mult_single_child(self):
        """Test scalar_mult has exactly one child."""
        x = Tensor(dim=5)
        z = scalar_mult(3.0, x)
        
        assert len(z.children) == 1
    
    def test_scalar_mult_zero_scalar(self):
        """Test scalar_mult with zero scalar."""
        x = Tensor(dim=1)
        z = scalar_mult(0.0, x)
        
        result = z.function([np.array([5.0])])
        assert np.allclose(result, 0.0)
    
    def test_scalar_mult_negative_scalar(self):
        """Test scalar_mult with negative scalar."""
        x = Tensor(dim=1)
        z = scalar_mult(-2.5, x)
        
        result = z.function([np.array([4.0])])
        assert np.allclose(result, -10.0)
    
    def test_scalar_mult_identity_scalar(self):
        """Test scalar_mult with scalar = 1."""
        x = Tensor(dim=1)
        z = scalar_mult(1.0, x)
        
        result = z.function([np.array([5.0])])
        assert np.allclose(result, 5.0)
    
    def test_scalar_mult_function_with_arrays(self):
        """Test scalar_mult function with multi-element arrays."""
        x = Tensor(dim=3)
        z = scalar_mult(2.0, x)
        
        result = z.function([np.array([1, 2, 3])])
        assert np.allclose(result, np.array([2, 4, 6]))
    
    def test_scalar_mult_ratio_includes_scalar(self):
        """Test that scalar_mult's ratio includes the scalar factor."""
        x = Tensor(dim=2)
        scalar = 3.5
        z = scalar_mult(scalar, x)
        
        ratio = z.children[0][1](z.children)
        expected = scalar * np.identity(2)
        assert np.allclose(ratio, expected)
    
    def test_scalar_mult_various_scalars(self):
        """Test scalar_mult with various scalar values."""
        x = Tensor(dim=1)
        scalars = [0.1, 1.0, 2.5, -1.0, -5.0, 100.0]
        
        for scalar in scalars:
            z = scalar_mult(scalar, x)
            result = z.function([np.array([2.0])])
            assert np.allclose(result, scalar * 2.0)


class TestLogFunction:
    """Test the log() function."""
    
    def test_log_basic_structure(self):
        """Test that log creates proper structure."""
        x = Tensor(dim=1)
        z = log(x)
        
        assert z.dim == 1
        assert len(z.children) == 1
        assert z.children[0][0] is x
    
    def test_log_single_child(self):
        """Test log has exactly one child."""
        x = Tensor(dim=5)
        z = log(x)
        
        assert len(z.children) == 1
    
    def test_log_function_computation(self):
        """Test that log's function computes natural logarithm."""
        x = Tensor(dim=1)
        z = log(x)
        
        result = z.function([np.array([np.e])])
        assert np.allclose(result, 1.0)
    
    def test_log_function_with_various_values(self):
        """Test log function with various input values."""
        x = Tensor(dim=1)
        z = log(x)
        
        test_values = [1.0, np.e, np.e**2, 0.1, 10.0]
        for value in test_values:
            result = z.function([np.array([value])])
            expected = np.log(value)
            assert np.allclose(result, expected)
    
    def test_log_function_with_arrays(self):
        """Test log function with multi-element arrays."""
        x = Tensor(dim=3)
        z = log(x)
        
        input_arr = np.array([1.0, np.e, np.e**2])
        result = z.function([input_arr])
        expected = np.log(input_arr)
        assert np.allclose(result, expected)


class TestProjectionFunction:
    """Test the project() function."""

    def test_project_basic_structure(self):
        """Test that project creates proper structure."""
        x = Tensor(dim=3)
        z = project(x, 1)

        assert z.dim == 1
        assert len(z.children) == 1
        assert z.children[0][0] is x

    def test_project_function_computation(self):
        """Test that project returns the selected coordinate value."""
        x = Tensor(dim=3)
        x.value = np.array([2.0, 3.0, 4.0])
        z = project(x, 2)

        result = z.function([x.value])
        assert np.allclose(result, np.array([4.0]))

    def test_project_backward_derivative(self):
        """Test backward computes the correct projection derivative."""
        x = Tensor(dim=3)
        x.value = np.array([2.0, 3.0, 4.0])

        z = project(x, 1)
        z.backward()

        assert np.allclose(x.grad, np.array([[0.0, 1.0, 0.0]]))


class TestComposedOperations:
    """Test compositions of multiple operations."""
    
    def test_add_then_scalar_mult(self):
        """Test composing add and scalar_mult operations."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = add([a, b])
        w = scalar_mult(2.0, z)
        
        assert w.dim == 1
        assert len(w.children) == 1
        assert w.children[0][0] is z
    
    def test_scalar_mult_then_log(self):
        """Test composing scalar_mult and log operations."""
        x = Tensor(dim=1)
        z = scalar_mult(1.0, x)
        w = log(z)
        
        assert w.dim == 1
        assert len(w.children) == 1
        assert w.children[0][0] is z
    
    def test_multiple_operations_chain(self):
        """Test chaining multiple operations together."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        z = add([a, b])
        w = scalar_mult(2.0, z)
        v = mult(w, a)
        
        assert v.dim == 1
        assert len(v.children) == 2
    
    def test_deep_computation_graph(self):
        """Test a deeper computation graph."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        c = Tensor(dim=1)
        
        z1 = add([a, b])
        z2 = scalar_mult(0.5, c)
        z3 = mult(z1, z2)
        
        assert z3.dim == 1
        assert len(z3.children) == 2

    def test_deep_computation_graph_derivatives(self):
        """Test backward computes correct derivatives through a deep graph."""
        a = Tensor(dim=1)
        b = Tensor(dim=1)
        c = Tensor(dim=1)
        
        a.value = np.array([3.0])
        b.value = np.array([4.0])
        c.value = np.array([5.0])

        z1 = add([a, b])
        z2 = scalar_mult(2.0, z1)
        z3 = mult(z2, c)
        z3.backward()

        assert np.allclose(a.grad, np.array([10.0]))
        assert np.allclose(b.grad, np.array([10.0]))
        assert np.allclose(c.grad, np.array([14.0]))


class TestDimensionality:
    """Test that operations preserve proper dimensionality."""
    
    def test_all_operations_preserve_dimension(self):
        """Test that all operations preserve tensor dimensions."""
        for dim in [1, 3, 5, 10]:
            a = Tensor(dim=dim)
            b = Tensor(dim=dim)
            x = Tensor(dim=dim)
            
            assert add([a, b]).dim == dim
            assert scalar_mult(2.5, x).dim == dim
    
    def test_operation_outputs_have_zero_values(self):
        """Test that operation outputs have zero-initialized values."""
        a = Tensor(dim=3)
        b = Tensor(dim=3)
        
        z_add = add([a, b])
        z_scalar = scalar_mult(2.0, a)
        z_log = log(a)
        
        assert np.allclose(z_add.value, 0)
        assert np.allclose(z_scalar.value, 0)
        assert np.allclose(z_log.value, 0)
    

class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_very_large_scalars(self):
        """Test scalar_mult with very large scalar values."""
        x = Tensor(dim=1)
        z = scalar_mult(1e10, x)
        result = z.function([np.array([1.0])])
        assert np.allclose(result, 1e10)
    
    def test_very_small_scalars(self):
        """Test scalar_mult with very small scalar values."""
        x = Tensor(dim=1)
        z = scalar_mult(1e-10, x)
        result = z.function([np.array([1.0])])
        assert np.allclose(result, 1e-10)
    
    def test_large_dimensions(self):
        """Test operations with large tensor dimensions."""
        dim = 1000
        a = Tensor(dim=dim)
        b = Tensor(dim=dim)
        
        z = add([a, b])
        assert z.dim == dim
        assert z.value.shape == (dim,)
    
    def test_operations_with_same_tensor(self):
        """Test operations using the same tensor multiple times."""
        a = Tensor(dim=1)
        z = add([a, a])
        
        assert z.children[0][0] is a
        assert z.children[1][0] is a
    
    def test_function_reusability(self):
        """Test that operation functions can be called multiple times."""
        x = Tensor(dim=2)
        z = scalar_mult(3.0, x)
        
        result1 = z.function([np.array([1, 2])])
        result2 = z.function([np.array([3, 4])])
        
        assert np.allclose(result1, np.array([3, 6]))
        assert np.allclose(result2, np.array([9, 12]))
