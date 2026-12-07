from demigrad.tensor import Tensor


def test_tensor_creation():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    assert a.shape == (2, 3)
    assert a.ndim == 2
    assert a.size == 6


def test_tensor_indexing():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    assert a[0, 0] == 1
    assert a[0, 1] == 2
    assert a[1, 2] == 6


def test_tensor_modification():

    a = Tensor([1, 2, 3, 4], (2, 2))

    a[0, 1] = 99

    assert a[0, 1] == 99


def test_tensor_tolist():

    a = Tensor([1, 2, 3, 4], (2, 2))

    assert a.tolist() == [1, 2, 3, 4]


def test_tensor_repr():

    a = Tensor([1, 2, 3, 4], (2, 2))

    assert "Tensor" in repr(a)

def test_tensor_addition():

    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    c = a + b

    assert c.tolist() == [6, 8, 10, 12]


def test_tensor_subtraction():

    a = Tensor([5, 6, 7, 8], (2, 2))
    b = Tensor([1, 2, 3, 4], (2, 2))

    c = a - b

    assert c.tolist() == [4, 4, 4, 4]


def test_tensor_multiplication():

    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    c = a * b

    assert c.tolist() == [5, 12, 21, 32]


def test_tensor_division():

    a = Tensor([10, 20, 30, 40], (2, 2))
    b = Tensor([2, 4, 5, 8], (2, 2))

    c = a / b

    assert c.tolist() == [5, 5, 6, 5]


def test_tensor_scalar_addition():

    a = Tensor([1, 2, 3, 4], (2, 2))

    c = a + 10

    assert c.tolist() == [11, 12, 13, 14]


def test_tensor_scalar_multiplication():

    a = Tensor([1, 2, 3, 4], (2, 2))

    c = a * 3

    assert c.tolist() == [3, 6, 9, 12]