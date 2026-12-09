from demigrad.tensor import Tensor, full, ones, zeros
from demigrad.tensor_ops import no_grad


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


def test_broadcast_vector():

    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([10], (1,))

    c = a + b

    assert c.shape == (2, 2)
    assert c.tolist() == [11, 12, 13, 14]


def test_broadcast_row():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    c = a + b

    assert c.tolist() == [11, 22, 33, 14, 25, 36]


def test_broadcast_column():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20], (2, 1))

    c = a + b

    assert c.tolist() == [11, 12, 13, 24, 25, 26]


def test_broadcast_multiplication():

    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([10], (1,))

    c = a * b

    assert c.tolist() == [10, 20, 30, 40]


def test_incompatible_broadcast():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([1, 2], (2,))

    import pytest

    with pytest.raises(ValueError):
        a + b

def test_reshape():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    b = a.reshape((3, 2))

    assert b.shape == (3, 2)
    assert b.tolist() == [1, 2, 3, 4, 5, 6]


def test_invalid_reshape():

    import pytest

    a = Tensor([1, 2, 3, 4], (2, 2))

    with pytest.raises(ValueError):
        a.reshape((3, 2))


def test_flatten():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    b = a.flatten()

    assert b.shape == (6,)
    assert b.tolist() == [1, 2, 3, 4, 5, 6]


def test_transpose():

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    b = a.transpose()

    assert b.shape == (3, 2)
    assert b.tolist() == [1, 4, 2, 5, 3, 6]


def test_transpose_square_matrix():

    a = Tensor([1, 2, 3, 4], (2, 2))

    b = a.transpose()

    assert b.tolist() == [1, 3, 2, 4]

def test_matrix_multiplication():

    a = Tensor(
        [1, 2, 3, 4],
        (2, 2)
    )

    b = Tensor(
        [5, 6, 7, 8],
        (2, 2)
    )

    c = a @ b

    assert c.shape == (2, 2)

    assert c.tolist() == [
        19.0,
        22.0,
        43.0,
        50.0
    ]


def test_matrix_multiplication_non_square():

    a = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    b = Tensor(
        [7, 8, 9, 10, 11, 12],
        (3, 2)
    )

    c = a @ b

    assert c.shape == (2, 2)

    assert c.tolist() == [
        58.0,
        64.0,
        139.0,
        154.0
    ]


def test_invalid_matrix_multiplication():

    import pytest

    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([1, 2, 3, 4], (2, 2))

    with pytest.raises(ValueError):
        a @ b

def test_tensor_relu():

    a = Tensor([-2, -1, 0, 1, 2], (5,))

    b = a.relu()

    assert b.tolist() == [0, 0, 0, 1, 2]


def test_tensor_sigmoid():

    a = Tensor([0], (1,))

    b = a.sigmoid()

    assert abs(b.tolist()[0] - 0.5) < 1e-6


def test_tensor_tanh():

    a = Tensor([0], (1,))

    b = a.tanh()

    assert abs(b.tolist()[0]) < 1e-6


def test_tensor_exp():

    a = Tensor([0, 1], (2,))

    b = a.exp()

    assert abs(b.tolist()[0] - 1.0) < 1e-6
    assert abs(b.tolist()[1] - 2.718281828) < 1e-6


def test_tensor_log():

    a = Tensor([1, 2.718281828], (2,))

    b = a.log()

    assert abs(b.tolist()[0]) < 1e-6
    assert abs(b.tolist()[1] - 1.0) < 1e-6


def test_tensor_softmax():

    a = Tensor([2, 1, 0], (3,))

    b = a.softmax()

    values = b.tolist()

    assert abs(sum(values) - 1.0) < 1e-6
    assert values[0] > values[1] > values[2]


def test_tensor_softmax_2d():
    a = Tensor([2.0, 1.0, 0.0, 0.0, 1.0, 2.0], (2, 3))
    b = a.softmax()

    assert b.shape == (2, 3)
    values = b.tolist()
    assert abs(sum(values[:3]) - 1.0) < 1e-6
    assert abs(sum(values[3:]) - 1.0) < 1e-6
    assert values[0] > values[1] > values[2]
    assert values[5] > values[4] > values[3]


def test_improved_indexing_and_slicing():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    # Negative indexing
    assert a[-1, -1] == 6
    assert a[-2, 1] == 2

    # Partial indexing and slicing
    row1 = a[1]
    assert row1.shape == (3,)
    assert row1.tolist() == [4, 5, 6]

    col1 = a[:, 1]
    assert col1.shape == (2,)
    assert col1.tolist() == [2, 5]

    sub = a[0:2, 1:]
    assert sub.shape == (2, 2)
    assert sub.tolist() == [2, 3, 5, 6]

    # Slice assignment
    a[0, :] = [10, 20, 30]
    assert a[0].tolist() == [10, 20, 30]


def test_tensor_creation_helpers_and_reshape_infer():
    z = zeros((2, 3))
    o = ones((2, 2))
    f = full((1, 3), 7.5)
    assert z.tolist() == [0.0] * 6
    assert o.tolist() == [1.0] * 4
    assert f.tolist() == [7.5, 7.5, 7.5]

    r = z.reshape((-1, 2))
    assert r.shape == (3, 2)
    assert r.T.shape == (2, 3)


def test_additional_tensor_ops_and_no_grad():
    a = Tensor([-4.0, 0.0, 9.0], (3,))
    assert a.abs().tolist() == [4.0, 0.0, 9.0]
    assert a.clamp(min_val=-1.0, max_val=5.0).tolist() == [-1.0, 0.0, 5.0]

    b = Tensor([4.0, 9.0], (2,))
    assert b.sqrt().tolist() == [2.0, 3.0]

    x = Tensor([2.0, 3.0], (2,), requires_grad=True)
    with no_grad():
        y = (x * 2.0).sum()
    assert y.requires_grad is False
    assert y._prev == set()


def test_tensor_error_handling_edge_cases():
    import pytest

    a = Tensor([1.0, 2.0, 3.0, 4.0], (2, 2))

    with pytest.raises(TypeError):
        _ = a + "invalid"
    with pytest.raises(IndexError):
        _ = a[0, 0, 0]
    with pytest.raises(ValueError):
        _ = a.reshape((-1, -1))
    with pytest.raises(ValueError):
        _ = Tensor([-1.0], (1,)).sqrt()
    with pytest.raises(ValueError):
        _ = a.clamp(min_val=5.0, max_val=1.0)