# DemiGrad

An educational deep learning framework built from scratch in pure Python — implementing strided tensor storage, broadcasting, reverse-mode automatic differentiation, neural network modules, loss functions, optimizers, and training utilities without PyTorch or TensorFlow.

---

## Architecture

```text
DemiGrad/
├── demigrad/
│   ├── __init__.py       # Public framework exports
│   ├── operators.py      # Low-level scalar math helpers and derivatives
│   ├── scalar.py         # Scalar-valued autograd engine (Scalar)
│   ├── tensor_data.py    # Flat list storage, strides, and index mapping (TensorData)
│   ├── tensor_ops.py     # Elementwise ops, broadcasting, matmul, activations, reductions, no_grad
│   ├── tensor.py         # User-facing Tensor class, slicing, reshaping, and autograd backward()
│   ├── modules.py        # Parameter, Module, Linear, Sequential, ReLU, Sigmoid, Tanh
│   ├── losses.py         # MSELoss, BCELoss, CrossEntropyLoss (+ functional forms)
│   ├── optimizers.py     # Optimizer, SGD (with momentum), Adam, StepLR
│   ├── training.py       # iter_batches, accuracy, train_step, train_epoch, evaluate, train
│   └── grad_check.py     # Central-difference numerical gradient checking
├── examples/
│   ├── linear_regression.py
│   ├── xor_nn.py
│   └── digits_classification.py
├── experiments/
│   ├── visualize.py
│   └── *.png             # Generated training loss and fit visualizations
└── tests/                # Comprehensive pytest test suite
```

### Design Layers
1. **Storage & Indexing (`tensor_data.py`)**: Represents multi-dimensional tensors over a flat Python `list` (`_storage`) with row-major `strides` computed from `shape`.
2. **Operations & Autograd (`tensor_ops.py`, `tensor.py`)**: Every tensor operation records `_prev` parent references and a local `_backward()` closure. Calling `.backward()` runs a topological sort over the computation graph and propagates gradients in reverse order.
3. **Neural Network API (`modules.py`, `losses.py`, `optimizers.py`, `training.py`)**: Composable `Module` layers, numerically stable loss functions, stateful optimizers updating parameter storage in place, and clean training/evaluation loops.

---

## Installation

1. Clone the repository and enter the project directory:
   ```bash
   git clone https://github.com/harkirat-data/DemiGrad.git
   cd DemiGrad
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the test suite:
   ```bash
   pytest
   ```

---

## Mathematical Foundations

### 1. Reverse-Mode Automatic Differentiation (Chain Rule)
For a scalar loss $L$ depending on intermediate nodes $y = f(x)$, the local gradient at each operation multiplies the incoming upstream gradient $\frac{\partial L}{\partial y}$ by the local Jacobian:
$$\frac{\partial L}{\partial x} = \sum_{y \in \text{consumers}(x)} \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$
`Tensor.backward()` builds a topological ordering of `_prev` dependencies and executes each node's `_backward()` closure in reverse topological order, accumulating gradients when a tensor feeds multiple branches.

### 2. Broadcasting & Unbroadcasting
Two shapes are aligned from right to left; dimensions match if they are equal or one of them is `1`. During backward propagation, gradients for a broadcasted input are summed over all output coordinates that map to the same input coordinate.

### 3. Matrix Multiplication
For $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$ with output $C = A B \in \mathbb{R}^{m \times n}$ and upstream gradient $G = \frac{\partial L}{\partial C}$:
$$\frac{\partial L}{\partial A} = G B^T, \qquad \frac{\partial L}{\partial B} = A^T G$$

### 4. Loss Functions
- **Mean Squared Error (MSE)**:
  $$L_{\text{MSE}}(\hat{y}, y) = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)^2, \qquad \frac{\partial L}{\partial \hat{y}_i} = \frac{2}{N}(\hat{y}_i - y_i)$$
- **Binary Cross Entropy (BCE)**:
  $$L_{\text{BCE}}(\hat{y}, y) = -\frac{1}{N} \sum_{i=1}^N \left[y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i)\right]$$
  Predictions are clamped to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-12}$) for numerical safety.
- **Cross Entropy (Log-Softmax + NLL)**:
  For logit vector $z$ shifted by $m = \max_j z_j$, probabilities are $p_j = \frac{e^{z_j - m}}{\sum_k e^{z_k - m}}$, giving the combined gradient averaged across a batch of size $B$:
  $$\frac{\partial L}{\partial z_{i,j}} = \frac{1}{B}(p_{i,j} - t_{i,j})$$

### 5. Optimizers
- **SGD with Momentum**:
  $$v_t = \mu v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta v_t$$
- **Adam**:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

---

## Usage Examples

### Autograd & Numerical Gradient Check
```python
from demigrad import Tensor, check_gradients

x = Tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)
y = (x ** 2 + 3.0 * x).sum()
y.backward()
print(x.grad.tolist())  # [5.0, 7.0, 9.0]

assert check_gradients(lambda t: (t ** 2 + 3.0 * t).sum(), x)
```

### Training a Neural Network (XOR)
```python
from demigrad import Adam, BCELoss, Linear, Sequential, Sigmoid, Tanh, Tensor, evaluate, train

x = Tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], (4, 2))
y = Tensor([0.0, 1.0, 1.0, 0.0], (4, 1))

model = Sequential(Linear(2, 6), Tanh(), Linear(6, 1), Sigmoid())
optimizer = Adam(model.parameters(), lr=0.05)
loss_fn = BCELoss()

history = train(model, optimizer, loss_fn, x, y, epochs=300, shuffle=False)
metrics = evaluate(model, loss_fn, x, y, include_accuracy=True)
print(metrics)  # {'loss': ..., 'accuracy': 1.0}
```

### Running Included Experiments
```bash
python examples/linear_regression.py
python examples/xor_nn.py
python examples/digits_classification.py
```
Generated loss and regression plots are saved under `experiments/`.

---

## Limitations & Future Improvements

### Current Limitations
- **Performance**: Tensor computations execute over pure Python lists and loops rather than C/NumPy/GPU kernels, making large datasets (such as full 60,000-image 28×28 MNIST) slow.
- **2D Matrix Multiplication Only**: `matmul` currently supports 2D tensors (`(M, K) @ (K, N)`), not batched 3D+ matrix multiplication.
- **Layer Coverage**: Currently includes `Linear`, `ReLU`, `Sigmoid`, `Tanh`, and `Sequential`; convolutional layers, `Dropout`, `BatchNorm`, and `LayerNorm` are not implemented yet.
- **Reductions & Slicing**: `sum` and `mean` support `axis=None` or a single integer axis (not tuples of axes); empty slices (`x[1:1]`) are disallowed because `TensorData` requires positive dimensions.
- **No Model Serialization**: Saving/loading `state_dict` weights to disk is not implemented yet.

### Future Improvements
- Optional NumPy/C backend for vectorized matrix operations and faster training on full MNIST/CIFAR datasets.
- Batched N-D `matmul`, `Conv2D`, `MaxPool2D`, `Dropout`, and `BatchNorm`.
- Weight decay (L2 regularization) in `SGD`/`Adam` and model checkpoint `state_dict()` save/load helpers.
