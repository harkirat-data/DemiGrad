# DemiGrad

**A lightweight deep learning framework built from scratch in pure Python** — implementing strided tensor storage, multi-dimensional broadcasting, reverse-mode automatic differentiation, neural network layers, loss functions, optimizers, training loops, and numerical gradient verification without PyTorch or TensorFlow.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/Tests-150%20Passed-brightgreen)
![Dependencies](https://img.shields.io/badge/DL%20Dependencies-None%20(Pure%20Python)-orange)

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Autograd & Training Flow](#autograd--training-flow)
- [Project Structure](#project-structure)
- [Installation & Testing](#installation--testing)
- [Mathematical Foundations](#mathematical-foundations)
- [Usage Examples](#usage-examples)
- [Experiments & Training Graphs](#experiments--training-graphs)
- [Limitations & Future Work](#limitations--future-work)

---

## Architecture Overview

DemiGrad is organized into clean, educational layers where each layer builds directly on the primitives below it:

```mermaid
flowchart TB
    subgraph L4["Training & Experiments Layer"]
        TR["training.py<br/>iter_batches · train_step · train · evaluate · accuracy"]
        EX["examples/<br/>linear_regression · xor_nn · digits_classification"]
        VZ["experiments/visualize.py<br/>Matplotlib Loss & Fit Plots"]
    end

    subgraph L3["Neural Network API"]
        MD["modules.py<br/>Parameter · Module · Linear · Sequential · ReLU · Sigmoid · Tanh"]
        LS["losses.py<br/>MSELoss · BCELoss · CrossEntropyLoss"]
        OP["optimizers.py<br/>SGD · Momentum · Adam · StepLR"]
    end

    subgraph L2["Tensor & Autograd Engine"]
        TN["tensor.py<br/>Tensor · slicing · reshape · transpose · backward · zero_grad"]
        TO["tensor_ops.py<br/>broadcasting · elementwise · matmul · activations · reductions · no_grad"]
        GC["grad_check.py<br/>numerical_gradient · check_gradients"]
    end

    subgraph L1["Storage & Scalar Foundations"]
        TD["tensor_data.py<br/>Flat _storage · strides · index_to_position"]
        SC["scalar.py & operators.py<br/>Scalar autograd engine & math primitives"]
    end

    L4 --> L3
    L3 --> L2
    L2 --> L1
```

---

## Autograd & Training Flow

### Reverse-Mode Computation Graph
Every differentiable tensor operation records parent references (`_prev`) and a local closure (`_backward`) during the forward pass. Calling `.backward()` constructs a topological ordering of the graph and propagates gradients in reverse order:

```mermaid
flowchart LR
    X["x (Tensor)"] --> M["matmul (x @ W)"]
    W["W (Parameter)"] --> M
    M --> A["add (+ b)"]
    B["b (Parameter)"] --> A
    A --> ACT["activation (Tanh / ReLU)"]
    ACT --> LOSS["Loss (MSE / BCE / CE)"]

    LOSS -. "1. seed grad = 1.0" .-> ACT
    ACT -. "2. local chain rule" .-> A
    A -. "3. unbroadcast to b" .-> B
    A -. "3. upstream grad" .-> M
    M -. "4. dL/dW = x^T @ G" .-> W
    M -. "4. dL/dx = G @ W^T" .-> X
```

### Training Step Lifecycle

```mermaid
sequenceDiagram
    participant Loop as train_epoch()
    participant Opt as Optimizer (SGD / Adam)
    participant Mod as Sequential / Module
    participant Loss as Loss Function
    participant Graph as Autograd Engine

    Loop->>Mod: model.train()
    Loop->>Opt: optimizer.zero_grad()
    Loop->>Mod: predictions = model(x_batch)
    Mod-->>Loss: forward tensor output
    Loss-->>Graph: scalar loss = loss_fn(predictions, y_batch)
    Loop->>Graph: loss.backward()
    Graph-->>Mod: accumulates gradients into param.grad
    Loop->>Opt: optimizer.step()
    Opt-->>Mod: updates param._tensor_data._storage in place
```

---

## Project Structure

| Module / Directory | Responsibility |
| :--- | :--- |
| [DemiGrad/demigrad/\_\_init\_\_.py](DemiGrad/demigrad/__init__.py) | Public package exports (`Tensor`, `Module`, losses, optimizers, training helpers) |
| [DemiGrad/demigrad/scalar.py](DemiGrad/demigrad/scalar.py) | Scalar-valued autograd engine (`Scalar`) for foundational learning |
| [DemiGrad/demigrad/operators.py](DemiGrad/demigrad/operators.py) | Low-level scalar math functions and derivative helpers |
| [DemiGrad/demigrad/tensor_data.py](DemiGrad/demigrad/tensor_data.py) | Flat list `_storage`, row-major stride calculation, and coordinate mapping |
| [DemiGrad/demigrad/tensor_ops.py](DemiGrad/demigrad/tensor_ops.py) | Broadcasting, elementwise math, `matmul`, activations, `softmax`, axis reductions, `no_grad` |
| [DemiGrad/demigrad/tensor.py](DemiGrad/demigrad/tensor.py) | User-facing `Tensor` API, negative/slice indexing, `reshape`, `transpose`, `backward()`, `zero_grad()` |
| [DemiGrad/demigrad/modules.py](DemiGrad/demigrad/modules.py) | `Parameter`, `Module`, `Linear`, `Sequential`, `ReLU`, `Sigmoid`, `Tanh` |
| [DemiGrad/demigrad/losses.py](DemiGrad/demigrad/losses.py) | `MSELoss`, `BCELoss`, `CrossEntropyLoss` and functional equivalents |
| [DemiGrad/demigrad/optimizers.py](DemiGrad/demigrad/optimizers.py) | `Optimizer`, `SGD` (with momentum), `Adam`, and `StepLR` |
| [DemiGrad/demigrad/training.py](DemiGrad/demigrad/training.py) | `iter_batches`, `accuracy`, `train_step`, `train_epoch`, `evaluate`, `train` |
| [DemiGrad/demigrad/grad_check.py](DemiGrad/demigrad/grad_check.py) | Central finite-difference `numerical_gradient` and `check_gradients` |
| [DemiGrad/examples/](DemiGrad/examples/) | Runnable end-to-end scripts (`linear_regression.py`, `xor_nn.py`, `digits_classification.py`) |
| [DemiGrad/experiments/](DemiGrad/experiments/) | Plotting utilities ([visualize.py](DemiGrad/experiments/visualize.py)) and generated PNG graphs |
| [DemiGrad/tests/](DemiGrad/tests/) | 150 unit, numerical gradient, audit regression, and integration tests |

---

## Installation & Testing

1. **Clone the repository**
   ```bash
   git clone https://github.com/harkirat-data/DemiGrad.git
   cd DemiGrad/DemiGrad
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(DemiGrad's core engine uses pure Python; `pytest` and `matplotlib` are used for testing and plotting.)*

4. **Run the complete test suite**
   ```bash
   pytest -v
   ```
   All **150 tests** pass, including independent numerical gradient checks across elementwise ops, multi-dimensional broadcasting, matrix multiplication, slicing, reductions, activations, and losses.

---

## Mathematical Foundations

### 1. Reverse-Mode Differentiation & Graph Accumulation
For a scalar loss $L$ and an operation $y = f(x)$, the local backward closure computes the vector-Jacobian product:

$$\frac{\partial L}{\partial x} = \sum_{y \in \text{consumers}(x)} \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

`Tensor.backward()` clears non-leaf intermediate gradients before traversing the graph in reverse topological order, accumulating gradients into leaf nodes (`_prev = ∅`) across branches and repeated `.backward()` calls.

### 2. Multi-Dimensional Broadcasting
Shapes are aligned right-to-left; two dimensions are compatible if they are equal or one is `1`. During backward propagation, gradients for each broadcasted coordinate sum into the corresponding input position:

$$\frac{\partial L}{\partial A_{i}} = \sum_{j:\,\text{broadcast}(j)=i} \frac{\partial L}{\partial Y_{j}}$$

### 3. Matrix Multiplication
For $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$, $C = A B \in \mathbb{R}^{M \times N}$, and upstream gradient $G = \frac{\partial L}{\partial C}$:

$$\frac{\partial L}{\partial A} = G B^T, \qquad \frac{\partial L}{\partial B} = A^T G$$

### 4. Loss Functions & Numerical Stability
- **Mean Squared Error (`MSELoss`)**:
  $$L_{\text{MSE}}(\hat{y}, y) = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)^2, \qquad \frac{\partial L}{\partial \hat{y}_i} = \frac{2}{N}(\hat{y}_i - y_i)$$

- **Binary Cross Entropy (`BCELoss`)**:
  Predictions are validated in $[0, 1]$ (rejecting `NaN`/`inf` and out-of-range values) and clamped internally to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-12}$) to avoid $\log(0)$:
  $$L_{\text{BCE}}(\hat{y}, y) = -\frac{1}{N}\sum_{i=1}^N \left[y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i)\right], \qquad \frac{\partial L}{\partial \hat{y}_i} = \frac{\hat{y}_i - y_i}{N \hat{y}_i (1 - \hat{y}_i)}$$

- **Cross Entropy (`CrossEntropyLoss`)**:
  Combines log-softmax and negative log-likelihood using max-logit shifting ($m = \max_j z_j$) for numerical stability:
  $$p_j = \frac{e^{z_j - m}}{\sum_k e^{z_k - m}}, \qquad \frac{\partial L}{\partial z_{i,j}} = \frac{1}{B}\left(\left(\sum_k t_{i,k}\right) p_{i,j} - t_{i,j}\right)$$

### 5. Optimizers
- **SGD with Momentum**:
  $$v_t = \mu v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta v_t$$

- **Adam (Adaptive Moment Estimation)**:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

---

## Usage Examples

### Tensor Operations, Slicing & Numerical Gradient Checking
```python
from demigrad import Tensor, check_gradients, no_grad

x = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), requires_grad=True)

# Slicing, axis reductions, and transpose preserve autograd
y = (x[:, 1:].mean(axis=0, keepdims=True) ** 2).sum()
y.backward()
print("x.grad:", x.grad.tolist())

# Verify analytical gradients against finite differences
assert check_gradients(lambda t: (t[-1, ::-1].reshape((3, 1)).T * 2.0).sum(), x)

# Disable graph construction during inference
with no_grad():
    out = x.relu().sum()
    assert out.requires_grad is False
```

### Training a Neural Network
```python
from demigrad import Adam, BCELoss, Linear, Sequential, Sigmoid, Tanh, Tensor, evaluate, train

x = Tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], (4, 2))
y = Tensor([0.0, 1.0, 1.0, 0.0], (4, 1))

model = Sequential(
    Linear(2, 6),
    Tanh(),
    Linear(6, 1),
    Sigmoid(),
)

optimizer = Adam(model.parameters(), lr=0.05)
loss_fn = BCELoss()

history = train(model, optimizer, loss_fn, x, y, epochs=300, shuffle=False)
metrics = evaluate(model, loss_fn, x, y, include_accuracy=True)
print(metrics)  # {'loss': 0.0010..., 'accuracy': 1.0}
```

---

## Experiments & Training Graphs

Run any of the included scripts from the `DemiGrad` project directory (`demigrad` package root):

```bash
python examples/linear_regression.py
python examples/xor_nn.py
python examples/digits_classification.py
```

### 1. Linear Regression from Scratch (`DemiGrad/examples/linear_regression.py`)
Trains `Linear(1, 1)` with `SGD(lr=0.05)` and `MSELoss` on 40 synthetic noisy points ($y = 2.5x - 1.2 + \epsilon$, 80/20 train/test split):
- **Learned Weight**: `2.5397` *(true: `2.5000`)*
- **Learned Bias**: `-1.2254` *(true: `-1.2000`)*
- **Test MSE Loss**: `0.016154`

| Training & Validation Loss | Fitted Regression Line |
| :---: | :---: |
| ![Linear Regression Loss](DemiGrad/experiments/linear_regression_loss.png) | ![Linear Regression Fit](DemiGrad/experiments/linear_regression_fit.png) |

---

### 2. XOR Non-Linear Neural Network (`DemiGrad/examples/xor_nn.py`)
Trains `Sequential(Linear(2, 6), Tanh(), Linear(6, 1), Sigmoid())` with `Adam(lr=0.05)` and `BCELoss` for 300 epochs:
- **Final BCE Loss**: `0.001021`
- **Classification Accuracy**: `100.0%` (`(0,0)->0.0001`, `(0,1)->0.9987`, `(1,0)->0.9988`, `(1,1)->0.0014`)

![XOR Training Loss](DemiGrad/experiments/xor_loss.png)

---

### 3. 5×5 Digit Classification (`DemiGrad/examples/digits_classification.py`)
Trains `Sequential(Linear(25, 16), ReLU(), Linear(16, 5))` with `CrossEntropyLoss`, `Adam(lr=0.03)`, and `StepLR` on a self-contained noisy 5×5 pixel digit dataset (`0`–`4`, 60 train / 30 test samples):
- **Train Loss / Accuracy**: `0.0001` / `100.0%`
- **Test Loss / Accuracy**: `0.0002` / `100.0%`

![Digits Classification Loss](DemiGrad/experiments/digits_loss.png)

---

## Limitations & Future Work

### Current Limitations
- **Pure-Python Speed**: Tensor storage uses flat Python lists and loops rather than C/NumPy kernels, so large datasets such as full 60,000-image 28×28 MNIST are too slow for pure-Python execution.
- **2D Matrix Operations**: `matmul` and `transpose` currently support 2D tensors only (no batched 3D+ matmul).
- **Reduction & Slice Scope**: `sum` and `mean` support `axis=None` or a single integer axis (not tuple-of-axes reductions); empty slices (`x[1:1]`) are rejected because `TensorData` enforces positive dimensions.
- **Layer & Regularization Coverage**: `Conv2D`, `Dropout`, `BatchNorm`, weight decay, and `state_dict()` checkpoint serialization are not implemented yet.

### Future Improvements
- Optional NumPy/C backend for vectorized matrix multiplication and large-scale datasets.
- Batched N-D `matmul`, `Conv2D`, `MaxPool2D`, `Dropout`, and `BatchNorm`.
- Weight decay in `SGD`/`Adam` and model weight save/load utilities.
