# my-micrograd

A from-scratch implementation of [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd) — a tiny scalar-valued autograd engine and neural network library.

## What it does

The project builds automatic differentiation from first principles. At its core is a `Value` class that tracks every arithmetic operation in a computation graph, then performs reverse-mode differentiation (backpropagation) to compute gradients through the entire graph.

On top of the engine sits a minimal neural network API: `Neuron`, `Layer`, and `MLP`, all expressed purely in terms of `Value` objects.

## Project structure

```
src/micrograd/
├── __init__.py
├── engine.py    # Value class with autograd (+, *, **, relu, tanh, exp, backward)
└── nn.py        # Module, Neuron, Layer, MLP
test/
└── test_engine.py    # Gradient checks against PyTorch
notebooks/
├── walkthrough.ipynb    # Step-by-step micrograd walkthrough
├── demo.ipynb           # Training demo
└── trace_graph.ipynb    # Computation graph visualization
```

## Quick start

Requires Python ≥3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest test/
```

## Usage

```python
from micrograd.engine import Value
from micrograd.nn import MLP

# Autograd on scalars
a = Value(-4.0)
b = Value(2.0)
c = a * b + b**3
c.backward()
print(a.grad, b.grad)  # 2.0, 8.0

# Build a neural network
mlp = MLP(3, [4, 4, 1])  # 3 inputs, two hidden layers of 4, 1 output
y_pred = mlp([1.0, -2.0, 0.5])
```

## Supported operations

- Arithmetic: `+`, `-`, `*`, `/`, `**`
- Activations: `relu`, `tanh`, `exp`
- Gradient accumulation across multiple paths in the graph

## Testing

Tests verify forward and backward passes against PyTorch to confirm numerical correctness.
