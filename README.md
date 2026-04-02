# crabograd

A lightweight reverse-mode automatic differentiation library with a
pluggable backend system. It supports **higher-order derivatives** out of
the box — gradients are themselves nodes on the computation graph, so you
can call `.backward()` repeatedly for second (or higher) order
differentiation. Ships with a CPU backend
([`ndarray`](https://crates.io/crates/ndarray)) and an optional GPU backend
powered by [CubeCL](https://github.com/tracel-ai/cubecl).

## Features

* **Scalars and N-d arrays** — create values with `Value::scalar` or
  `Value::from_array` and mix them freely in expressions.
* **Standard arithmetic** — `+`, `-`, `*`, `/` between `Value`s, references,
  or raw scalars.
* **Unary ops** — `pow`, `exp`, `log`, `relu`, `sigmoid`, `tanh_val`.
* **Reductions** — `sum`, `mean`, `min_val`, `max_val`.
* **Higher-order derivatives** — gradient nodes live on the tape, so a
  second `.backward()` differentiates through the gradient computation
  itself.
* **Selective gradient tracking** — call `.no_grad()` to
  exclude constants/data from the gradient tape.
* **Ergonomic gradient access** — `gradients` computes
  and extracts derivatives for one or more parameters in a single call.
* **GPU acceleration** — optional CubeCL backend runs ops on Metal,
  Vulkan, WebGPU, or CUDA. Enable with the `gpu-wgpu` or `gpu-cuda`
  feature.
* **Extensible backends** — computation is abstracted behind a `Backend`
  trait, so you can plug in your own runtime.

## Quick start

### First-order derivative

```rust
use crabograd::{Value, GradientError};

fn main() -> Result<(), GradientError> {
    let x = Value::scalar(3.0_f64);
    let y = x.pow(2.0) + x.exp(); // y = x² + eˣ
    // dy/dx = 2x + eˣ  →  6 + e³ ≈ 26.086
    let dy_dx = y.gradients(&x)?.unwrap().as_scalar();
    assert!((dy_dx - (6.0 + 3.0_f64.exp())).abs() < 1e-8);
    Ok(())
}
```

### Second-order derivative

Because gradients are `Value` nodes themselves, you can differentiate again:

```rust
use crabograd::{Value, GradientError};

fn main() -> Result<(), GradientError> {
    let x = Value::scalar(2.0_f64);
    let y = x.pow(3.0); // y = x³

    // First derivative: dy/dx = 3x² = 12
    y.backward()?;
    let dy_dx = x.grad().unwrap();
    assert!((dy_dx.as_scalar() - 12.0).abs() < 1e-8);

    // Second derivative: d²y/dx² = 6x = 12
    dy_dx.backward()?;
    let d2y_dx2 = x.grad().unwrap();
    assert!((d2y_dx2.as_scalar() - 12.0).abs() < 1e-8);

    // Third derivative: d³y/dx³ = 6
    d2y_dx2.backward()?;
    assert!((x.grad_as_scalar() - 6.0).abs() < 1e-8);
    Ok(())
}
```

### Least-squares regression

A simple example computing parameter gradients for a linear model:

```rust
use ndarray::array;
use crabograd::{Value, GradientError};

fn main() -> Result<(), GradientError> {
    // Data: y = 2x + 1
    let xs = Value::from_array(array![1.0_f64, 2.0, 3.0, 4.0].into_dyn()).no_grad();
    let ys = Value::from_array(array![3.0_f64, 5.0, 7.0, 9.0].into_dyn()).no_grad();

    // Parameters (initialised to zero)
    let w = Value::scalar(0.0_f64);
    let b = Value::scalar(0.0_f64);

    // Forward pass: MSE loss
    let pred = &w * &xs + &b;
    let loss = (pred - &ys).pow(2.0).mean();

    // Compute gradients for both parameters at once
    let (dw, db) = loss.gradients((&w, &b))?;

    let dw = dw.unwrap().as_scalar();
    let db = db.unwrap().as_scalar();

    assert!((dw - (-35.0)).abs() < 1e-10);
    assert!((db - (-12.0)).abs() < 1e-10);
    Ok(())
}
```

## GPU acceleration

crabograd supports GPU-accelerated evaluation via
[CubeCL](https://github.com/tracel-ai/cubecl). All element-wise ops,
reductions, and backward helpers run as GPU kernels with shared-memory tree
reductions for `sum`, `min`, and `max`.

Enable it with a Cargo feature flag:

```toml
# Metal / Vulkan / WebGPU (via wgpu)
crabograd = { version = "0.1", features = ["gpu-wgpu"] }

# Native NVIDIA CUDA
crabograd = { version = "0.1", features = ["gpu-cuda"] }
```

Then create a GPU-backed `Value`:

```rust,ignore
use crabograd::cubecl_backend::WgpuBackend;
use crabograd::Value;

let backend = WgpuBackend::init_default();
let x = Value::scalar_on(&backend, 3.0_f32);
let y = x.pow(2.0) + x.exp();
```

### Extensible backend system

Computation in crabograd is abstracted behind a `Backend` trait that defines
array storage, element-wise ops, reductions, and backward helpers. The default
`NdarrayBackend` runs on the CPU with `ndarray`; `CubeclBackend` adds GPU
support. You can implement `Backend` for your own type to target other runtimes
(e.g. a distributed backend, a TPU runtime, or a custom FPGA accelerator) —
the autodiff engine, graph, and higher-order derivative machinery all work
unchanged.
