# crabograd

A lightweight reverse-mode automatic differentiation library built on
[`ndarray`](https://crates.io/crates/ndarray). It supports **higher-order derivatives** out of the box —
gradients are themselves nodes on the computation graph, so you can call
`.backward()` repeatedly for second (or higher) order differentiation.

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
