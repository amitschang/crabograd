//! # crabograd
//!
//! A lightweight reverse-mode automatic differentiation library built on
//! [`ndarray`]. It supports **higher-order derivatives** out of the box —
//! gradients are themselves nodes on the computation graph, so you can call
//! `.backward()` repeatedly for second (or higher) order differentiation.
//!
//! ## Features
//!
//! * **Scalars and N-d arrays** — create values with [`Value::scalar`] or
//!   [`Value::from_array`] and mix them freely in expressions.
//! * **Standard arithmetic** — `+`, `-`, `*`, `/` between `Value`s, references,
//!   or raw scalars.
//! * **Unary ops** — [`pow`](Value::pow), [`exp`](Value::exp),
//!   [`log`](Value::log), [`relu`](Value::relu), [`sigmoid`](Value::sigmoid),
//!   [`tanh_val`](Value::tanh_val).
//! * **Reductions** — [`sum`](Value::sum), [`mean`](Value::mean),
//!   [`min_val`](Value::min_val), [`max_val`](Value::max_val).
//! * **Higher-order derivatives** — gradient nodes live on the tape, so a
//!   second `.backward()` differentiates through the gradient computation
//!   itself.
//! * **Selective gradient tracking** — call [`.no_grad()`](Value::no_grad) to
//!   exclude constants/data from the gradient tape.
//! * **Ergonomic gradient access** — [`gradients`](Value::gradients) computes
//!   and extracts derivatives for one or more parameters in a single call.
//!
//! ## Quick start
//!
//! ### First-order derivative
//!
//! ```
//! use crabograd::{Value, GradientError};
//!
//! # fn main() -> Result<(), GradientError> {
//! let x = Value::scalar(3.0_f64);
//! let y = x.pow(2.0) + x.exp(); // y = x² + eˣ
//! // dy/dx = 2x + eˣ  →  6 + e³ ≈ 26.086
//! let dy_dx = y.gradients(&x)?.unwrap().as_scalar();
//! assert!((dy_dx - (6.0 + 3.0_f64.exp())).abs() < 1e-8);
//! # Ok(())
//! # }
//! ```
//!
//! ### Second-order derivative
//!
//! Because gradients are `Value` nodes themselves, you can differentiate again:
//!
//! ```
//! use crabograd::{Value, GradientError};
//!
//! # fn main() -> Result<(), GradientError> {
//! let x = Value::scalar(2.0_f64);
//! let y = x.pow(3.0); // y = x³
//!
//! // First derivative: dy/dx = 3x² = 12
//! y.backward()?;
//! let dy_dx = x.grad().unwrap();
//! assert!((dy_dx.as_scalar() - 12.0).abs() < 1e-8);
//!
//! // Second derivative: d²y/dx² = 6x = 12
//! dy_dx.backward()?;
//! let d2y_dx2 = x.grad().unwrap();
//! assert!((d2y_dx2.as_scalar() - 12.0).abs() < 1e-8);
//!
//! // Third derivative: d³y/dx³ = 6
//! d2y_dx2.backward()?;
//! assert!((x.grad_as_scalar() - 6.0).abs() < 1e-8);
//! # Ok(())
//! # }
//! ```
//!
//! ### Least-squares regression
//!
//! A simple example computing parameter gradients for a linear model:
//!
//! ```
//! use ndarray::array;
//! use crabograd::{Value, GradientError};
//!
//! # fn main() -> Result<(), GradientError> {
//! // Data: y = 2x + 1
//! let xs = Value::from_array(array![1.0_f64, 2.0, 3.0, 4.0].into_dyn()).no_grad();
//! let ys = Value::from_array(array![3.0_f64, 5.0, 7.0, 9.0].into_dyn()).no_grad();
//!
//! // Parameters (initialised to zero)
//! let w = Value::scalar(0.0_f64);
//! let b = Value::scalar(0.0_f64);
//!
//! // Forward pass: MSE loss
//! let pred = &w * &xs + &b;
//! let loss = (pred - &ys).pow(2.0).mean();
//!
//! // Compute gradients for both parameters at once
//! let (dw, db) = loss.gradients((&w, &b))?;
//!
//! let dw = dw.unwrap().as_scalar();
//! let db = db.unwrap().as_scalar();
//!
//! assert!((dw - (-35.0)).abs() < 1e-10);
//! assert!((db - (-12.0)).abs() < 1e-10);
//! # Ok(())
//! # }
//! ```

pub mod backend;
mod backward;
mod error;
mod eval;
mod graph;
mod inner;
mod ops;
mod value;

#[cfg(feature = "gpu")]
pub mod cubecl_backend;

pub use backend::{Backend, NdarrayBackend};
pub use error::GradientError;
pub use value::{Gradients, Value};

#[cfg(feature = "gpu")]
pub use cubecl_backend::CubeclBackend;

#[cfg(feature = "gpu-wgpu")]
pub use cubecl_backend::WgpuBackend;

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    // --- Scalar tests ---

    #[test]
    fn test_scalar_add() -> Result<(), GradientError> {
        let a = Value::scalar(3.0_f64);
        let b = Value::scalar(4.0_f64);
        let c = &a + &b;
        let (da, db) = c.gradients((&a, &b))?;
        assert_eq!(da.unwrap().data().as_slice().unwrap(), &[1.0]);
        assert_eq!(db.unwrap().data().as_slice().unwrap(), &[1.0]);
        Ok(())
    }

    #[test]
    fn test_scalar_mul() -> Result<(), GradientError> {
        let a = Value::scalar(3.0_f64);
        let b = Value::scalar(4.0_f64);
        let c = &a * &b;
        let (da, db) = c.gradients((&a, &b))?;
        assert_eq!(da.unwrap().data().as_slice().unwrap(), &[4.0]);
        assert_eq!(db.unwrap().data().as_slice().unwrap(), &[3.0]);
        Ok(())
    }

    #[test]
    fn test_x_squared() -> Result<(), GradientError> {
        let x = Value::scalar(5.0_f64);
        let y = x.pow(2.0);
        y.backward()?;
        assert!((x.grad_as_scalar() - 10.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_chain_rule() -> Result<(), GradientError> {
        let x = Value::scalar(2.0_f64);
        let y = x.pow(2.0).exp();
        y.backward()?;
        let expected = 2.0 * 2.0 * (4.0_f64).exp();
        let got = x.grad_as_scalar();
        assert!(
            (got - expected).abs() < 1e-8,
            "expected {expected}, got {got}"
        );
        Ok(())
    }

    #[test]
    fn test_sigmoid() -> Result<(), GradientError> {
        let x = Value::scalar(0.0_f64);
        let y = x.sigmoid();
        y.backward()?;
        assert!((y.as_scalar() - 0.5).abs() < 1e-10);
        assert!((x.grad_as_scalar() - 0.25).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_relu() -> Result<(), GradientError> {
        let x = Value::scalar(3.0_f64);
        let y = x.relu();
        y.backward()?;
        assert_eq!(x.grad_as_scalar(), 1.0);

        let x2 = Value::scalar(-2.0_f64);
        let y2 = x2.relu();
        y2.backward()?;
        assert_eq!(x2.grad_as_scalar(), 0.0);
        Ok(())
    }

    #[test]
    fn test_sub_div() -> Result<(), GradientError> {
        let a = Value::scalar(6.0_f64);
        let b = Value::scalar(3.0_f64);
        let c = (&a - &b) / &b;
        c.backward()?;
        let ga = a.grad_as_scalar();
        let gb = b.grad_as_scalar();
        assert!((ga - 1.0 / 3.0).abs() < 1e-10, "da = {ga}");
        assert!((gb - (-6.0 / 9.0)).abs() < 1e-10, "db = {gb}");
        Ok(())
    }

    #[test]
    fn test_log() -> Result<(), GradientError> {
        let x = Value::scalar(2.0_f64);
        let y = x.log();
        y.backward()?;
        assert!((x.grad_as_scalar() - 0.5).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_neg() -> Result<(), GradientError> {
        let x = Value::scalar(3.0_f64);
        let y = -&x;
        y.backward()?;
        assert_eq!(x.grad_as_scalar(), -1.0);
        Ok(())
    }

    #[test]
    fn test_tanh() -> Result<(), GradientError> {
        let x = Value::scalar(0.0_f64);
        let y = x.tanh_val();
        y.backward()?;
        assert!(y.as_scalar().abs() < 1e-10);
        assert!((x.grad_as_scalar() - 1.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_array_elementwise_mul() -> Result<(), GradientError> {
        let a = Value::from_array(array![2.0_f64, 3.0].into_dyn());
        let b = Value::from_array(array![4.0_f64, 5.0].into_dyn());
        let c = (&a * &b).sum();
        c.backward()?;
        assert_eq!(a.grad_data().unwrap().as_slice().unwrap(), &[4.0, 5.0]);
        assert_eq!(b.grad_data().unwrap().as_slice().unwrap(), &[2.0, 3.0]);
        assert_eq!(c.as_scalar(), 2.0 * 4.0 + 3.0 * 5.0);
        Ok(())
    }

    #[test]
    fn test_array_sum_grad() -> Result<(), GradientError> {
        let x = Value::from_array(array![1.0_f64, 2.0, 3.0].into_dyn());
        let y = x.sum();
        y.backward()?;
        assert_eq!(x.grad_data().unwrap().as_slice().unwrap(), &[1.0, 1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_gradients_single() -> Result<(), GradientError> {
        let x = Value::scalar(5.0_f64);
        let y = x.pow(2.0);
        let dx = y.gradients(&x)?;
        assert!((dx.unwrap().as_scalar() - 10.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_gradients_pair() -> Result<(), GradientError> {
        let a = Value::scalar(6.0_f64);
        let b = Value::scalar(3.0_f64);
        let c = (&a - &b) / &b;
        let (da, db) = c.gradients((&a, &b))?;
        let da = da.unwrap().as_scalar();
        let db = db.unwrap().as_scalar();
        assert!((da - 1.0 / 3.0).abs() < 1e-10);
        assert!((db - (-6.0 / 9.0)).abs() < 1e-10);
        Ok(())
    }

    fn numerical_grad_check<F>(f: F, x_val: f64, eps: f64, tol: f64)
    where
        F: Fn(&Value<f64>) -> Value<f64>,
    {
        let x = Value::scalar(x_val);
        let y = f(&x);
        y.backward().expect("backward failed in numerical_grad_check");
        let analytic = x.grad_as_scalar();

        let x_plus = Value::scalar(x_val + eps);
        let x_minus = Value::scalar(x_val - eps);
        let y_plus = f(&x_plus).as_scalar();
        let y_minus = f(&x_minus).as_scalar();
        let numerical = (y_plus - y_minus) / (2.0 * eps);

        assert!(
            (analytic - numerical).abs() < tol,
            "analytic={analytic}, numerical={numerical}, diff={}",
            (analytic - numerical).abs()
        );
    }

    #[test]
    fn test_numerical_grad_x_cubed() {
        numerical_grad_check(|x| x.pow(3.0), 2.0, 1e-5, 1e-5);
    }

    #[test]
    fn test_numerical_grad_exp() {
        numerical_grad_check(|x| x.exp(), 1.0, 1e-5, 1e-5);
    }

    #[test]
    fn test_numerical_grad_log() {
        numerical_grad_check(|x| x.log(), 2.0, 1e-5, 1e-5);
    }

    #[test]
    fn test_numerical_grad_sigmoid() {
        numerical_grad_check(|x| x.sigmoid(), 1.5, 1e-5, 1e-5);
    }

    #[test]
    fn test_numerical_grad_tanh() {
        numerical_grad_check(|x| x.tanh_val(), 0.8, 1e-5, 1e-5);
    }

    #[test]
    fn test_numerical_grad_composition() {
        numerical_grad_check(
            |x| {
                let x2 = x.pow(2.0);
                let ex = x.exp();
                (x2 + ex).sigmoid()
            },
            0.5,
            1e-5,
            1e-4,
        );
    }

    #[test]
    fn test_least_squares() -> Result<(), GradientError> {
        // y = 2x + 1, fit w and b from data
        let xs = Value::from_array(array![1.0_f64, 2.0, 3.0, 4.0].into_dyn()).no_grad();
        let ys = Value::from_array(array![3.0_f64, 5.0, 7.0, 9.0].into_dyn()).no_grad();

        // initial params (wrong on purpose)
        let w = Value::scalar(0.0_f64);
        let b = Value::scalar(0.0_f64);

        // forward: pred = w*x + b, loss = sum((pred - y)^2) / n
        let pred = &w * &xs + &b;
        let diff = pred - &ys;
        let loss = diff.pow(2.0).sum() / 4.0;

        let (dw, db) = loss.gradients((&w, &b))?;
        let dw = dw.unwrap().as_scalar();
        let db = db.unwrap().as_scalar();

        // Analytic: loss = sum((w*xi + b - yi)^2)/4
        // At w=0, b=0: pred=[0,0,0,0], diff=[-3,-5,-7,-9]
        // dloss/dw = 2*sum(diff * x)/4 = sum([-3,-10,-21,-36])/2 = -35.0
        // dloss/db = 2*sum(diff)/4 = (-3-5-7-9)/2 = -12.0
        assert!((dw - (-35.0)).abs() < 1e-10, "dw = {dw}");
        assert!((db - (-12.0)).abs() < 1e-10, "db = {db}");

        // data should have no gradient
        assert!(xs.grad().is_none());
        assert!(ys.grad().is_none());
        Ok(())
    }

    #[test]
    fn test_mean() -> Result<(), GradientError> {
        let x = Value::from_array(array![2.0_f64, 4.0, 6.0].into_dyn());
        let y = x.mean();
        assert!((y.as_scalar() - 4.0).abs() < 1e-10);
        y.backward()?;
        // d/dx mean(x) = 1/3 for each element
        let g = x.grad_data().unwrap();
        let expected = 1.0 / 3.0;
        for &v in g.as_slice().unwrap() {
            assert!((v - expected).abs() < 1e-10);
        }
        Ok(())
    }

    #[test]
    fn test_min_val() -> Result<(), GradientError> {
        let x = Value::from_array(array![5.0_f64, 2.0, 8.0, 2.0].into_dyn());
        let y = x.min_val();
        assert!((y.as_scalar() - 2.0).abs() < 1e-10);
        y.backward()?;
        // gradient distributed equally among the two min elements
        let g = x.grad_data().unwrap();
        assert_eq!(g.as_slice().unwrap(), &[0.0, 0.5, 0.0, 0.5]);
        Ok(())
    }

    #[test]
    fn test_max_val() -> Result<(), GradientError> {
        let x = Value::from_array(array![1.0_f64, 7.0, 3.0].into_dyn());
        let y = x.max_val();
        assert!((y.as_scalar() - 7.0).abs() < 1e-10);
        y.backward()?;
        // gradient flows only to the max element
        let g = x.grad_data().unwrap();
        assert_eq!(g.as_slice().unwrap(), &[0.0, 1.0, 0.0]);
        Ok(())
    }

    #[test]
    fn test_mean_in_loss() -> Result<(), GradientError> {
        // Same least-squares but using .mean() instead of .sum()/4
        let xs = Value::from_array(array![1.0_f64, 2.0, 3.0, 4.0].into_dyn()).no_grad();
        let ys = Value::from_array(array![3.0_f64, 5.0, 7.0, 9.0].into_dyn()).no_grad();
        let w = Value::scalar(0.0_f64);
        let b = Value::scalar(0.0_f64);

        let pred = &w * &xs + &b;
        let diff = pred - &ys;
        let loss = diff.pow(2.0).mean();

        let (dw, db) = loss.gradients((&w, &b))?;
        let dw = dw.unwrap().as_scalar();
        let db = db.unwrap().as_scalar();

        assert!((dw - (-35.0)).abs() < 1e-10, "dw = {dw}");
        assert!((db - (-12.0)).abs() < 1e-10, "db = {db}");
        Ok(())
    }

    // --- Higher-order derivative tests ---

    #[test]
    fn test_second_deriv_polynomial() -> Result<(), GradientError> {
        // y = x^3, dy/dx = 3x^2, d²y/dx² = 6x
        let x = Value::scalar(2.0_f64);
        let y = x.pow(3.0);
        y.backward()?;
        let dy_dx = x.grad().unwrap();
        assert!((dy_dx.as_scalar() - 12.0).abs() < 1e-8);
        dy_dx.backward()?;
        assert!((x.grad_as_scalar() - 12.0).abs() < 1e-8);
        let d2y_dx2 = x.grad().unwrap();
        d2y_dx2.backward()?;
        assert!((x.grad_as_scalar() - 6.0).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn test_second_deriv_exp() -> Result<(), GradientError> {
        // y = exp(x), all derivatives = exp(x)
        let x = Value::scalar(1.0_f64);
        let y = x.exp();
        y.backward()?;
        let dy_dx = x.grad().unwrap();
        let e = std::f64::consts::E;
        assert!((dy_dx.as_scalar() - e).abs() < 1e-8);
        dy_dx.backward()?;
        assert!((x.grad_as_scalar() - e).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn test_second_deriv_composition() -> Result<(), GradientError> {
        // y = x^2 * exp(x)
        // dy/dx = 2x*exp(x) + x^2*exp(x) = exp(x)*(x^2 + 2x)
        // d²y/dx² = exp(x)*(x^2 + 4x + 2)
        let x = Value::scalar(1.0_f64);
        let y = x.pow(2.0) * x.exp();
        y.backward()?;
        let dy_dx = x.grad().unwrap();
        let e = std::f64::consts::E;
        let expected_first = e * (1.0 + 2.0); // exp(1)*(1 + 2) = 3e
        assert!(
            (dy_dx.as_scalar() - expected_first).abs() < 1e-8,
            "first deriv: expected {expected_first}, got {}",
            dy_dx.as_scalar()
        );
        dy_dx.backward()?;
        let expected_second = e * (1.0 + 4.0 + 2.0); // exp(1)*(1 + 4 + 2) = 7e
        assert!(
            (x.grad_as_scalar() - expected_second).abs() < 1e-6,
            "second deriv: expected {expected_second}, got {}",
            x.grad_as_scalar()
        );
        Ok(())
    }

    #[test]
    fn test_gradients_helper() -> Result<(), GradientError> {
        let a = Value::scalar(3.0_f64);
        let b = Value::scalar(4.0_f64);
        let loss = &a * &b + a.pow(2.0);
        let (da, db) = loss.gradients((&a, &b))?;
        // dloss/da = b + 2a = 4 + 6 = 10
        // dloss/db = a = 3
        assert!((da.unwrap().as_scalar() - 10.0).abs() < 1e-10);
        assert!((db.unwrap().as_scalar() - 3.0).abs() < 1e-10);
        Ok(())
    }

    fn numerical_second_deriv_check<F>(f: F, x_val: f64, eps: f64, tol: f64)
    where
        F: Fn(&Value<f64>) -> Value<f64>,
    {
        // Compute analytic second derivative
        let x = Value::scalar(x_val);
        let y = f(&x);
        y.backward().expect("first backward failed");
        let dy_dx = x.grad().unwrap();
        dy_dx.backward().expect("second backward failed");
        let analytic = x.grad_as_scalar();

        // Numerical second derivative: f''(x) ≈ (f(x+h) - 2f(x) + f(x-h)) / h²
        let xp = Value::scalar(x_val + eps);
        let xm = Value::scalar(x_val - eps);
        let x0 = Value::scalar(x_val);
        let fp = f(&xp).as_scalar();
        let f0 = f(&x0).as_scalar();
        let fm = f(&xm).as_scalar();
        let numerical = (fp - 2.0 * f0 + fm) / (eps * eps);

        assert!(
            (analytic - numerical).abs() < tol,
            "analytic={analytic}, numerical={numerical}, diff={}",
            (analytic - numerical).abs()
        );
    }

    #[test]
    fn test_numerical_second_deriv_x_cubed() {
        numerical_second_deriv_check(|x| x.pow(3.0), 2.0, 1e-4, 1e-4);
    }

    #[test]
    fn test_numerical_second_deriv_exp() {
        numerical_second_deriv_check(|x| x.exp(), 1.0, 1e-4, 1e-4);
    }

    #[test]
    fn test_numerical_second_deriv_log() {
        // d²/dx² ln(x) = -1/x²
        numerical_second_deriv_check(|x| x.log(), 2.0, 1e-4, 1e-4);
    }

    #[test]
    fn test_backward_accumulate() -> Result<(), GradientError> {
        let x = Value::scalar(2.0_f64);
        let y1 = x.pow(2.0); // dy1/dx = 2x = 4
        let y2 = x.pow(3.0); // dy2/dx = 3x^2 = 12
        y1.backward()?;
        y2.backward_accumulate()?;
        // Accumulated: 4 + 12 = 16
        let g = x.grad_as_scalar();
        assert!((g - 16.0).abs() < 1e-10, "accumulated grad = {g}");
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GPU backend tests (feature-gated)
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "gpu-wgpu"))]
mod gpu_tests {
    use ndarray::array;
    use std::sync::Once;

    use super::*;
    use crate::cubecl_backend::WgpuBackend;

    type V = Value<f32, WgpuBackend>;

    static INIT: Once = Once::new();
    fn init_gpu() {
        INIT.call_once(|| WgpuBackend::init_default());
    }

    fn gpu_scalar(v: f32) -> V {
        init_gpu();
        V::scalar_on(v)
    }

    fn gpu_array(arr: ndarray::ArrayD<f32>) -> V {
        init_gpu();
        V::from_backend_array(WgpuBackend::from_ndarray(arr))
    }

    // -- Scalar forward ops ------------------------------------------------

    #[test]
    fn test_scalar_add() {
        let a = gpu_scalar(3.0);
        let b = gpu_scalar(4.0);
        let c = &a + &b;
        assert!((c.as_scalar() - 7.0).abs() < 1e-5);
    }

    #[test]
    fn test_scalar_mul() {
        let a = gpu_scalar(3.0);
        let b = gpu_scalar(4.0);
        let c = &a * &b;
        assert!((c.as_scalar() - 12.0).abs() < 1e-5);
    }

    #[test]
    fn test_sub_div() {
        let a = gpu_scalar(6.0);
        let b = gpu_scalar(3.0);
        let c = (&a - &b) / &b;
        assert!((c.as_scalar() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_pow() {
        let x = gpu_scalar(5.0);
        let y = x.pow(2.0);
        assert!((y.as_scalar() - 25.0).abs() < 1e-4);
    }

    #[test]
    fn test_exp() {
        let x = gpu_scalar(1.0);
        let y = x.exp();
        assert!((y.as_scalar() - std::f32::consts::E).abs() < 1e-5);
    }

    #[test]
    fn test_log() {
        let x = gpu_scalar(std::f32::consts::E);
        let y = x.log();
        assert!((y.as_scalar() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_neg() {
        let x = gpu_scalar(3.0);
        let y = -&x;
        assert!((y.as_scalar() - (-3.0)).abs() < 1e-5);
    }

    #[test]
    fn test_relu() {
        let x = gpu_scalar(3.0);
        assert!((x.relu().as_scalar() - 3.0).abs() < 1e-5);
        let x2 = gpu_scalar(-2.0);
        assert!(x2.relu().as_scalar().abs() < 1e-5);
    }

    #[test]
    fn test_sigmoid() {
        let x = gpu_scalar(0.0);
        assert!((x.sigmoid().as_scalar() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_tanh() {
        let x = gpu_scalar(0.0);
        assert!(x.tanh_val().as_scalar().abs() < 1e-5);
    }

    // -- Array forward ops -------------------------------------------------

    #[test]
    fn test_array_elementwise() {
        let a = gpu_array(array![2.0_f32, 3.0].into_dyn());
        let b = gpu_array(array![4.0_f32, 5.0].into_dyn());
        let c = &a * &b;
        let data = c.data();
        assert!((data[[0]] - 8.0).abs() < 1e-5);
        assert!((data[[1]] - 15.0).abs() < 1e-5);
    }

    #[test]
    fn test_scalar_broadcast() {
        let a = gpu_array(array![1.0_f32, 2.0, 3.0].into_dyn());
        let b = gpu_scalar(10.0);
        let c = &a * &b;
        let data = c.data();
        assert!((data[[0]] - 10.0).abs() < 1e-4);
        assert!((data[[1]] - 20.0).abs() < 1e-4);
        assert!((data[[2]] - 30.0).abs() < 1e-4);
    }

    // -- Reductions --------------------------------------------------------

    #[test]
    fn test_sum() {
        let x = gpu_array(array![1.0_f32, 2.0, 3.0, 4.0].into_dyn());
        assert!((x.sum().as_scalar() - 10.0).abs() < 1e-4);
    }

    #[test]
    fn test_mean() {
        let x = gpu_array(array![2.0_f32, 4.0, 6.0].into_dyn());
        assert!((x.mean().as_scalar() - 4.0).abs() < 1e-4);
    }

    #[test]
    fn test_min_val() {
        let x = gpu_array(array![5.0_f32, 2.0, 8.0, 2.0].into_dyn());
        assert!((x.min_val().as_scalar() - 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_max_val() {
        let x = gpu_array(array![1.0_f32, 7.0, 3.0].into_dyn());
        assert!((x.max_val().as_scalar() - 7.0).abs() < 1e-5);
    }

    // -- Backward (first-order gradients) ----------------------------------

    #[test]
    fn test_grad_add() -> Result<(), GradientError> {
        let a = gpu_scalar(3.0);
        let b = gpu_scalar(4.0);
        let c = &a + &b;
        let (da, db) = c.gradients((&a, &b))?;
        assert!((da.unwrap().as_scalar() - 1.0).abs() < 1e-5);
        assert!((db.unwrap().as_scalar() - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_mul() -> Result<(), GradientError> {
        let a = gpu_scalar(3.0);
        let b = gpu_scalar(4.0);
        let c = &a * &b;
        let (da, db) = c.gradients((&a, &b))?;
        assert!((da.unwrap().as_scalar() - 4.0).abs() < 1e-5);
        assert!((db.unwrap().as_scalar() - 3.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_x_squared() -> Result<(), GradientError> {
        let x = gpu_scalar(5.0);
        let y = x.pow(2.0);
        y.backward()?;
        assert!((x.grad_as_scalar() - 10.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn test_grad_chain_rule() -> Result<(), GradientError> {
        let x = gpu_scalar(2.0);
        let y = x.pow(2.0).exp();
        y.backward()?;
        let expected: f32 = 2.0 * 2.0 * (4.0_f32).exp();
        let got = x.grad_as_scalar();
        assert!((got - expected).abs() < 1e-1, "expected {expected}, got {got}");
        Ok(())
    }

    #[test]
    fn test_grad_sigmoid() -> Result<(), GradientError> {
        let x = gpu_scalar(0.0);
        let y = x.sigmoid();
        y.backward()?;
        assert!((y.as_scalar() - 0.5).abs() < 1e-5);
        assert!((x.grad_as_scalar() - 0.25).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_relu() -> Result<(), GradientError> {
        let x = gpu_scalar(3.0);
        let y = x.relu();
        y.backward()?;
        assert!((x.grad_as_scalar() - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_relu_negative() -> Result<(), GradientError> {
        let x = gpu_scalar(-2.0);
        let y = x.relu();
        y.backward()?;
        assert!(x.grad_as_scalar().abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_log() -> Result<(), GradientError> {
        let x = gpu_scalar(2.0);
        let y = x.log();
        y.backward()?;
        assert!((x.grad_as_scalar() - 0.5).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_neg() -> Result<(), GradientError> {
        let x = gpu_scalar(3.0);
        let y = -&x;
        y.backward()?;
        assert!((x.grad_as_scalar() - (-1.0)).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_sub_div() -> Result<(), GradientError> {
        let a = gpu_scalar(6.0);
        let b = gpu_scalar(3.0);
        let c = (&a - &b) / &b;
        c.backward()?;
        let ga = a.grad_as_scalar();
        let gb = b.grad_as_scalar();
        assert!((ga - 1.0 / 3.0).abs() < 1e-4, "da = {ga}");
        assert!((gb - (-6.0 / 9.0)).abs() < 1e-4, "db = {gb}");
        Ok(())
    }

    #[test]
    fn test_grad_array_sum() -> Result<(), GradientError> {
        let x = gpu_array(array![1.0_f32, 2.0, 3.0].into_dyn());
        let y = x.sum();
        y.backward()?;
        let g = x.grad_data().unwrap();
        for &v in g.iter() {
            assert!((v - 1.0).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn test_grad_array_mul_sum() -> Result<(), GradientError> {
        let a = gpu_array(array![2.0_f32, 3.0].into_dyn());
        let b = gpu_array(array![4.0_f32, 5.0].into_dyn());
        let c = (&a * &b).sum();
        c.backward()?;
        let ga = a.grad_data().unwrap();
        let gb = b.grad_data().unwrap();
        assert!((ga[[0]] - 4.0).abs() < 1e-5);
        assert!((ga[[1]] - 5.0).abs() < 1e-5);
        assert!((gb[[0]] - 2.0).abs() < 1e-5);
        assert!((gb[[1]] - 3.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_mean() -> Result<(), GradientError> {
        let x = gpu_array(array![2.0_f32, 4.0, 6.0].into_dyn());
        let y = x.mean();
        y.backward()?;
        let g = x.grad_data().unwrap();
        let expected = 1.0 / 3.0;
        for &v in g.iter() {
            assert!((v - expected).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn test_grad_min_val() -> Result<(), GradientError> {
        let x = gpu_array(array![5.0_f32, 2.0, 8.0, 2.0].into_dyn());
        let y = x.min_val();
        y.backward()?;
        let g = x.grad_data().unwrap();
        assert!((g[[0]] - 0.0).abs() < 1e-5);
        assert!((g[[1]] - 0.5).abs() < 1e-5);
        assert!((g[[2]] - 0.0).abs() < 1e-5);
        assert!((g[[3]] - 0.5).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn test_grad_max_val() -> Result<(), GradientError> {
        let x = gpu_array(array![1.0_f32, 7.0, 3.0].into_dyn());
        let y = x.max_val();
        y.backward()?;
        let g = x.grad_data().unwrap();
        assert!((g[[0]] - 0.0).abs() < 1e-5);
        assert!((g[[1]] - 1.0).abs() < 1e-5);
        assert!((g[[2]] - 0.0).abs() < 1e-5);
        Ok(())
    }

    // -- Least-squares (integration test) ----------------------------------

    #[test]
    fn test_least_squares() -> Result<(), GradientError> {
        let xs = gpu_array(array![1.0_f32, 2.0, 3.0, 4.0].into_dyn()).no_grad();
        let ys = gpu_array(array![3.0_f32, 5.0, 7.0, 9.0].into_dyn()).no_grad();
        let w = gpu_scalar(0.0);
        let b = gpu_scalar(0.0);

        let pred = &w * &xs + &b;
        let diff = pred - &ys;
        let loss = diff.pow(2.0).mean();

        let (dw, db) = loss.gradients((&w, &b))?;
        let dw = dw.unwrap().as_scalar();
        let db = db.unwrap().as_scalar();

        assert!((dw - (-35.0)).abs() < 1e-2, "dw = {dw}");
        assert!((db - (-12.0)).abs() < 1e-2, "db = {db}");
        Ok(())
    }
}
