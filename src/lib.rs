mod backward;
mod error;
mod eval;
mod graph;
mod inner;
mod ops;
mod value;

pub use error::GradientError;
pub use value::{Gradients, Value};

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
        assert_eq!(da.unwrap().as_slice().unwrap(), &[1.0]);
        assert_eq!(db.unwrap().as_slice().unwrap(), &[1.0]);
        Ok(())
    }

    #[test]
    fn test_scalar_mul() -> Result<(), GradientError> {
        let a = Value::scalar(3.0_f64);
        let b = Value::scalar(4.0_f64);
        let c = &a * &b;
        let (da, db) = c.gradients((&a, &b))?;
        assert_eq!(da.unwrap().as_slice().unwrap(), &[4.0]);
        assert_eq!(db.unwrap().as_slice().unwrap(), &[3.0]);
        Ok(())
    }

    #[test]
    fn test_x_squared() -> Result<(), GradientError> {
        let x = Value::scalar(5.0_f64);
        let y = x.pow(2.0);
        y.backward()?;
        assert!((x.grad().unwrap().first().copied().unwrap() - 10.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_chain_rule() -> Result<(), GradientError> {
        let x = Value::scalar(2.0_f64);
        let y = x.pow(2.0).exp();
        y.backward()?;
        let expected = 2.0 * 2.0 * (4.0_f64).exp();
        let got = x.grad().unwrap().first().copied().unwrap();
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
        let data = y.data().first().copied().unwrap();
        let grad = x.grad().unwrap().first().copied().unwrap();
        assert!((data - 0.5).abs() < 1e-10);
        assert!((grad - 0.25).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_relu() -> Result<(), GradientError> {
        let x = Value::scalar(3.0_f64);
        let y = x.relu();
        y.backward()?;
        assert_eq!(x.grad().unwrap().first().copied().unwrap(), 1.0);

        let x2 = Value::scalar(-2.0_f64);
        let y2 = x2.relu();
        y2.backward()?;
        assert_eq!(x2.grad().unwrap().first().copied().unwrap(), 0.0);
        Ok(())
    }

    #[test]
    fn test_sub_div() -> Result<(), GradientError> {
        let a = Value::scalar(6.0_f64);
        let b = Value::scalar(3.0_f64);
        let c = (&a - &b) / &b;
        c.backward()?;
        let ga = a.grad().unwrap().first().copied().unwrap();
        let gb = b.grad().unwrap().first().copied().unwrap();
        assert!((ga - 1.0 / 3.0).abs() < 1e-10, "da = {ga}");
        assert!((gb - (-6.0 / 9.0)).abs() < 1e-10, "db = {gb}");
        Ok(())
    }

    #[test]
    fn test_log() -> Result<(), GradientError> {
        let x = Value::scalar(2.0_f64);
        let y = x.log();
        y.backward()?;
        let grad = x.grad().unwrap().first().copied().unwrap();
        assert!((grad - 0.5).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_neg() -> Result<(), GradientError> {
        let x = Value::scalar(3.0_f64);
        let y = -&x;
        y.backward()?;
        assert_eq!(x.grad().unwrap().first().copied().unwrap(), -1.0);
        Ok(())
    }

    #[test]
    fn test_tanh() -> Result<(), GradientError> {
        let x = Value::scalar(0.0_f64);
        let y = x.tanh_val();
        y.backward()?;
        let data = y.data().first().copied().unwrap();
        let grad = x.grad().unwrap().first().copied().unwrap();
        assert!(data.abs() < 1e-10);
        assert!((grad - 1.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_array_elementwise_mul() -> Result<(), GradientError> {
        let a = Value::from_array(array![2.0_f64, 3.0].into_dyn());
        let b = Value::from_array(array![4.0_f64, 5.0].into_dyn());
        let c = (&a * &b).sum();
        c.backward()?;
        assert_eq!(a.grad().unwrap().as_slice().unwrap(), &[4.0, 5.0]);
        assert_eq!(b.grad().unwrap().as_slice().unwrap(), &[2.0, 3.0]);
        assert_eq!(c.data().first().copied().unwrap(), 2.0 * 4.0 + 3.0 * 5.0);
        Ok(())
    }

    #[test]
    fn test_array_sum_grad() -> Result<(), GradientError> {
        let x = Value::from_array(array![1.0_f64, 2.0, 3.0].into_dyn());
        let y = x.sum();
        y.backward()?;
        assert_eq!(x.grad().unwrap().as_slice().unwrap(), &[1.0, 1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_gradients_single() -> Result<(), GradientError> {
        let x = Value::scalar(5.0_f64);
        let y = x.pow(2.0);
        let dx = y.gradients(&x)?;
        assert!((dx.unwrap().first().copied().unwrap() - 10.0).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_gradients_pair() -> Result<(), GradientError> {
        let a = Value::scalar(6.0_f64);
        let b = Value::scalar(3.0_f64);
        let c = (&a - &b) / &b;
        let (da, db) = c.gradients((&a, &b))?;
        let da = *da.unwrap().first().unwrap();
        let db = db.unwrap().first().copied().unwrap();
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
        let analytic = x.grad().unwrap().first().copied().unwrap();

        let x_plus = Value::scalar(x_val + eps);
        let x_minus = Value::scalar(x_val - eps);
        let y_plus = f(&x_plus).data().first().copied().unwrap();
        let y_minus = f(&x_minus).data().first().copied().unwrap();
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
        let dw = dw.unwrap().first().copied().unwrap();
        let db = db.unwrap().first().copied().unwrap();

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
        assert!((y.data().first().copied().unwrap() - 4.0).abs() < 1e-10);
        y.backward()?;
        // d/dx mean(x) = 1/3 for each element
        let g = x.grad().unwrap();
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
        assert!((y.data().first().copied().unwrap() - 2.0).abs() < 1e-10);
        y.backward()?;
        // gradient distributed equally among the two min elements
        let g = x.grad().unwrap();
        assert_eq!(g.as_slice().unwrap(), &[0.0, 0.5, 0.0, 0.5]);
        Ok(())
    }

    #[test]
    fn test_max_val() -> Result<(), GradientError> {
        let x = Value::from_array(array![1.0_f64, 7.0, 3.0].into_dyn());
        let y = x.max_val();
        assert!((y.data().first().copied().unwrap() - 7.0).abs() < 1e-10);
        y.backward()?;
        // gradient flows only to the max element
        let g = x.grad().unwrap();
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
        let dw = dw.unwrap().first().copied().unwrap();
        let db = db.unwrap().first().copied().unwrap();

        assert!((dw - (-35.0)).abs() < 1e-10, "dw = {dw}");
        assert!((db - (-12.0)).abs() < 1e-10, "db = {db}");
        Ok(())
    }
}
