mod backward;
mod inner;
mod ops;
mod value;

pub use value::Value;

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    // --- Scalar tests ---

    #[test]
    fn test_scalar_add() {
        let a = Value::scalar(3.0_f64).with_grad();
        let b = Value::scalar(4.0_f64).with_grad();
        let c = a.clone() + b.clone();
        c.backward();
        assert_eq!(a.grad().unwrap().into_raw_vec_and_offset().0, vec![1.0]);
        assert_eq!(b.grad().unwrap().into_raw_vec_and_offset().0, vec![1.0]);
    }

    #[test]
    fn test_scalar_mul() {
        let a = Value::scalar(3.0_f64).with_grad();
        let b = Value::scalar(4.0_f64).with_grad();
        let c = a.clone() * b.clone();
        c.backward();
        // dc/da = b = 4, dc/db = a = 3
        assert_eq!(a.grad().unwrap().into_raw_vec_and_offset().0, vec![4.0]);
        assert_eq!(b.grad().unwrap().into_raw_vec_and_offset().0, vec![3.0]);
    }

    #[test]
    fn test_x_squared() {
        // f(x) = x^2, f'(x) = 2x
        let x = Value::scalar(5.0_f64).with_grad();
        let y = x.clone().pow(2.0);
        y.backward();
        assert!((x.grad().unwrap().into_raw_vec_and_offset().0[0] - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_chain_rule() {
        // f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
        let x = Value::scalar(2.0_f64).with_grad();
        let y = x.clone().pow(2.0).exp();
        y.backward();
        let expected = 2.0 * 2.0 * (4.0_f64).exp();
        let got = x.grad().unwrap().into_raw_vec_and_offset().0[0];
        assert!(
            (got - expected).abs() < 1e-8,
            "expected {expected}, got {got}"
        );
    }

    #[test]
    fn test_sigmoid() {
        let x = Value::scalar(0.0_f64).with_grad();
        let y = x.clone().sigmoid();
        y.backward();
        // sigmoid(0) = 0.5, sigmoid'(0) = 0.25
        let data = y.data().into_raw_vec_and_offset().0[0];
        let grad = x.grad().unwrap().into_raw_vec_and_offset().0[0];
        assert!((data - 0.5).abs() < 1e-10);
        assert!((grad - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_relu() {
        let x = Value::scalar(3.0_f64).with_grad();
        let y = x.clone().relu();
        y.backward();
        assert_eq!(x.grad().unwrap().into_raw_vec_and_offset().0[0], 1.0);

        let x2 = Value::scalar(-2.0_f64).with_grad();
        let y2 = x2.clone().relu();
        y2.backward();
        assert_eq!(x2.grad().unwrap().into_raw_vec_and_offset().0[0], 0.0);
    }

    #[test]
    fn test_sub_div() {
        // f(a,b) = (a - b) / b, df/da = 1/b, df/db = -a/b^2
        let a = Value::scalar(6.0_f64).with_grad();
        let b = Value::scalar(3.0_f64).with_grad();
        let c = (a.clone() - b.clone()) / b.clone();
        c.backward();
        let ga = a.grad().unwrap().into_raw_vec_and_offset().0[0];
        let gb = b.grad().unwrap().into_raw_vec_and_offset().0[0];
        assert!((ga - 1.0 / 3.0).abs() < 1e-10, "da = {ga}");
        assert!((gb - (-6.0 / 9.0)).abs() < 1e-10, "db = {gb}");
    }

    #[test]
    fn test_log() {
        // f(x) = ln(x), f'(x) = 1/x
        let x = Value::scalar(2.0_f64).with_grad();
        let y = x.clone().log();
        y.backward();
        let grad = x.grad().unwrap().into_raw_vec_and_offset().0[0];
        assert!((grad - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_neg() {
        let x = Value::scalar(3.0_f64).with_grad();
        let y = -x.clone();
        y.backward();
        assert_eq!(x.grad().unwrap().into_raw_vec_and_offset().0[0], -1.0);
    }

    #[test]
    fn test_tanh() {
        // tanh(0) = 0, tanh'(0) = 1
        let x = Value::scalar(0.0_f64).with_grad();
        let y = x.clone().tanh_val();
        y.backward();
        let data = y.data().into_raw_vec_and_offset().0[0];
        let grad = x.grad().unwrap().into_raw_vec_and_offset().0[0];
        assert!(data.abs() < 1e-10);
        assert!((grad - 1.0).abs() < 1e-10);
    }

    // --- Array tests ---

    #[test]
    fn test_array_elementwise_mul() {
        let a = Value::from_array(array![2.0_f64, 3.0].into_dyn()).with_grad();
        let b = Value::from_array(array![4.0_f64, 5.0].into_dyn()).with_grad();
        let c = (a.clone() * b.clone()).sum();
        c.backward();
        // d(sum(a*b))/da = b, d(sum(a*b))/db = a
        assert_eq!(a.grad().unwrap().as_slice().unwrap(), &[4.0, 5.0]);
        assert_eq!(b.grad().unwrap().as_slice().unwrap(), &[2.0, 3.0]);
    }

    #[test]
    fn test_array_sum_grad() {
        let x = Value::from_array(array![1.0_f64, 2.0, 3.0].into_dyn()).with_grad();
        let y = x.clone().sum();
        y.backward();
        assert_eq!(x.grad().unwrap().as_slice().unwrap(), &[1.0, 1.0, 1.0]);
    }

    // --- Numerical gradient check ---

    fn numerical_grad_check<F>(f: F, x_val: f64, eps: f64, tol: f64)
    where
        F: Fn(Value<f64>) -> Value<f64>,
    {
        // Analytic gradient
        let x = Value::scalar(x_val).with_grad();
        let y = f(x.clone());
        y.backward();
        let analytic = x.grad().unwrap().into_raw_vec_and_offset().0[0];

        // Finite-difference gradient
        let x_plus = Value::scalar(x_val + eps);
        let x_minus = Value::scalar(x_val - eps);
        let y_plus = f(x_plus).data().into_raw_vec_and_offset().0[0];
        let y_minus = f(x_minus).data().into_raw_vec_and_offset().0[0];
        let numerical = (y_plus - y_minus) / (2.0 * eps);

        assert!(
            (analytic - numerical).abs() < tol,
            "analytic={analytic}, numerical={numerical}, diff={}",
            (analytic - numerical).abs()
        );
    }

    #[test]
    fn test_numerical_grad_x_cubed() {
        // f(x) = x^3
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
        // f(x) = sigmoid(x^2 + exp(x))
        numerical_grad_check(
            |x| {
                let x2 = x.clone().pow(2.0);
                let ex = x.exp();
                (x2 + ex).sigmoid()
            },
            0.5,
            1e-5,
            1e-4,
        );
    }
}
