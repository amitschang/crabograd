use std::ops::{Add, Div, Mul, Neg, Sub};

use ndarray::ArrayD;
use num_traits::Float;

use crate::inner::Inner;
use crate::value::Value;

/// Records which operation produced a node, carrying any auxiliary data
/// needed for the backward pass.
pub enum Op<T: Float + Send + Sync + 'static> {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Pow(ArrayD<T>), // stores exponent
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
    Sum,
}

impl<T: Float + Send + Sync + 'static> std::fmt::Debug for Op<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Op::Add => write!(f, "Add"),
            Op::Sub => write!(f, "Sub"),
            Op::Mul => write!(f, "Mul"),
            Op::Div => write!(f, "Div"),
            Op::Neg => write!(f, "Neg"),
            Op::Pow(_) => write!(f, "Pow"),
            Op::Exp => write!(f, "Exp"),
            Op::Log => write!(f, "Log"),
            Op::Relu => write!(f, "Relu"),
            Op::Sigmoid => write!(f, "Sigmoid"),
            Op::Tanh => write!(f, "Tanh"),
            Op::Sum => write!(f, "Sum"),
        }
    }
}

// ---------------------------------------------------------------------------
// Value<T> + Value<T>
// ---------------------------------------------------------------------------

impl<T: Float + Send + Sync + 'static> Add for Value<T> {
    type Output = Value<T>;

    fn add(self, rhs: Value<T>) -> Value<T> {
        let (l, r) = (self.lock_inner(), rhs.lock_inner());
        let data = &l.data + &r.data;
        let req_grad = l.requires_grad || r.requires_grad;
        drop(l);
        drop(r);
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Add, req_grad))
    }
}

impl<T: Float + Send + Sync + 'static> Sub for Value<T> {
    type Output = Value<T>;

    fn sub(self, rhs: Value<T>) -> Value<T> {
        let (l, r) = (self.lock_inner(), rhs.lock_inner());
        let data = &l.data - &r.data;
        let req_grad = l.requires_grad || r.requires_grad;
        drop(l);
        drop(r);
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Sub, req_grad))
    }
}

impl<T: Float + Send + Sync + 'static> Mul for Value<T> {
    type Output = Value<T>;

    fn mul(self, rhs: Value<T>) -> Value<T> {
        let (l, r) = (self.lock_inner(), rhs.lock_inner());
        let data = &l.data * &r.data;
        let req_grad = l.requires_grad || r.requires_grad;
        drop(l);
        drop(r);
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Mul, req_grad))
    }
}

impl<T: Float + Send + Sync + 'static> Div for Value<T> {
    type Output = Value<T>;

    fn div(self, rhs: Value<T>) -> Value<T> {
        let (l, r) = (self.lock_inner(), rhs.lock_inner());
        let data = &l.data / &r.data;
        let req_grad = l.requires_grad || r.requires_grad;
        drop(l);
        drop(r);
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Div, req_grad))
    }
}

impl<T: Float + Send + Sync + 'static> Neg for Value<T> {
    type Output = Value<T>;

    fn neg(self) -> Value<T> {
        let inner = self.lock_inner();
        let data = inner.data.mapv(|v| v.neg());
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Neg, req_grad))
    }
}

// ---------------------------------------------------------------------------
// Scalar ↔ Value convenience ops: Value<T> op T and T op Value<T>
// ---------------------------------------------------------------------------

impl<T: Float + Send + Sync + 'static> Add<T> for Value<T> {
    type Output = Value<T>;
    fn add(self, rhs: T) -> Value<T> {
        self + Value::scalar(rhs)
    }
}

impl<T: Float + Send + Sync + 'static> Sub<T> for Value<T> {
    type Output = Value<T>;
    fn sub(self, rhs: T) -> Value<T> {
        self - Value::scalar(rhs)
    }
}

impl<T: Float + Send + Sync + 'static> Mul<T> for Value<T> {
    type Output = Value<T>;
    fn mul(self, rhs: T) -> Value<T> {
        self * Value::scalar(rhs)
    }
}

impl<T: Float + Send + Sync + 'static> Div<T> for Value<T> {
    type Output = Value<T>;
    fn div(self, rhs: T) -> Value<T> {
        self / Value::scalar(rhs)
    }
}

// ---------------------------------------------------------------------------
// Math methods on Value<T>
// ---------------------------------------------------------------------------

impl<T: Float + Send + Sync + 'static> Value<T> {
    pub fn pow(self, exponent: T) -> Value<T> {
        let inner = self.lock_inner();
        let data = inner.data.mapv(|v| v.powf(exponent));
        let req_grad = inner.requires_grad;
        let exp_arr = ArrayD::from_elem(inner.data.raw_dim(), exponent);
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Pow(exp_arr), req_grad))
    }

    pub fn exp(self) -> Value<T> {
        let inner = self.lock_inner();
        let data = inner.data.mapv(Float::exp);
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Exp, req_grad))
    }

    pub fn log(self) -> Value<T> {
        let inner = self.lock_inner();
        let data = inner.data.mapv(Float::ln);
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Log, req_grad))
    }

    pub fn relu(self) -> Value<T> {
        let inner = self.lock_inner();
        let zero = T::zero();
        let data = inner.data.mapv(|v| if v > zero { v } else { zero });
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Relu, req_grad))
    }

    pub fn sigmoid(self) -> Value<T> {
        let inner = self.lock_inner();
        let one = T::one();
        let data = inner.data.mapv(|v| one / (one + (-v).exp()));
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Sigmoid, req_grad))
    }

    pub fn tanh_val(self) -> Value<T> {
        let inner = self.lock_inner();
        let data = inner.data.mapv(|v| {
            let e2x = (v + v).exp();
            (e2x - T::one()) / (e2x + T::one())
        });
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Tanh, req_grad))
    }

    /// Reduce all elements to a scalar Value by summing. Required before
    /// calling `.backward()` on array-valued results.
    pub fn sum(self) -> Value<T> {
        let inner = self.lock_inner();
        let total = inner.data.iter().copied().fold(T::zero(), |a, b| a + b);
        let data = ArrayD::from_elem(ndarray::IxDyn(&[]), total);
        let req_grad = inner.requires_grad;
        drop(inner);
        Value::from_inner(Inner::from_op(data, vec![self], Op::Sum, req_grad))
    }
}
