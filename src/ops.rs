use std::ops::{Add, Div, Mul, Neg, Sub};

use ndarray::ArrayD;
use num_traits::Float;

use crate::inner::Inner;
use crate::value::Value;

/// Records which operation produced a node, carrying any auxiliary data
/// needed for the backward pass.
pub enum Op<T: Float + Send + Sync> {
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
    Mean,
    Min,
    Max,
}

impl<T: Float + Send + Sync> std::fmt::Debug for Op<T> {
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
            Op::Mean => write!(f, "Mean"),
            Op::Min => write!(f, "Min"),
            Op::Max => write!(f, "Max"),
        }
    }
}

macro_rules! impl_binop_variants {
    ($trait:ident, $method:ident) => {
        impl<T: Float + Send + Sync> $trait for &Value<T> {
            type Output = Value<T>;
            fn $method(self, rhs: &Value<T>) -> Value<T> { self.clone().$method(rhs.clone()) }
        }

        impl<T: Float + Send + Sync> $trait<&Value<T>> for Value<T> {
            type Output = Value<T>;
            fn $method(self, rhs: &Value<T>) -> Value<T> { self.$method(rhs.clone()) }
        }

        impl<T: Float + Send + Sync> $trait<Value<T>> for &Value<T> {
            type Output = Value<T>;
            fn $method(self, rhs: Value<T>) -> Value<T> { self.clone().$method(rhs) }
        }

        impl<T: Float + Send + Sync> $trait<T> for Value<T> {
            type Output = Value<T>;
            fn $method(self, rhs: T) -> Value<T> { self.$method(Value::scalar(rhs)) }
        }

        impl<T: Float + Send + Sync> $trait<T> for &Value<T> {
            type Output = Value<T>;
            fn $method(self, rhs: T) -> Value<T> { self.clone().$method(rhs) }
        }
    };
}

impl<T: Float + Send + Sync> Add for Value<T> {
    type Output = Value<T>;

    fn add(self, rhs: Value<T>) -> Value<T> {
        let (data, req_grad) = {
            let (l, r) = (self.lock_inner(), rhs.lock_inner());
            (&l.data + &r.data, l.requires_grad || r.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Add, req_grad))
    }
}

impl<T: Float + Send + Sync> Sub for Value<T> {
    type Output = Value<T>;

    fn sub(self, rhs: Value<T>) -> Value<T> {
        let (data, req_grad) = {
            let (l, r) = (self.lock_inner(), rhs.lock_inner());
            (&l.data - &r.data, l.requires_grad || r.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Sub, req_grad))
    }
}

impl<T: Float + Send + Sync> Mul for Value<T> {
    type Output = Value<T>;

    fn mul(self, rhs: Value<T>) -> Value<T> {
        let (data, req_grad) = {
            let (l, r) = (self.lock_inner(), rhs.lock_inner());
            (&l.data * &r.data, l.requires_grad || r.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Mul, req_grad))
    }
}

impl<T: Float + Send + Sync> Div for Value<T> {
    type Output = Value<T>;

    fn div(self, rhs: Value<T>) -> Value<T> {
        let (data, req_grad) = {
            let (l, r) = (self.lock_inner(), rhs.lock_inner());
            (&l.data / &r.data, l.requires_grad || r.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self, rhs], Op::Div, req_grad))
    }
}

impl_binop_variants!(Add, add);
impl_binop_variants!(Sub, sub);
impl_binop_variants!(Mul, mul);
impl_binop_variants!(Div, div);

impl<T: Float + Send + Sync> Neg for Value<T> {
    type Output = Value<T>;

    fn neg(self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            (inner.data.mapv(|v| v.neg()), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self], Op::Neg, req_grad))
    }
}

impl<T: Float + Send + Sync> Neg for &Value<T> {
    type Output = Value<T>;
    fn neg(self) -> Value<T> { -(self.clone()) }
}

impl<T: Float + Send + Sync> Value<T> {
    pub fn pow(&self, exponent: T) -> Value<T> {
        let (data, exp_arr, req_grad) = {
            let inner = self.lock_inner();
            (
                inner.data.mapv(|v| v.powf(exponent)),
                ArrayD::from_elem(inner.data.raw_dim(), exponent),
                inner.requires_grad,
            )
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Pow(exp_arr), req_grad))
    }

    pub fn exp(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            (inner.data.mapv(Float::exp), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Exp, req_grad))
    }

    pub fn log(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            (inner.data.mapv(Float::ln), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Log, req_grad))
    }

    pub fn relu(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let zero = T::zero();
            (
                inner.data.mapv(|v| if v > zero { v } else { zero }),
                inner.requires_grad,
            )
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Relu, req_grad))
    }

    pub fn sigmoid(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let one = T::one();
            (
                inner.data.mapv(|v| one / (one + (-v).exp())),
                inner.requires_grad,
            )
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Sigmoid, req_grad))
    }

    pub fn tanh_val(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            (
                inner.data.mapv(|v| {
                    let e2x = (v + v).exp();
                    (e2x - T::one()) / (e2x + T::one())
                }),
                inner.requires_grad,
            )
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Tanh, req_grad))
    }

    pub fn sum(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let total = inner.data.iter().copied().fold(T::zero(), |a, b| a + b);
            (ArrayD::from_elem(ndarray::IxDyn(&[]), total), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Sum, req_grad))
    }

    pub fn mean(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let n = T::from(inner.data.len()).unwrap();
            let total = inner.data.iter().copied().fold(T::zero(), |a, b| a + b);
            (ArrayD::from_elem(ndarray::IxDyn(&[]), total / n), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Mean, req_grad))
    }

    pub fn min_val(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let min = inner.data.iter().copied().fold(T::infinity(), Float::min);
            (ArrayD::from_elem(ndarray::IxDyn(&[]), min), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Min, req_grad))
    }

    pub fn max_val(&self) -> Value<T> {
        let (data, req_grad) = {
            let inner = self.lock_inner();
            let max = inner.data.iter().copied().fold(T::neg_infinity(), Float::max);
            (ArrayD::from_elem(ndarray::IxDyn(&[]), max), inner.requires_grad)
        };
        Value::from_inner(Inner::from_op(data, vec![self.clone()], Op::Max, req_grad))
    }
}
