use std::ops::{Add, Div, Mul, Neg, Sub};

use num_traits::Float;

use crate::backend::Backend;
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
    Pow(T),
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

fn binop_node<T: Float + Send + Sync, B: Backend<T>>(lhs: Value<T, B>, rhs: Value<T, B>, op: Op<T>) -> Value<T, B> {
    let backend = lhs.backend();
    let req_grad = if lhs.ptr() == rhs.ptr() {
        lhs.lock_inner().requires_grad
    } else {
        let (l, r) = (lhs.lock_inner(), rhs.lock_inner());
        l.requires_grad || r.requires_grad
    };
    Value::from_inner(Inner::from_op(vec![lhs, rhs], op, req_grad, backend))
}

fn unop_node<T: Float + Send + Sync, B: Backend<T>>(child: Value<T, B>, op: Op<T>) -> Value<T, B> {
    let backend = child.backend();
    let req_grad = child.lock_inner().requires_grad;
    Value::from_inner(Inner::from_op(vec![child], op, req_grad, backend))
}

macro_rules! impl_binop_variants {
    ($trait:ident, $method:ident) => {
        impl<T: Float + Send + Sync, B: Backend<T>> $trait for &Value<T, B> {
            type Output = Value<T, B>;
            fn $method(self, rhs: &Value<T, B>) -> Value<T, B> { self.clone().$method(rhs.clone()) }
        }

        impl<T: Float + Send + Sync, B: Backend<T>> $trait<&Value<T, B>> for Value<T, B> {
            type Output = Value<T, B>;
            fn $method(self, rhs: &Value<T, B>) -> Value<T, B> { self.$method(rhs.clone()) }
        }

        impl<T: Float + Send + Sync, B: Backend<T>> $trait<Value<T, B>> for &Value<T, B> {
            type Output = Value<T, B>;
            fn $method(self, rhs: Value<T, B>) -> Value<T, B> { self.clone().$method(rhs) }
        }

        impl<T: Float + Send + Sync, B: Backend<T>> $trait<T> for Value<T, B> {
            type Output = Value<T, B>;
            fn $method(self, rhs: T) -> Value<T, B> {
                let backend = self.backend();
                self.$method(Value::<T, B>::scalar_on(&backend, rhs))
            }
        }

        impl<T: Float + Send + Sync, B: Backend<T>> $trait<T> for &Value<T, B> {
            type Output = Value<T, B>;
            fn $method(self, rhs: T) -> Value<T, B> { self.clone().$method(rhs) }
        }
    };
}

impl<T: Float + Send + Sync, B: Backend<T>> Add for Value<T, B> {
    type Output = Value<T, B>;
    fn add(self, rhs: Value<T, B>) -> Value<T, B> { binop_node(self, rhs, Op::Add) }
}

impl<T: Float + Send + Sync, B: Backend<T>> Sub for Value<T, B> {
    type Output = Value<T, B>;
    fn sub(self, rhs: Value<T, B>) -> Value<T, B> { binop_node(self, rhs, Op::Sub) }
}

impl<T: Float + Send + Sync, B: Backend<T>> Mul for Value<T, B> {
    type Output = Value<T, B>;
    fn mul(self, rhs: Value<T, B>) -> Value<T, B> { binop_node(self, rhs, Op::Mul) }
}

impl<T: Float + Send + Sync, B: Backend<T>> Div for Value<T, B> {
    type Output = Value<T, B>;
    fn div(self, rhs: Value<T, B>) -> Value<T, B> { binop_node(self, rhs, Op::Div) }
}

impl_binop_variants!(Add, add);
impl_binop_variants!(Sub, sub);
impl_binop_variants!(Mul, mul);
impl_binop_variants!(Div, div);

impl<T: Float + Send + Sync, B: Backend<T>> Neg for Value<T, B> {
    type Output = Value<T, B>;
    fn neg(self) -> Value<T, B> { unop_node(self, Op::Neg) }
}

impl<T: Float + Send + Sync, B: Backend<T>> Neg for &Value<T, B> {
    type Output = Value<T, B>;
    fn neg(self) -> Value<T, B> { -(self.clone()) }
}

impl<T: Float + Send + Sync, B: Backend<T>> Value<T, B> {
    pub fn pow(&self, exponent: T) -> Value<T, B> {
        unop_node(self.clone(), Op::Pow(exponent))
    }

    pub fn exp(&self) -> Value<T, B> { unop_node(self.clone(), Op::Exp) }
    pub fn log(&self) -> Value<T, B> { unop_node(self.clone(), Op::Log) }
    pub fn relu(&self) -> Value<T, B> { unop_node(self.clone(), Op::Relu) }
    pub fn sigmoid(&self) -> Value<T, B> { unop_node(self.clone(), Op::Sigmoid) }
    pub fn tanh_val(&self) -> Value<T, B> { unop_node(self.clone(), Op::Tanh) }
    pub fn sum(&self) -> Value<T, B> { unop_node(self.clone(), Op::Sum) }
    pub fn mean(&self) -> Value<T, B> { unop_node(self.clone(), Op::Mean) }
    pub fn min_val(&self) -> Value<T, B> { unop_node(self.clone(), Op::Min) }
    pub fn max_val(&self) -> Value<T, B> { unop_node(self.clone(), Op::Max) }
}
