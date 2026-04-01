use num_traits::Float;

use crate::backend::Backend;
use crate::ops::Op;
use crate::value::Value;

pub(crate) struct Inner<T: Float + Send + Sync, B: Backend<T>> {
    pub data: Option<B::Array>,
    pub grad: Option<Value<T, B>>,
    pub children: Vec<Value<T, B>>,
    pub op: Option<Op<T>>,
    pub requires_grad: bool,
    pub backend: B,
}

impl<T: Float + Send + Sync, B: Backend<T>> Inner<T, B> {
    pub fn new(data: B::Array, requires_grad: bool, backend: B) -> Self {
        Inner {
            data: Some(data),
            grad: None,
            children: Vec::new(),
            op: None,
            requires_grad,
            backend,
        }
    }

    pub fn from_op(
        children: Vec<Value<T, B>>,
        op: Op<T>,
        requires_grad: bool,
        backend: B,
    ) -> Self {
        Inner {
            data: None,
            grad: None,
            children,
            op: Some(op),
            requires_grad,
            backend,
        }
    }
}
