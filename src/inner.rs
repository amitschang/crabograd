use ndarray::ArrayD;
use num_traits::Float;

use crate::ops::Op;
use crate::value::Value;

pub(crate) struct Inner<T: Float + Send + Sync + 'static> {
    pub data: ArrayD<T>,
    pub grad: Option<ArrayD<T>>,
    pub children: Vec<Value<T>>,
    pub op: Option<Op<T>>,
    pub requires_grad: bool,
}

impl<T: Float + Send + Sync + 'static> Inner<T> {
    pub fn new(data: ArrayD<T>, requires_grad: bool) -> Self {
        Inner {
            data,
            grad: None,
            children: Vec::new(),
            op: None,
            requires_grad,
        }
    }

    pub fn from_op(
        data: ArrayD<T>,
        children: Vec<Value<T>>,
        op: Op<T>,
        requires_grad: bool,
    ) -> Self {
        Inner {
            data,
            grad: None,
            children,
            op: Some(op),
            requires_grad,
        }
    }
}
