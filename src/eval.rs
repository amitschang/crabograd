use num_traits::Float;

use crate::backend::Backend;
use crate::error::GradientError;
use crate::graph::topo_sort;
use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync, B: Backend<T>> Value<T, B> {
    /// Evaluate the forward pass for this node and all its dependencies.
    ///
    /// Nodes that already have data (leaves, or previously evaluated nodes)
    /// are skipped. After this call, every node in the subgraph has `data`.
    pub fn eval(&self) -> Result<(), GradientError> {
        let topo = topo_sort(self);

        for node in &topo {
            let inner = node.lock_inner();
            if inner.data.is_some() {
                continue;
            }
            let op = inner.op.as_ref().expect("non-leaf node must have an op");
            let children = inner.children.clone();
            let data = match op {
                Op::Add => {
                    let ld = child_data::<T, B>(&children[0])?;
                    let rd = child_data::<T, B>(&children[1])?;
                    B::add(&ld, &rd)
                }
                Op::Sub => {
                    let ld = child_data::<T, B>(&children[0])?;
                    let rd = child_data::<T, B>(&children[1])?;
                    B::sub(&ld, &rd)
                }
                Op::Mul => {
                    let ld = child_data::<T, B>(&children[0])?;
                    let rd = child_data::<T, B>(&children[1])?;
                    B::mul(&ld, &rd)
                }
                Op::Div => {
                    let ld = child_data::<T, B>(&children[0])?;
                    let rd = child_data::<T, B>(&children[1])?;
                    B::div(&ld, &rd)
                }
                Op::Neg => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::neg(&d)
                }
                Op::Pow(exponent) => {
                    let e = *exponent;
                    let d = child_data::<T, B>(&children[0])?;
                    B::pow(&d, e)
                }
                Op::Exp => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::exp(&d)
                }
                Op::Log => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::ln(&d)
                }
                Op::Relu => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::relu(&d)
                }
                Op::Sigmoid => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::sigmoid(&d)
                }
                Op::Tanh => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::tanh(&d)
                }
                Op::Sum => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::sum(&d)
                }
                Op::Mean => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::mean(&d)
                }
                Op::Min => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::min(&d)
                }
                Op::Max => {
                    let d = child_data::<T, B>(&children[0])?;
                    B::max(&d)
                }
            };
            drop(inner);
            node.lock_inner().data = Some(data);
        }

        Ok(())
    }
}

fn child_data<T: Float + Send + Sync, B: Backend<T>>(node: &Value<T, B>) -> Result<B::Array, GradientError> {
    node.lock_inner()
        .data
        .clone()
        .ok_or_else(|| GradientError::new("child node has no data during eval"))
}
