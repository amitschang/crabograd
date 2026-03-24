use ndarray::ArrayD;
use num_traits::Float;

use crate::error::GradientError;
use crate::graph::topo_sort;
use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync> Value<T> {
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
                    let ld = child_data(&children[0])?;
                    let rd = child_data(&children[1])?;
                    &ld + &rd
                }
                Op::Sub => {
                    let ld = child_data(&children[0])?;
                    let rd = child_data(&children[1])?;
                    &ld - &rd
                }
                Op::Mul => {
                    let ld = child_data(&children[0])?;
                    let rd = child_data(&children[1])?;
                    &ld * &rd
                }
                Op::Div => {
                    let ld = child_data(&children[0])?;
                    let rd = child_data(&children[1])?;
                    &ld / &rd
                }
                Op::Neg => {
                    let d = child_data(&children[0])?;
                    d.mapv(|v| v.neg())
                }
                Op::Pow(exponent) => {
                    let e = *exponent;
                    let d = child_data(&children[0])?;
                    d.mapv(|v| v.powf(e))
                }
                Op::Exp => {
                    let d = child_data(&children[0])?;
                    d.mapv(Float::exp)
                }
                Op::Log => {
                    let d = child_data(&children[0])?;
                    d.mapv(Float::ln)
                }
                Op::Relu => {
                    let zero = T::zero();
                    let d = child_data(&children[0])?;
                    d.mapv(|v| if v > zero { v } else { zero })
                }
                Op::Sigmoid => {
                    let one = T::one();
                    let d = child_data(&children[0])?;
                    d.mapv(|v| one / (one + (-v).exp()))
                }
                Op::Tanh => {
                    let d = child_data(&children[0])?;
                    d.mapv(|v| {
                        let e2x = (v + v).exp();
                        (e2x - T::one()) / (e2x + T::one())
                    })
                }
                Op::Sum => {
                    let d = child_data(&children[0])?;
                    let total = d.iter().copied().fold(T::zero(), |a, b| a + b);
                    ArrayD::from_elem(ndarray::IxDyn(&[]), total)
                }
                Op::Mean => {
                    let d = child_data(&children[0])?;
                    let n = T::from(d.len()).unwrap();
                    let total = d.iter().copied().fold(T::zero(), |a, b| a + b);
                    ArrayD::from_elem(ndarray::IxDyn(&[]), total / n)
                }
                Op::Min => {
                    let d = child_data(&children[0])?;
                    let min = d.iter().copied().fold(T::infinity(), Float::min);
                    ArrayD::from_elem(ndarray::IxDyn(&[]), min)
                }
                Op::Max => {
                    let d = child_data(&children[0])?;
                    let max = d.iter().copied().fold(T::neg_infinity(), Float::max);
                    ArrayD::from_elem(ndarray::IxDyn(&[]), max)
                }
            };
            drop(inner);
            node.lock_inner().data = Some(data);
        }

        Ok(())
    }
}

fn child_data<T: Float + Send + Sync>(node: &Value<T>) -> Result<ArrayD<T>, GradientError> {
    node.lock_inner()
        .data
        .clone()
        .ok_or_else(|| GradientError::new("child node has no data during eval"))
}
