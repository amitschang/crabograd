use ndarray::ArrayD;
use num_traits::Float;

use crate::error::GradientError;
use crate::graph::topo_sort;
use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync> Value<T> {
    /// Run reverse-mode automatic differentiation from this (scalar) value.
    ///
    /// Zeros all gradients in the graph first (clean slate), then propagates
    /// gradients as `Value` nodes on the computation graph, enabling
    /// higher-order differentiation.
    ///
    /// Returns `Err` if `self` is not a scalar (0-d array). Call `.sum()`,
    /// `.mean()`, etc. first to reduce array-valued results.
    pub fn backward(&self) -> Result<(), GradientError> {
        self.eval()?;
        let topo = topo_sort(self);

        // Zero all gradients for a clean slate.
        for node in &topo {
            node.zero_grad();
        }

        self.backward_pass(&topo)
    }

    /// Run reverse-mode automatic differentiation, accumulating gradients
    /// onto any existing gradients instead of zeroing first.
    ///
    /// Useful for multi-loss objectives or mini-batch gradient accumulation.
    pub fn backward_accumulate(&self) -> Result<(), GradientError> {
        self.eval()?;
        let topo = topo_sort(self);
        self.backward_pass(&topo)
    }

    /// Shared backward implementation: seed the root and propagate gradients.
    fn backward_pass(&self, topo: &[Value<T>]) -> Result<(), GradientError> {

        // Seed: d(self)/d(self) = 1
        {
            let mut root = self.lock_inner();
            let data = root.data.as_ref()
                .ok_or_else(|| GradientError::new("root node has no data after eval"))?;
            if data.ndim() != 0 {
                return Err(GradientError::new(
                    "backward() requires a scalar root; call .sum() or .mean() first",
                ));
            }
            root.grad = Some(Value::from_array(ArrayD::from_elem(data.raw_dim(), T::one())).no_grad());
        }

        // Walk in reverse topological order
        for node in topo.iter().rev() {
            let (grad, op_tag, children) = {
                let inner = node.lock_inner();

                let grad = match &inner.grad {
                    Some(g) => g.clone(),
                    None => continue,
                };

                let op = match &inner.op {
                    Some(o) => o,
                    None => continue, // leaf
                };

                // Extract what we need before dropping the lock.
                // For ops that need evaluated data for constant masks, we
                // read it here. For graph-traced ops, we use child Values.
                let tag = op_to_tag(op, &inner);
                let children = inner.children.clone();

                (grad, tag, children)
            };
            // Lock is dropped — safe to do Value operations now.

            match op_tag {
                OpTag::Add => {
                    accumulate_grad(&children[0], grad.clone())?;
                    accumulate_grad(&children[1], grad)?;
                }
                OpTag::Sub => {
                    accumulate_grad(&children[0], grad.clone())?;
                    accumulate_grad(&children[1], -&grad)?;
                }
                OpTag::Mul => {
                    accumulate_grad(&children[0], &grad * &children[1])?;
                    accumulate_grad(&children[1], &grad * &children[0])?;
                }
                OpTag::Div => {
                    // d/dx (x/y) = 1/y,  d/dy (x/y) = -x/y²
                    accumulate_grad(&children[0], &grad / &children[1])?;
                    accumulate_grad(&children[1],
                        -(&grad * &children[0]) / children[1].pow(T::from(2.0).unwrap()))?;
                }
                OpTag::Neg => {
                    accumulate_grad(&children[0], -&grad)?;
                }
                OpTag::Pow(e) => {
                    // d/dx (x^n) = n * x^(n-1)
                    let one = T::one();
                    let n = Value::scalar(e).no_grad();
                    let g = &grad * &n * children[0].pow(e - one);
                    accumulate_grad(&children[0], g)?;
                }
                OpTag::Exp => {
                    // d/dx exp(x) = exp(x) = output
                    accumulate_grad(&children[0], &grad * node)?;
                }
                OpTag::Log => {
                    // d/dx ln(x) = 1/x
                    accumulate_grad(&children[0], &grad / &children[0])?;
                }
                OpTag::Relu(mask) => {
                    let mask_val = Value::from_array(mask).no_grad();
                    accumulate_grad(&children[0], &grad * &mask_val)?;
                }
                OpTag::Sigmoid => {
                    // σ'(x) = σ(x) · (1 - σ(x))
                    let one = Value::scalar(T::one()).no_grad();
                    accumulate_grad(&children[0], &grad * node * (one - node))?;
                }
                OpTag::Tanh => {
                    // tanh'(x) = 1 - tanh²(x)
                    let one = Value::scalar(T::one()).no_grad();
                    accumulate_grad(&children[0], &grad * (one - node * node))?;
                }
                OpTag::Sum(child_shape) => {
                    let ones = Value::from_array(ArrayD::from_elem(child_shape, T::one())).no_grad();
                    accumulate_grad(&children[0], &grad * ones)?;
                }
                OpTag::Mean(child_shape, n) => {
                    let scale = Value::from_array(ArrayD::from_elem(child_shape, T::one() / n)).no_grad();
                    accumulate_grad(&children[0], &grad * scale)?;
                }
                OpTag::Min(mask) | OpTag::Max(mask) => {
                    let mask_val = Value::from_array(mask).no_grad();
                    accumulate_grad(&children[0], &grad * mask_val)?;
                }
            }
        }

        Ok(())
    }
}

/// Lightweight enum that carries the data extracted under the lock, so we can
/// drop the lock before performing Value operations.
enum OpTag<T: Float + Send + Sync> {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Pow(T),
    Exp,
    Log,
    Relu(ArrayD<T>),
    Sigmoid,
    Tanh,
    Sum(ndarray::IxDyn),
    Mean(ndarray::IxDyn, T),
    Min(ArrayD<T>),
    Max(ArrayD<T>),
}

/// Convert Op + Inner data into an OpTag that carries any constant data needed
/// for the backward pass, so we can drop the lock on Inner.
fn op_to_tag<T: Float + Send + Sync>(op: &Op<T>, inner: &crate::inner::Inner<T>) -> OpTag<T> {
    match op {
        Op::Add => OpTag::Add,
        Op::Sub => OpTag::Sub,
        Op::Mul => OpTag::Mul,
        Op::Div => OpTag::Div,
        Op::Neg => OpTag::Neg,
        Op::Pow(e) => OpTag::Pow(*e),
        Op::Exp => OpTag::Exp,
        Op::Log => OpTag::Log,
        Op::Relu => {
            let base = inner.children[0].lock_inner().data.clone().unwrap();
            let zero = T::zero();
            let one = T::one();
            OpTag::Relu(base.mapv(|v| if v > zero { one } else { zero }))
        }
        Op::Sigmoid => OpTag::Sigmoid,
        Op::Tanh => OpTag::Tanh,
        Op::Sum => {
            let child_shape = inner.children[0].lock_inner().data.as_ref().unwrap().raw_dim();
            OpTag::Sum(child_shape)
        }
        Op::Mean => {
            let child_data = inner.children[0].lock_inner().data.clone().unwrap();
            let n = T::from(child_data.len()).unwrap();
            OpTag::Mean(child_data.raw_dim(), n)
        }
        Op::Min => {
            let child_data = inner.children[0].lock_inner().data.clone().unwrap();
            let data = inner.data.as_ref().unwrap();
            let min_val = data.first().copied().unwrap();
            let count = child_data.iter().filter(|&&v| v == min_val).count();
            let share = T::one() / T::from(count).unwrap();
            OpTag::Min(child_data.mapv(|v| if v == min_val { share } else { T::zero() }))
        }
        Op::Max => {
            let child_data = inner.children[0].lock_inner().data.clone().unwrap();
            let data = inner.data.as_ref().unwrap();
            let max_val = data.first().copied().unwrap();
            let count = child_data.iter().filter(|&&v| v == max_val).count();
            let share = T::one() / T::from(count).unwrap();
            OpTag::Max(child_data.mapv(|v| if v == max_val { share } else { T::zero() }))
        }
    }
}

/// Accumulate gradient into a node (add to existing, or set if first time).
/// If the gradient was broadcast during the forward pass (e.g. scalar + array),
/// reduce it back to the node's data shape by summing over broadcast dimensions.
fn accumulate_grad<T: Float + Send + Sync>(node: &Value<T>, grad: Value<T>) -> Result<(), GradientError> {
    let inner = node.lock_inner();
    if !inner.requires_grad {
        return Ok(());
    }

    // Reduce broadcast dimensions: evaluate the grad to get its shape,
    // compare with the node's data shape, and reduce if necessary.
    let target_shape = inner.data.as_ref()
        .ok_or_else(|| GradientError::new("node has no data during gradient accumulation"))?
        .shape()
        .to_vec();
    drop(inner);

    let grad_data = grad.data();
    let reduced = if grad_data.shape() == target_shape.as_slice() {
        grad
    } else {
        Value::from_array(reduce_to_shape(&grad_data, &target_shape)).no_grad()
    };

    let mut inner = node.lock_inner();
    match &inner.grad {
        Some(existing) => {
            let sum = existing + &reduced;
            inner.grad = Some(sum);
        }
        None => {
            inner.grad = Some(reduced);
        }
    }
    Ok(())
}

/// Sum `grad` along any axes that were broadcast to go from `target_shape` to
/// `grad.shape()`. Handles both leading-dimension broadcasts (e.g. [] → [4])
/// and per-axis broadcasts (e.g. [1,3] → [2,3]).
fn reduce_to_shape<T: Float + Send + Sync>(grad: &ArrayD<T>, target_shape: &[usize]) -> ArrayD<T> {
    let grad_shape = grad.shape();
    if grad_shape == target_shape {
        return grad.clone();
    }

    // Scalar target: just sum everything
    if target_shape.is_empty() {
        let total = grad.iter().copied().fold(T::zero(), |a, b| a + b);
        return ArrayD::from_elem(ndarray::IxDyn(&[]), total);
    }

    let mut result = grad.clone();

    // Sum over leading axes that don't exist in target
    let extra = result.ndim() - target_shape.len();
    for _ in 0..extra {
        result = result.sum_axis(ndarray::Axis(0));
    }

    // Sum over axes where target has size 1 but grad doesn't
    for (ax, &tgt) in target_shape.iter().enumerate() {
        if tgt == 1 && result.shape()[ax] != 1 {
            result = result.sum_axis(ndarray::Axis(ax)).insert_axis(ndarray::Axis(ax));
        }
    }

    result
}
