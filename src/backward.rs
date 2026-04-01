use num_traits::Float;

use crate::backend::Backend;
use crate::error::GradientError;
use crate::graph::topo_sort;
use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync, B: Backend<T>> Value<T, B> {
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
    fn backward_pass(&self, topo: &[Value<T, B>]) -> Result<(), GradientError> {

        // Seed: d(self)/d(self) = 1
        {
            let mut root = self.lock_inner();
            let data = root.data.as_ref()
                .ok_or_else(|| GradientError::new("root node has no data after eval"))?;
            let shape = B::shape(data);
            if !shape.is_empty() {
                return Err(GradientError::new(
                    "backward() requires a scalar root; call .sum() or .mean() first",
                ));
            }
            let backend = root.backend.clone();
            root.grad = Some(Value::from_backend_array(backend.full(shape, T::one()), backend.clone()).no_grad());
        }

        // Walk in reverse topological order
        for node in topo.iter().rev() {
            let (grad, op_tag, children, backend) = {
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
                let tag = op_to_tag::<T, B>(op, &inner);
                let children = inner.children.clone();
                let backend = inner.backend.clone();

                (grad, tag, children, backend)
            };
            // Lock is dropped — safe to do Value operations now.

            match op_tag {
                OpTag::Add => {
                    accumulate_grad::<T, B>(&children[0], grad.clone())?;
                    accumulate_grad::<T, B>(&children[1], grad)?;
                }
                OpTag::Sub => {
                    accumulate_grad::<T, B>(&children[0], grad.clone())?;
                    accumulate_grad::<T, B>(&children[1], -&grad)?;
                }
                OpTag::Mul => {
                    accumulate_grad::<T, B>(&children[0], &grad * &children[1])?;
                    accumulate_grad::<T, B>(&children[1], &grad * &children[0])?;
                }
                OpTag::Div => {
                    // d/dx (x/y) = 1/y,  d/dy (x/y) = -x/y²
                    accumulate_grad::<T, B>(&children[0], &grad / &children[1])?;
                    accumulate_grad::<T, B>(&children[1],
                        -(&grad * &children[0]) / children[1].pow(T::from(2.0).unwrap()))?;
                }
                OpTag::Neg => {
                    accumulate_grad::<T, B>(&children[0], -&grad)?;
                }
                OpTag::Pow(e) => {
                    // d/dx (x^n) = n * x^(n-1)
                    let one = T::one();
                    let n = Value::<T, B>::scalar_on(&backend, e).no_grad();
                    let g = &grad * &n * children[0].pow(e - one);
                    accumulate_grad::<T, B>(&children[0], g)?;
                }
                OpTag::Exp => {
                    // d/dx exp(x) = exp(x) = output
                    accumulate_grad::<T, B>(&children[0], &grad * node)?;
                }
                OpTag::Log => {
                    // d/dx ln(x) = 1/x
                    accumulate_grad::<T, B>(&children[0], &grad / &children[0])?;
                }
                OpTag::Relu(mask) => {
                    let mask_val = Value::<T, B>::from_backend_array(mask, backend).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * &mask_val)?;
                }
                OpTag::Sigmoid => {
                    // σ'(x) = σ(x) · (1 - σ(x))
                    let one = Value::<T, B>::scalar_on(&backend, T::one()).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * node * (one - node))?;
                }
                OpTag::Tanh => {
                    // tanh'(x) = 1 - tanh²(x)
                    let one = Value::<T, B>::scalar_on(&backend, T::one()).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * (one - node * node))?;
                }
                OpTag::Sum(child_shape) => {
                    let ones = Value::<T, B>::from_backend_array(backend.full(&child_shape, T::one()), backend.clone()).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * ones)?;
                }
                OpTag::Mean(child_shape, n) => {
                    let scale = Value::<T, B>::from_backend_array(backend.full(&child_shape, T::one() / n), backend.clone()).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * scale)?;
                }
                OpTag::Min(mask) | OpTag::Max(mask) => {
                    let mask_val = Value::<T, B>::from_backend_array(mask, backend).no_grad();
                    accumulate_grad::<T, B>(&children[0], &grad * mask_val)?;
                }
            }
        }

        Ok(())
    }
}

/// Lightweight enum that carries the data extracted under the lock, so we can
/// drop the lock before performing Value operations.
enum OpTag<T: Float + Send + Sync, B: Backend<T>> {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Pow(T),
    Exp,
    Log,
    Relu(B::Array),
    Sigmoid,
    Tanh,
    Sum(Vec<usize>),
    Mean(Vec<usize>, T),
    Min(B::Array),
    Max(B::Array),
}

/// Convert Op + Inner data into an OpTag that carries any constant data needed
/// for the backward pass, so we can drop the lock on Inner.
fn op_to_tag<T: Float + Send + Sync, B: Backend<T>>(op: &Op<T>, inner: &crate::inner::Inner<T, B>) -> OpTag<T, B> {
    let backend = &inner.backend;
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
            OpTag::Relu(backend.relu_mask(&base))
        }
        Op::Sigmoid => OpTag::Sigmoid,
        Op::Tanh => OpTag::Tanh,
        Op::Sum => {
            let child_data = inner.children[0].lock_inner().data.as_ref().unwrap().clone();
            OpTag::Sum(B::shape(&child_data).to_vec())
        }
        Op::Mean => {
            let child_data = inner.children[0].lock_inner().data.as_ref().unwrap().clone();
            let n = T::from(B::len(&child_data)).unwrap();
            OpTag::Mean(B::shape(&child_data).to_vec(), n)
        }
        Op::Min => {
            let child_data = inner.children[0].lock_inner().data.clone().unwrap();
            let data = inner.data.as_ref().unwrap();
            let min_val = B::first(data);
            OpTag::Min(backend.min_mask(&child_data, min_val))
        }
        Op::Max => {
            let child_data = inner.children[0].lock_inner().data.clone().unwrap();
            let data = inner.data.as_ref().unwrap();
            let max_val = B::first(data);
            OpTag::Max(backend.max_mask(&child_data, max_val))
        }
    }
}

/// Accumulate gradient into a node (add to existing, or set if first time).
/// If the gradient was broadcast during the forward pass (e.g. scalar + array),
/// reduce it back to the node's data shape by summing over broadcast dimensions.
fn accumulate_grad<T: Float + Send + Sync, B: Backend<T>>(node: &Value<T, B>, grad: Value<T, B>) -> Result<(), GradientError> {
    let inner = node.lock_inner();
    if !inner.requires_grad {
        return Ok(());
    }

    // Reduce broadcast dimensions: evaluate the grad to get its shape,
    // compare with the node's data shape, and reduce if necessary.
    let node_data = inner.data.as_ref()
        .ok_or_else(|| GradientError::new("node has no data during gradient accumulation"))?;
    let target_shape = B::shape(node_data).to_vec();
    drop(inner);

    let grad_nd = grad.data();
    let reduced = if grad_nd.shape() == target_shape.as_slice() {
        grad
    } else {
        let backend = node.backend();
        Value::<T, B>::from_backend_array(backend.reduce_to_shape(&backend.from_ndarray(grad_nd), &target_shape), backend.clone()).no_grad()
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
