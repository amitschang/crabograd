use ndarray::ArrayD;
use num_traits::Float;

use crate::error::GradientError;
use crate::graph::topo_sort;
use crate::ops::Op;
use crate::value::Value;

fn require_data<T: Float + Send + Sync>(node: &Value<T>) -> Result<ArrayD<T>, GradientError> {
    node.lock_inner()
        .data
        .clone()
        .ok_or_else(|| GradientError::new("node has no data; was eval() called?"))
}

impl<T: Float + Send + Sync> Value<T> {
    /// Run reverse-mode automatic differentiation from this (scalar) value.
    ///
    /// Lazily evaluates the forward pass first, then propagates gradients.
    /// Returns `Err` if `self` is not a scalar (0-d array). Call `.sum()`,
    /// `.mean()`, etc. first to reduce array-valued results.
    pub fn backward(&self) -> Result<(), GradientError> {
        // Ensure forward pass has run
        self.eval()?;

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
            root.grad = Some(ArrayD::from_elem(data.raw_dim(), T::one()));
        }

        let topo = topo_sort(self);

        // Walk in reverse topological order
        for node in topo.iter().rev() {
            let inner = node.lock_inner();

            let grad = match &inner.grad {
                Some(g) => g.clone(),
                None => continue,
            };

            let op = match &inner.op {
                Some(o) => o,
                None => continue, // leaf
            };

            let data = inner.data.as_ref()
                .ok_or_else(|| GradientError::new("node has no data during backward"))?;
            let children = inner.children.clone();

            match op {
                Op::Add => {
                    drop(inner);
                    accumulate_grad(&children[0], &grad)?;
                    accumulate_grad(&children[1], &grad)?;
                }
                Op::Sub => {
                    let neg_grad = grad.mapv(|v| v.neg());
                    drop(inner);
                    accumulate_grad(&children[0], &grad)?;
                    accumulate_grad(&children[1], &neg_grad)?;
                }
                Op::Mul => {
                    let ld = require_data(&children[0])?;
                    let rd = require_data(&children[1])?;
                    let gl = &grad * &rd;
                    let gr = &grad * &ld;
                    drop(inner);
                    accumulate_grad(&children[0], &gl)?;
                    accumulate_grad(&children[1], &gr)?;
                }
                Op::Div => {
                    // d/dx (x/y) = 1/y,  d/dy (x/y) = -x/y²
                    let ld = require_data(&children[0])?;
                    let rd = require_data(&children[1])?;
                    let gl = grad.mapv(|g| g) / &rd;
                    let gr = (&grad * &ld).mapv(|v| v.neg()) / rd.mapv(|v| v * v);
                    drop(inner);
                    accumulate_grad(&children[0], &gl)?;
                    accumulate_grad(&children[1], &gr)?;
                }
                Op::Neg => {
                    let neg_grad = grad.mapv(|v| v.neg());
                    drop(inner);
                    accumulate_grad(&children[0], &neg_grad)?;
                }
                Op::Pow(exponent) => {
                    // d/dx (x^n) = n * x^(n-1)
                    let e = *exponent;
                    let base = require_data(&children[0])?;
                    let one = T::one();
                    let local = base.mapv(|b| e * b.powf(e - one));
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Exp => {
                    // d/dx exp(x) = exp(x) = output
                    let g = &grad * data;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Log => {
                    // d/dx ln(x) = 1/x
                    let base = require_data(&children[0])?;
                    let g = grad / &base;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Relu => {
                    let base = require_data(&children[0])?;
                    let zero = T::zero();
                    let one = T::one();
                    let mask = base.mapv(|v| if v > zero { one } else { zero });
                    let g = &grad * &mask;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Sigmoid => {
                    // σ'(x) = σ(x) · (1 - σ(x))
                    let one = T::one();
                    let local = data.mapv(|s| s * (one - s));
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Tanh => {
                    // tanh'(x) = 1 - tanh²(x)
                    let one = T::one();
                    let local = data.mapv(|t| one - t * t);
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Sum => {
                    // d/dx sum(x) = ones_like(x) · upstream
                    let child_data = require_data(&children[0])?;
                    let scalar_grad = grad.first().copied().unwrap();
                    let g = ArrayD::from_elem(child_data.raw_dim(), scalar_grad);
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Mean => {
                    // d/dx mean(x) = (1/n) · upstream
                    let child_data = require_data(&children[0])?;
                    let n = T::from(child_data.len()).unwrap();
                    let scalar_grad = grad.first().copied().unwrap() / n;
                    let g = ArrayD::from_elem(child_data.raw_dim(), scalar_grad);
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Min => {
                    // Subgradient: distribute upstream equally among min elements
                    let child_data = require_data(&children[0])?;
                    let min_val = data.first().copied().unwrap();
                    let scalar_grad = grad.first().copied().unwrap();
                    let count = child_data.iter().filter(|&&v| v == min_val).count();
                    let share = scalar_grad / T::from(count).unwrap();
                    let g = child_data.mapv(|v| if v == min_val { share } else { T::zero() });
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
                Op::Max => {
                    // Subgradient: distribute upstream equally among max elements
                    let child_data = require_data(&children[0])?;
                    let max_val = data.first().copied().unwrap();
                    let scalar_grad = grad.first().copied().unwrap();
                    let count = child_data.iter().filter(|&&v| v == max_val).count();
                    let share = scalar_grad / T::from(count).unwrap();
                    let g = child_data.mapv(|v| if v == max_val { share } else { T::zero() });
                    drop(inner);
                    accumulate_grad(&children[0], &g)?;
                }
            }
        }

        Ok(())
    }
}

/// Accumulate gradient into a node (add to existing, or set if first time).
/// If the gradient was broadcast during the forward pass (e.g. scalar + array),
/// reduce it back to the node's data shape by summing over broadcast dimensions.
fn accumulate_grad<T: Float + Send + Sync>(node: &Value<T>, grad: &ArrayD<T>) -> Result<(), GradientError> {
    let mut inner = node.lock_inner();
    if !inner.requires_grad {
        return Ok(());
    }
    let target_shape = inner.data.as_ref()
        .ok_or_else(|| GradientError::new("node has no data during gradient accumulation"))?
        .shape();
    let reduced = reduce_to_shape(grad, target_shape);
    match &inner.grad {
        Some(existing) => {
            inner.grad = Some(existing + &reduced);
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
