use std::collections::HashSet;

use ndarray::ArrayD;
use num_traits::Float;

use crate::error::GradientError;
use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync> Value<T> {
    /// Run reverse-mode automatic differentiation from this (scalar) value.
    ///
    /// Returns `Err` if `self` is not a scalar (0-d array). Call `.sum()`,
    /// `.mean()`, etc. first to reduce array-valued results.
    pub fn backward(&self) -> Result<(), GradientError> {
        // Seed: d(self)/d(self) = 1
        {
            let mut root = self.lock_inner();
            if root.data.ndim() != 0 {
                return Err(GradientError::new(
                    "backward() requires a scalar root; call .sum() or .mean() first",
                ));
            }
            root.grad = Some(ArrayD::from_elem(root.data.raw_dim(), T::one()));
        }

        // Topological sort (reverse post-order DFS)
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

            let children = inner.children.clone();

            match op {
                Op::Add => {
                    drop(inner);
                    accumulate_grad(&children[0], &grad);
                    accumulate_grad(&children[1], &grad);
                }
                Op::Sub => {
                    let neg_grad = grad.mapv(|v| v.neg());
                    drop(inner);
                    accumulate_grad(&children[0], &grad);
                    accumulate_grad(&children[1], &neg_grad);
                }
                Op::Mul => {
                    let ld = children[0].lock_inner().data.clone();
                    let rd = children[1].lock_inner().data.clone();
                    let gl = &grad * &rd;
                    let gr = &grad * &ld;
                    drop(inner);
                    accumulate_grad(&children[0], &gl);
                    accumulate_grad(&children[1], &gr);
                }
                Op::Div => {
                    // d/dx (x/y) = 1/y,  d/dy (x/y) = -x/y²
                    let ld = children[0].lock_inner().data.clone();
                    let rd = children[1].lock_inner().data.clone();
                    let gl = grad.mapv(|g| g) / &rd;
                    let gr = (&grad * &ld).mapv(|v| v.neg()) / rd.mapv(|v| v * v);
                    drop(inner);
                    accumulate_grad(&children[0], &gl);
                    accumulate_grad(&children[1], &gr);
                }
                Op::Neg => {
                    let neg_grad = grad.mapv(|v| v.neg());
                    drop(inner);
                    accumulate_grad(&children[0], &neg_grad);
                }
                Op::Pow(exponent) => {
                    // d/dx (x^n) = n * x^(n-1)
                    let base = children[0].lock_inner().data.clone();
                    let one = T::one();
                    let local: ArrayD<T> = ndarray::Zip::from(exponent)
                        .and(&base)
                        .map_collect(|&e, &b| e * b.powf(e - one));
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Exp => {
                    // d/dx exp(x) = exp(x) = output
                    let out = inner.data.clone();
                    let g = &grad * &out;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Log => {
                    // d/dx ln(x) = 1/x
                    let base = children[0].lock_inner().data.clone();
                    let g = grad / &base;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Relu => {
                    let base = children[0].lock_inner().data.clone();
                    let zero = T::zero();
                    let one = T::one();
                    let mask = base.mapv(|v| if v > zero { one } else { zero });
                    let g = &grad * &mask;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Sigmoid => {
                    // sigmoid'(x) = sig(x) * (1 - sig(x)), where sig(x) = output
                    let sig = inner.data.clone();
                    let one = T::one();
                    let local = sig.mapv(|s| s * (one - s));
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Tanh => {
                    // tanh'(x) = 1 - tanh²(x), where tanh(x) = output
                    let th = inner.data.clone();
                    let one = T::one();
                    let local = th.mapv(|t| one - t * t);
                    let g = &grad * &local;
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Sum => {
                    // d/dx sum(x) = ones_like(x) * upstream
                    let child_shape = children[0].lock_inner().data.raw_dim();
                    let scalar_grad = grad.first().copied().unwrap();
                    let g = ArrayD::from_elem(child_shape, scalar_grad);
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Mean => {
                    // d/dx mean(x) = (1/n) * ones_like(x) * upstream
                    let child_data = children[0].lock_inner().data.clone();
                    let n = T::from(child_data.len()).unwrap();
                    let scalar_grad = grad.first().copied().unwrap() / n;
                    let g = ArrayD::from_elem(child_data.raw_dim(), scalar_grad);
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Min => {
                    // Subgradient: distribute upstream equally among min elements
                    let child_data = children[0].lock_inner().data.clone();
                    let min_val = inner.data.first().copied().unwrap();
                    let scalar_grad = grad.first().copied().unwrap();
                    let count = child_data.iter().filter(|&&v| v == min_val).count();
                    let share = scalar_grad / T::from(count).unwrap();
                    let g = child_data.mapv(|v| if v == min_val { share } else { T::zero() });
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
                Op::Max => {
                    // Subgradient: distribute upstream equally among max elements
                    let child_data = children[0].lock_inner().data.clone();
                    let max_val = inner.data.first().copied().unwrap();
                    let scalar_grad = grad.first().copied().unwrap();
                    let count = child_data.iter().filter(|&&v| v == max_val).count();
                    let share = scalar_grad / T::from(count).unwrap();
                    let g = child_data.mapv(|v| if v == max_val { share } else { T::zero() });
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
            }
        }

        Ok(())
    }
}

/// Accumulate gradient into a node (add to existing, or set if first time).
/// If the gradient was broadcast during the forward pass (e.g. scalar + array),
/// reduce it back to the node's data shape by summing over broadcast dimensions.
fn accumulate_grad<T: Float + Send + Sync>(node: &Value<T>, grad: &ArrayD<T>) {
    let mut inner = node.lock_inner();
    if !inner.requires_grad {
        return;
    }
    let reduced = reduce_to_shape(grad, inner.data.shape());
    match &inner.grad {
        Some(existing) => {
            inner.grad = Some(existing + &reduced);
        }
        None => {
            inner.grad = Some(reduced);
        }
    }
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

/// Build a topological ordering via DFS using pointer identity.
fn topo_sort<T: Float + Send + Sync>(root: &Value<T>) -> Vec<Value<T>> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<Value<T>> = Vec::new();

    fn dfs<T: Float + Send + Sync>(
        node: &Value<T>,
        visited: &mut HashSet<usize>,
        order: &mut Vec<Value<T>>,
    ) {
        let id = node.ptr() as usize;
        if visited.contains(&id) {
            return;
        }
        visited.insert(id);
        let children = node.lock_inner().children.clone();
        for child in &children {
            dfs(child, visited, order);
        }
        order.push(node.clone());
    }

    dfs(root, &mut visited, &mut order);
    order
}
