use std::collections::HashSet;

use ndarray::ArrayD;
use num_traits::Float;

use crate::ops::Op;
use crate::value::Value;

impl<T: Float + Send + Sync + 'static> Value<T> {
    /// Run reverse-mode automatic differentiation from this (scalar) value.
    ///
    /// Panics if `self` is not a scalar (0-d array). Call `.sum()` first to
    /// reduce array-valued results to a scalar loss.
    pub fn backward(&self) {
        // Seed: d(self)/d(self) = 1
        {
            let mut root = self.lock_inner();
            assert!(
                root.data.ndim() == 0,
                "backward() requires a scalar root; call .sum() first"
            );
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
                    // upstream grad is scalar; broadcast it to child shape
                    let scalar_grad = grad.iter().next().copied().unwrap_or(T::zero());
                    let g = ArrayD::from_elem(child_shape, scalar_grad);
                    drop(inner);
                    accumulate_grad(&children[0], &g);
                }
            }
        }
    }
}

/// Accumulate gradient into a node (add to existing, or set if first time).
fn accumulate_grad<T: Float + Send + Sync + 'static>(node: &Value<T>, grad: &ArrayD<T>) {
    let mut inner = node.lock_inner();
    if !inner.requires_grad {
        return;
    }
    match &inner.grad {
        Some(existing) => {
            inner.grad = Some(existing + grad);
        }
        None => {
            inner.grad = Some(grad.clone());
        }
    }
}

/// Build a topological ordering via DFS using pointer identity.
fn topo_sort<T: Float + Send + Sync + 'static>(root: &Value<T>) -> Vec<Value<T>> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<Value<T>> = Vec::new();

    fn dfs<T: Float + Send + Sync + 'static>(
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
