use ndarray::{ArrayD, IxDyn};
use num_traits::Float;

/// Abstraction over the storage and computation engine for tensor data.
///
/// The default implementation ([`NdarrayBackend`]) uses `ndarray::ArrayD<T>`
/// on the CPU.  Alternate backends (e.g. GPU) can be added by implementing
/// this trait for a new type and parameterising [`crate::value::Value`] with it.
pub trait Backend<T: Float + Send + Sync>: Clone + Send + Sync {
    /// The concrete array type used by this backend.
    type Array: Clone + Send + Sync;

    // -- constructors -------------------------------------------------------

    /// Create a 0-d (scalar) array holding `val`.
    fn scalar(&self, val: T) -> Self::Array;

    /// Create an array from an existing `ndarray`.
    fn from_ndarray(&self, arr: ArrayD<T>) -> Self::Array;

    /// Create an array filled with `val` in the given shape.
    fn full(&self, shape: &[usize], val: T) -> Self::Array;

    // -- accessors ----------------------------------------------------------

    /// Return the shape of `a`.
    fn shape(a: &Self::Array) -> &[usize];

    /// Convert to an `ArrayD<T>` (for user-facing `.data()`).
    fn to_ndarray(a: &Self::Array) -> ArrayD<T>;

    /// Number of elements.
    fn len(a: &Self::Array) -> usize {
        Self::shape(a).iter().product()
    }

    /// Raw dim (ndarray IxDyn) — useful for backward helpers.
    fn raw_dim(a: &Self::Array) -> IxDyn {
        IxDyn(Self::shape(a))
    }

    // -- element-wise binary ops -------------------------------------------

    fn add(&self, a: &Self::Array, b: &Self::Array) -> Self::Array;
    fn sub(&self, a: &Self::Array, b: &Self::Array) -> Self::Array;
    fn mul(&self, a: &Self::Array, b: &Self::Array) -> Self::Array;
    fn div(&self, a: &Self::Array, b: &Self::Array) -> Self::Array;

    // -- element-wise unary ops --------------------------------------------

    fn neg(&self, a: &Self::Array) -> Self::Array;
    fn pow(&self, a: &Self::Array, exponent: T) -> Self::Array;
    fn exp(&self, a: &Self::Array) -> Self::Array;
    fn ln(&self, a: &Self::Array) -> Self::Array;
    fn relu(&self, a: &Self::Array) -> Self::Array;
    fn sigmoid(&self, a: &Self::Array) -> Self::Array;
    fn tanh(&self, a: &Self::Array) -> Self::Array;

    // -- reductions --------------------------------------------------------

    fn sum(&self, a: &Self::Array) -> Self::Array;
    fn mean(&self, a: &Self::Array) -> Self::Array;
    fn min(&self, a: &Self::Array) -> Self::Array;
    fn max(&self, a: &Self::Array) -> Self::Array;

    // -- backward helpers --------------------------------------------------

    /// Build a relu mask: 1 where input > 0, 0 elsewhere.
    fn relu_mask(&self, a: &Self::Array) -> Self::Array;

    /// Build a min-mask: equal share (1/count) where `a[i] == min_val`, 0 elsewhere.
    fn min_mask(&self, a: &Self::Array, min_val: T) -> Self::Array;

    /// Build a max-mask: equal share (1/count) where `a[i] == max_val`, 0 elsewhere.
    fn max_mask(&self, a: &Self::Array, max_val: T) -> Self::Array;

    /// Reduce `grad` to `target_shape` by summing along broadcast dimensions.
    fn reduce_to_shape(&self, grad: &Self::Array, target_shape: &[usize]) -> Self::Array;

    /// First element of the array (used to extract min/max scalar).
    fn first(a: &Self::Array) -> T;
}

// ---------------------------------------------------------------------------
// NdarrayBackend — CPU implementation
// ---------------------------------------------------------------------------

/// CPU backend backed by `ndarray::ArrayD<T>`.
#[derive(Clone, Debug)]
pub struct NdarrayBackend;

impl<T: Float + Send + Sync> Backend<T> for NdarrayBackend {
    type Array = ArrayD<T>;

    // -- constructors -------------------------------------------------------

    fn scalar(&self, val: T) -> ArrayD<T> {
        ArrayD::from_elem(IxDyn(&[]), val)
    }

    fn from_ndarray(&self, arr: ArrayD<T>) -> ArrayD<T> {
        arr
    }

    fn full(&self, shape: &[usize], val: T) -> ArrayD<T> {
        ArrayD::from_elem(IxDyn(shape), val)
    }

    // -- accessors ----------------------------------------------------------

    fn shape(a: &ArrayD<T>) -> &[usize] {
        a.shape()
    }

    fn to_ndarray(a: &ArrayD<T>) -> ArrayD<T> {
        a.clone()
    }

    // -- element-wise binary ops -------------------------------------------

    fn add(&self, a: &ArrayD<T>, b: &ArrayD<T>) -> ArrayD<T> { a + b }
    fn sub(&self, a: &ArrayD<T>, b: &ArrayD<T>) -> ArrayD<T> { a - b }
    fn mul(&self, a: &ArrayD<T>, b: &ArrayD<T>) -> ArrayD<T> { a * b }
    fn div(&self, a: &ArrayD<T>, b: &ArrayD<T>) -> ArrayD<T> { a / b }

    // -- element-wise unary ops --------------------------------------------

    fn neg(&self, a: &ArrayD<T>) -> ArrayD<T> {
        a.mapv(|v| v.neg())
    }

    fn pow(&self, a: &ArrayD<T>, exponent: T) -> ArrayD<T> {
        a.mapv(|v| v.powf(exponent))
    }

    fn exp(&self, a: &ArrayD<T>) -> ArrayD<T> {
        a.mapv(Float::exp)
    }

    fn ln(&self, a: &ArrayD<T>) -> ArrayD<T> {
        a.mapv(Float::ln)
    }

    fn relu(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let zero = T::zero();
        a.mapv(|v| if v > zero { v } else { zero })
    }

    fn sigmoid(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let one = T::one();
        a.mapv(|v| one / (one + (-v).exp()))
    }

    fn tanh(&self, a: &ArrayD<T>) -> ArrayD<T> {
        a.mapv(|v| {
            let e2x = (v + v).exp();
            (e2x - T::one()) / (e2x + T::one())
        })
    }

    // -- reductions --------------------------------------------------------

    fn sum(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let total = a.iter().copied().fold(T::zero(), |acc, x| acc + x);
        ArrayD::from_elem(IxDyn(&[]), total)
    }

    fn mean(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let n = T::from(a.len()).unwrap();
        let total = a.iter().copied().fold(T::zero(), |acc, x| acc + x);
        ArrayD::from_elem(IxDyn(&[]), total / n)
    }

    fn min(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let min = a.iter().copied().fold(T::infinity(), Float::min);
        ArrayD::from_elem(IxDyn(&[]), min)
    }

    fn max(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let max = a.iter().copied().fold(T::neg_infinity(), Float::max);
        ArrayD::from_elem(IxDyn(&[]), max)
    }

    // -- backward helpers --------------------------------------------------

    fn relu_mask(&self, a: &ArrayD<T>) -> ArrayD<T> {
        let zero = T::zero();
        let one = T::one();
        a.mapv(|v| if v > zero { one } else { zero })
    }

    fn min_mask(&self, a: &ArrayD<T>, min_val: T) -> ArrayD<T> {
        let count = a.iter().filter(|&&v| v == min_val).count();
        let share = T::one() / T::from(count).unwrap();
        a.mapv(|v| if v == min_val { share } else { T::zero() })
    }

    fn max_mask(&self, a: &ArrayD<T>, max_val: T) -> ArrayD<T> {
        let count = a.iter().filter(|&&v| v == max_val).count();
        let share = T::one() / T::from(count).unwrap();
        a.mapv(|v| if v == max_val { share } else { T::zero() })
    }

    fn reduce_to_shape(&self, grad: &ArrayD<T>, target_shape: &[usize]) -> ArrayD<T> {
        let grad_shape = grad.shape();
        if grad_shape == target_shape {
            return grad.clone();
        }

        // Scalar target: sum everything
        if target_shape.is_empty() {
            let total = grad.iter().copied().fold(T::zero(), |a, b| a + b);
            return ArrayD::from_elem(IxDyn(&[]), total);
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

    fn first(a: &ArrayD<T>) -> T {
        a.first().copied().expect("array must not be empty")
    }
}
