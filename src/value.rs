use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use ndarray::ArrayD;
use num_traits::Float;

use crate::inner::Inner;

/// A differentiable value wrapping an N-dimensional array.
///
/// `Value` is cheaply cloneable (reference-counted). Multiple variables can
/// share the same underlying node in the computation graph.
pub struct Value<T: Float + Send + Sync>(pub(crate) Arc<Mutex<Inner<T>>>);

// Manual Clone — derive can't see through the trait bounds easily.
impl<T: Float + Send + Sync> Clone for Value<T> {
    fn clone(&self) -> Self {
        Value(Arc::clone(&self.0))
    }
}

impl<T: Float + Send + Sync> Value<T> {
    // -- constructors -------------------------------------------------------

    /// Create a scalar (0-dimensional) leaf value. Tracks gradients by default.
    pub fn scalar(val: T) -> Self {
        let data = ArrayD::from_elem(ndarray::IxDyn(&[]), val);
        Value(Arc::new(Mutex::new(Inner::new(data, true))))
    }

    /// Create a leaf value from an existing ndarray. Tracks gradients by default.
    pub fn from_array(arr: ArrayD<T>) -> Self {
        Value(Arc::new(Mutex::new(Inner::new(arr, true))))
    }

    /// Disable gradient tracking for this value.
    pub fn no_grad(self) -> Self {
        self.lock_inner().requires_grad = false;
        self
    }

    // -- internal -----------------------------------------------------------

    pub(crate) fn from_inner(inner: Inner<T>) -> Self {
        Value(Arc::new(Mutex::new(inner)))
    }

    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, Inner<T>> {
        self.0.lock().expect("poisoned mutex")
    }

    /// Pointer-based identity (used for visited-set in backward).
    pub(crate) fn ptr(&self) -> *const Mutex<Inner<T>> {
        Arc::as_ptr(&self.0)
    }

    // -- accessors ----------------------------------------------------------

    /// Return a copy of the underlying data array.
    pub fn data(&self) -> ArrayD<T> {
        self.lock_inner().data.clone()
    }

    /// Return a copy of the accumulated gradient, if any.
    pub fn grad(&self) -> Option<ArrayD<T>> {
        self.lock_inner().grad.clone()
    }

    /// Reset the gradient to `None`.
    pub fn zero_grad(&self) {
        self.lock_inner().grad = None;
    }

    /// Run backward and extract gradients for the given parameters.
    ///
    /// Accepts a single `&Value`, a tuple of `&Value`s (up to 6), or a
    /// `&[Value<T>]` / `Vec<Value<T>>` for arbitrary counts.
    ///
    /// Returns `Option<ArrayD<T>>` per parameter (matching the input shape).
    pub fn gradients<G: Gradients<T>>(&self, wrt: G) -> Result<G::Output, crate::error::GradientError> {
        self.backward()?;
        Ok(wrt.collect_grads())
    }
}

pub trait Gradients<T: Float + Send + Sync> {
    type Output;
    fn collect_grads(&self) -> Self::Output;
}

impl<T: Float + Send + Sync> Gradients<T> for &Value<T> {
    type Output = Option<ArrayD<T>>;
    fn collect_grads(&self) -> Self::Output { self.grad() }
}

impl<T: Float + Send + Sync> Gradients<T> for &[Value<T>] {
    type Output = Vec<Option<ArrayD<T>>>;
    fn collect_grads(&self) -> Self::Output { self.iter().map(|v| v.grad()).collect() }
}

impl<T: Float + Send + Sync> Gradients<T> for Vec<&Value<T>> {
    type Output = Vec<Option<ArrayD<T>>>;
    fn collect_grads(&self) -> Self::Output { self.iter().map(|v| v.grad()).collect() }
}

macro_rules! impl_gradients_tuple {
    ($($idx:tt),+) => {
        impl<'a, T: Float + Send + Sync> Gradients<T> for ( $( impl_gradients_tuple!(@ref_val $idx, 'a, T), )+ ) {
            type Output = ( $( impl_gradients_tuple!(@opt $idx, T), )+ );
            fn collect_grads(&self) -> Self::Output {
                ( $( self.$idx.grad(), )+ )
            }
        }
    };
    (@ref_val $idx:tt, $lt:lifetime, $T:ident) => { &$lt Value<$T> };
    (@opt $idx:tt, $T:ident) => { Option<ArrayD<$T>> };
}

impl_gradients_tuple!(0);
impl_gradients_tuple!(0, 1);
impl_gradients_tuple!(0, 1, 2);
impl_gradients_tuple!(0, 1, 2, 3);
impl_gradients_tuple!(0, 1, 2, 3, 4);
impl_gradients_tuple!(0, 1, 2, 3, 4, 5);

// -- Display / Debug --------------------------------------------------------

impl<T: Float + Send + Sync + fmt::Display + 'static> fmt::Display for Value<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.lock_inner();
        write!(
            f,
            "Value(shape={:?}, requires_grad={}, data={})",
            inner.data.shape(),
            inner.requires_grad,
            inner.data,
        )
    }
}

impl<T: Float + Send + Sync + fmt::Debug + fmt::Display + 'static> fmt::Debug for Value<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.lock_inner();
        f.debug_struct("Value")
            .field("shape", &inner.data.shape())
            .field("data", &inner.data)
            .field("requires_grad", &inner.requires_grad)
            .field("has_grad", &inner.grad.is_some())
            .field("op", &inner.op.as_ref().map(|o| format!("{o:?}")))
            .finish()
    }
}
