use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use ndarray::ArrayD;
use num_traits::Float;

use crate::backend::{Backend, NdarrayBackend};
use crate::error::GradientError;

use crate::inner::Inner;

/// A differentiable value wrapping an N-dimensional array.
///
/// `Value` is cheaply cloneable (reference-counted). Multiple variables can
/// share the same underlying node in the computation graph.
///
/// The backend `B` defaults to [`NdarrayBackend`] (CPU). Alternate backends
/// can be selected by specifying a different type parameter.
pub struct Value<T: Float + Send + Sync, B: Backend<T> = NdarrayBackend>(pub(crate) Arc<Mutex<Inner<T, B>>>);

// Manual Clone — derive can't see through the trait bounds easily.
impl<T: Float + Send + Sync, B: Backend<T>> Clone for Value<T, B> {
    fn clone(&self) -> Self {
        Value(Arc::clone(&self.0))
    }
}

impl<T: Float + Send + Sync> Value<T> {
    // -- constructors -------------------------------------------------------

    /// Create a scalar (0-dimensional) leaf value. Tracks gradients by default.
    pub fn scalar(val: T) -> Self {
        let b = NdarrayBackend;
        Value(Arc::new(Mutex::new(Inner::new(b.scalar(val), true, b))))
    }

    /// Create a leaf value from an existing ndarray. Tracks gradients by default.
    pub fn from_array(arr: ArrayD<T>) -> Self {
        let b = NdarrayBackend;
        Value(Arc::new(Mutex::new(Inner::new(b.from_ndarray(arr), true, b))))
    }
}

impl<T: Float + Send + Sync, B: Backend<T>> Value<T, B> {
    // -- constructors (backend-generic) -------------------------------------

    /// Create a scalar (0-dimensional) leaf value on the given backend.
    pub fn scalar_on(backend: &B, val: T) -> Self {
        let data = backend.scalar(val);
        Value(Arc::new(Mutex::new(Inner::new(data, true, backend.clone()))))
    }

    /// Create a leaf value from an existing ndarray on the given backend.
    pub fn from_array_on(backend: &B, arr: ArrayD<T>) -> Self {
        let data = backend.from_ndarray(arr);
        Value(Arc::new(Mutex::new(Inner::new(data, true, backend.clone()))))
    }

    /// Disable gradient tracking for this value.
    pub fn no_grad(self) -> Self {
        self.lock_inner().requires_grad = false;
        self
    }

    // -- internal -----------------------------------------------------------

    pub(crate) fn from_inner(inner: Inner<T, B>) -> Self {
        Value(Arc::new(Mutex::new(inner)))
    }

    pub(crate) fn from_backend_array(arr: B::Array, backend: B) -> Self {
        Value(Arc::new(Mutex::new(Inner::new(arr, true, backend))))
    }

    /// Get a clone of the backend from this value.
    pub(crate) fn backend(&self) -> B {
        self.lock_inner().backend.clone()
    }

    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, Inner<T, B>> {
        self.0.lock().expect("poisoned mutex")
    }

    /// Pointer-based identity (used for visited-set in backward).
    pub(crate) fn ptr(&self) -> *const Mutex<Inner<T, B>> {
        Arc::as_ptr(&self.0)
    }

    // -- accessors ----------------------------------------------------------

    /// Return a copy of the underlying data array.
    /// Triggers lazy evaluation if the node has not been evaluated yet.
    pub fn data(&self) -> ArrayD<T> {
        self.eval().expect("eval failed in data()");
        let inner = self.lock_inner();
        B::to_ndarray(inner.data.as_ref().expect("data missing after eval"))
    }

    /// Extract the single element from a scalar (single-element) value.
    ///
    /// # Panics
    /// Panics if the underlying array contains more than one element.
    pub fn as_scalar(&self) -> T {
        self.try_as_scalar().expect("as_scalar called on a non-scalar Value")
    }

    /// Try to extract the single element from a scalar (single-element) value.
    ///
    /// Returns `Err` if the underlying array contains more than one element.
    pub fn try_as_scalar(&self) -> Result<T, GradientError> {
        let arr = self.data();
        if arr.len() != 1 {
            return Err(GradientError::new(
                format!("expected a scalar (1 element), got {} elements with shape {:?}", arr.len(), arr.shape()),
            ));
        }
        Ok(arr.first().copied().expect("ndarray with len()==1 must have a first element"))
    }

    /// Return the accumulated gradient as a `Value`, if any.
    /// The returned Value is on the computation graph, enabling higher-order
    /// differentiation by calling `.backward()` on it.
    pub fn grad(&self) -> Option<Value<T, B>> {
        self.lock_inner().grad.clone()
    }

    /// Return a copy of the gradient's underlying data array, if any.
    pub fn grad_data(&self) -> Option<ArrayD<T>> {
        self.grad().map(|v| v.data())
    }

    /// Extract the gradient as a scalar `T`.
    ///
    /// # Panics
    /// Panics if there is no gradient or it is not a single-element array.
    pub fn grad_as_scalar(&self) -> T {
        self.try_grad_as_scalar().expect("grad_as_scalar: no scalar gradient")
    }

    /// Try to extract the gradient as a scalar `T`.
    ///
    /// Returns `Err` if there is no gradient or it is not a single-element array.
    pub fn try_grad_as_scalar(&self) -> Result<T, GradientError> {
        self.grad()
            .ok_or_else(|| GradientError::new("no gradient"))?
            .try_as_scalar()
    }

    /// Reset the gradient to `None`.
    pub(crate) fn zero_grad(&self) {
        self.lock_inner().grad = None;
    }

    /// Run backward and extract gradients for the given parameters.
    pub fn gradients<G: Gradients<T, B>>(&self, wrt: G) -> Result<G::Output, crate::error::GradientError> {
        self.backward()?;
        Ok(wrt.collect_grads())
    }
}

pub trait Gradients<T: Float + Send + Sync, B: Backend<T>> {
    type Output;
    fn collect_grads(&self) -> Self::Output;
}

impl<T: Float + Send + Sync, B: Backend<T>> Gradients<T, B> for &Value<T, B> {
    type Output = Option<Value<T, B>>;
    fn collect_grads(&self) -> Self::Output { self.grad() }
}

impl<T: Float + Send + Sync, B: Backend<T>> Gradients<T, B> for &[Value<T, B>] {
    type Output = Vec<Option<Value<T, B>>>;
    fn collect_grads(&self) -> Self::Output { self.iter().map(|v| v.grad()).collect() }
}

impl<T: Float + Send + Sync, B: Backend<T>> Gradients<T, B> for Vec<&Value<T, B>> {
    type Output = Vec<Option<Value<T, B>>>;
    fn collect_grads(&self) -> Self::Output { self.iter().map(|v| v.grad()).collect() }
}

macro_rules! impl_gradients_tuple {
    ($($idx:tt),+) => {
        impl<'a, T: Float + Send + Sync, B: Backend<T>> Gradients<T, B> for ( $( impl_gradients_tuple!(@ref_val $idx, 'a, T, B), )+ ) {
            type Output = ( $( impl_gradients_tuple!(@opt $idx, T, B), )+ );
            fn collect_grads(&self) -> Self::Output {
                ( $( self.$idx.grad(), )+ )
            }
        }
    };
    (@ref_val $idx:tt, $lt:lifetime, $T:ident, $B:ident) => { &$lt Value<$T, $B> };
    (@opt $idx:tt, $T:ident, $B:ident) => { Option<Value<$T, $B>> };
}

impl_gradients_tuple!(0);
impl_gradients_tuple!(0, 1);
impl_gradients_tuple!(0, 1, 2);
impl_gradients_tuple!(0, 1, 2, 3);
impl_gradients_tuple!(0, 1, 2, 3, 4);
impl_gradients_tuple!(0, 1, 2, 3, 4, 5);

// -- Display / Debug --------------------------------------------------------

impl<T: Float + Send + Sync + fmt::Display + 'static, B: Backend<T>> fmt::Display for Value<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.lock_inner();
        match &inner.data {
            Some(data) => {
                let nd = B::to_ndarray(data);
                write!(
                    f,
                    "Value(shape={:?}, requires_grad={}, data={})",
                    nd.shape(),
                    inner.requires_grad,
                    nd,
                )
            }
            None => write!(
                f,
                "Value(<unevaluated>, requires_grad={})",
                inner.requires_grad,
            ),
        }
    }
}

impl<T: Float + Send + Sync + fmt::Debug + fmt::Display + 'static, B: Backend<T>> fmt::Debug for Value<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.lock_inner();
        match &inner.data {
            Some(data) => {
                let nd = B::to_ndarray(data);
                f.debug_struct("Value")
                    .field("shape", &nd.shape())
                    .field("data", &nd)
                    .field("requires_grad", &inner.requires_grad)
                    .field("has_grad", &inner.grad.is_some())
                    .field("op", &inner.op.as_ref().map(|o| format!("{o:?}")))
                    .finish()
            }
            None => f.debug_struct("Value")
                .field("data", &"<unevaluated>")
                .field("requires_grad", &inner.requires_grad)
                .field("op", &inner.op.as_ref().map(|o| format!("{o:?}")))
                .finish(),
        }
    }
}
