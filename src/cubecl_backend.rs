//! CubeCL GPU backend for crabograd.
//!
//! Feature-gated behind `gpu`. Use `gpu-wgpu` for Metal/Vulkan/WebGPU
//! or `gpu-cuda` for native NVIDIA support.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{LazyLock, Mutex};

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::{CubeElement, Runtime};
use ndarray::{ArrayD, IxDyn};
use num_traits::Float as NumFloat;

use crate::backend::Backend;

// Re-alias CubeCL Float so it doesn't collide with num_traits::Float.
use cubecl::prelude::Float as CubeFloat;

// ---------------------------------------------------------------------------
// GpuArray — the B::Array type for CubeclBackend
// ---------------------------------------------------------------------------

/// A GPU-resident array. Wraps a CubeCL [`Handle`] together with the
/// [`ComputeClient`] that owns the device memory and the logical shape.
pub struct GpuArray<R: Runtime> {
    handle: Handle,
    client: ComputeClient<R>,
    shape: Vec<usize>,
    len: usize,
}

impl<R: Runtime> Clone for GpuArray<R> {
    fn clone(&self) -> Self {
        GpuArray {
            handle: self.handle.clone(),
            client: self.client.clone(),
            shape: self.shape.clone(),
            len: self.len,
        }
    }
}

// Handle and ComputeClient are Send+Sync, so GpuArray auto-derives them.

// ---------------------------------------------------------------------------
// Default client registry (one per Runtime type)
// ---------------------------------------------------------------------------

static DEFAULT_CLIENTS: LazyLock<Mutex<HashMap<TypeId, Box<dyn Any + Send + Sync>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn default_client<R: Runtime>() -> ComputeClient<R> {
    let map = DEFAULT_CLIENTS.lock().expect("poisoned lock");
    map.get(&TypeId::of::<R>())
        .and_then(|b| b.downcast_ref::<ComputeClient<R>>())
        .cloned()
        .expect("GPU backend not initialized — call CubeclBackend::init() first")
}

fn set_default_client<R: Runtime>(client: ComputeClient<R>) {
    let mut map = DEFAULT_CLIENTS.lock().expect("poisoned lock");
    map.insert(TypeId::of::<R>(), Box::new(client));
}

// ---------------------------------------------------------------------------
// CubeclBackend
// ---------------------------------------------------------------------------

/// GPU backend powered by [CubeCL](https://github.com/tracel-ai/cubecl).
///
/// Generic over the CubeCL [`Runtime`] — use [`WgpuRuntime`] for
/// Metal / Vulkan / WebGPU or `CudaRuntime` for native NVIDIA.
///
/// # Initialisation
///
/// You must initialise the backend before creating any GPU values:
///
/// ```ignore
/// use crabograd::cubecl_backend::CubeclBackend;
/// use cubecl_wgpu::WgpuRuntime;
///
/// CubeclBackend::<WgpuRuntime>::init_default();
/// ```
pub struct CubeclBackend<R: Runtime>(PhantomData<R>);

impl<R: Runtime> Clone for CubeclBackend<R> {
    fn clone(&self) -> Self {
        CubeclBackend(PhantomData)
    }
}

impl<R: Runtime> std::fmt::Debug for CubeclBackend<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CubeclBackend").finish()
    }
}

impl<R: Runtime> CubeclBackend<R> {
    /// Initialise with a specific device.
    pub fn init(device: &R::Device) {
        let client = R::client(device);
        set_default_client::<R>(client);
    }
}

impl<R: Runtime> CubeclBackend<R>
where
    R::Device: Default,
{
    /// Initialise with the runtime's default device.
    pub fn init_default() {
        Self::init(&R::Device::default());
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

const WG_SIZE: u32 = 256;
const MAX_DISPATCH: u32 = 65535;

fn cube_count_1d(n: usize) -> CubeCount {
    let cubes = (n as u32 + WG_SIZE - 1) / WG_SIZE;
    if cubes <= MAX_DISPATCH {
        CubeCount::Static(cubes, 1, 1)
    } else {
        // Spread across X and Y dimensions
        let x = MAX_DISPATCH;
        let y = (cubes + x - 1) / x;
        CubeCount::Static(x, y, 1)
    }
}

fn cube_dim_1d() -> CubeDim {
    CubeDim::new_1d(WG_SIZE)
}

// ---------------------------------------------------------------------------
// CubeCL kernels — element-wise binary ops (with scalar broadcast)
// ---------------------------------------------------------------------------

#[cube(launch)]
fn add_k<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < out.len() {
        let av = if a.len() == 1 { a[0] } else { a[ABSOLUTE_POS] };
        let bv = if b.len() == 1 { b[0] } else { b[ABSOLUTE_POS] };
        out[ABSOLUTE_POS] = av + bv;
    }
}

#[cube(launch)]
fn sub_k<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < out.len() {
        let av = if a.len() == 1 { a[0] } else { a[ABSOLUTE_POS] };
        let bv = if b.len() == 1 { b[0] } else { b[ABSOLUTE_POS] };
        out[ABSOLUTE_POS] = av - bv;
    }
}

#[cube(launch)]
fn mul_k<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < out.len() {
        let av = if a.len() == 1 { a[0] } else { a[ABSOLUTE_POS] };
        let bv = if b.len() == 1 { b[0] } else { b[ABSOLUTE_POS] };
        out[ABSOLUTE_POS] = av * bv;
    }
}

#[cube(launch)]
fn div_k<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < out.len() {
        let av = if a.len() == 1 { a[0] } else { a[ABSOLUTE_POS] };
        let bv = if b.len() == 1 { b[0] } else { b[ABSOLUTE_POS] };
        out[ABSOLUTE_POS] = av / bv;
    }
}

// ---------------------------------------------------------------------------
// CubeCL kernels — element-wise unary ops
// ---------------------------------------------------------------------------

#[cube(launch)]
fn neg_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        out[ABSOLUTE_POS] = F::new(0.0) - a[ABSOLUTE_POS];
    }
}

#[cube(launch)]
fn exp_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS].exp();
    }
}

#[cube(launch)]
fn ln_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS].ln();
    }
}

#[cube(launch)]
fn relu_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let zero = F::new(0.0);
        let v = a[ABSOLUTE_POS];
        out[ABSOLUTE_POS] = select(v > zero, v, zero);
    }
}

#[cube(launch)]
fn sigmoid_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let one = F::new(1.0);
        let x = a[ABSOLUTE_POS];
        out[ABSOLUTE_POS] = one / (one + (F::new(0.0) - x).exp());
    }
}

#[cube(launch)]
fn tanh_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let one = F::new(1.0);
        let two = F::new(2.0);
        let x = a[ABSOLUTE_POS];
        let e2x = (x * two).exp();
        out[ABSOLUTE_POS] = (e2x - one) / (e2x + one);
    }
}

#[cube(launch)]
fn pow_k<F: Float>(a: &Array<F>, exp: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        out[ABSOLUTE_POS] = a[ABSOLUTE_POS].powf(exp[0]);
    }
}

// ---------------------------------------------------------------------------
// CubeCL kernels — backward helpers
// ---------------------------------------------------------------------------

#[cube(launch)]
fn relu_mask_k<F: Float>(a: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let zero = F::new(0.0);
        let one = F::new(1.0);
        out[ABSOLUTE_POS] = select(a[ABSOLUTE_POS] > zero, one, zero);
    }
}

#[cube(launch)]
fn fill_k<F: Float>(val: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = val[0];
    }
}

// ---------------------------------------------------------------------------
// CubeCL kernels — reductions (shared-memory tree reduction)
// ---------------------------------------------------------------------------

/// One pass of sum reduction. Each workgroup reduces its chunk to a single
/// partial sum written to `out[CUBE_POS]`.
#[cube(launch)]
fn reduce_sum_k<F: Float>(input: &Array<F>, out: &mut Array<F>, #[comptime] wg: u32) {
    let mut smem = SharedMemory::<F>::new(wg as usize);

    // Grid-stride accumulation into thread-local register.
    let total_threads = CUBE_DIM as usize * CUBE_COUNT;
    let mut acc = F::new(0.0);
    let mut i = ABSOLUTE_POS;
    while i < input.len() {
        acc = acc + input[i];
        i += total_threads;
    }
    smem[UNIT_POS as usize] = acc;
    sync_cube();

    // Tree reduction in shared memory.
    // Use CUBE_DIM (runtime u32) instead of wg (comptime) so stride is mutable.
    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let idx = UNIT_POS as usize;
            let idx_s = (UNIT_POS + stride) as usize;
            smem[idx] = smem[idx] + smem[idx_s];
        }
        sync_cube();
        stride = stride / 2;
    }

    if UNIT_POS == 0 && CUBE_POS < out.len() {
        out[CUBE_POS] = smem[0];
    }
}

/// One pass of min reduction.
#[cube(launch)]
fn reduce_min_k<F: Float>(input: &Array<F>, out: &mut Array<F>, #[comptime] wg: u32) {
    let mut smem = SharedMemory::<F>::new(wg as usize);

    let total_threads = CUBE_DIM as usize * CUBE_COUNT;
    let mut acc = F::new(f32::MAX);
    let mut i = ABSOLUTE_POS;
    while i < input.len() {
        let v = input[i];
        acc = select(v < acc, v, acc);
        i += total_threads;
    }
    smem[UNIT_POS as usize] = acc;
    sync_cube();

    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let idx = UNIT_POS as usize;
            let idx_s = (UNIT_POS + stride) as usize;
            let other = smem[idx_s];
            let mine = smem[idx];
            smem[idx] = select(other < mine, other, mine);
        }
        sync_cube();
        stride = stride / 2;
    }

    if UNIT_POS == 0 && CUBE_POS < out.len() {
        out[CUBE_POS] = smem[0];
    }
}

/// One pass of max reduction.
#[cube(launch)]
fn reduce_max_k<F: Float>(input: &Array<F>, out: &mut Array<F>, #[comptime] wg: u32) {
    let mut smem = SharedMemory::<F>::new(wg as usize);

    let total_threads = CUBE_DIM as usize * CUBE_COUNT;
    let mut acc = F::new(f32::MIN);
    let mut i = ABSOLUTE_POS;
    while i < input.len() {
        let v = input[i];
        acc = select(v > acc, v, acc);
        i += total_threads;
    }
    smem[UNIT_POS as usize] = acc;
    sync_cube();

    let mut stride = CUBE_DIM / 2;
    while stride > 0 {
        if UNIT_POS < stride {
            let idx = UNIT_POS as usize;
            let idx_s = (UNIT_POS + stride) as usize;
            let other = smem[idx_s];
            let mine = smem[idx];
            smem[idx] = select(other > mine, other, mine);
        }
        sync_cube();
        stride = stride / 2;
    }

    if UNIT_POS == 0 && CUBE_POS < out.len() {
        out[CUBE_POS] = smem[0];
    }
}

// ---------------------------------------------------------------------------
// CubeCL kernels — mask ops (GPU-native)
// ---------------------------------------------------------------------------

/// Min-mask kernel: produces 1/count where input == target_val, else 0.
#[cube(launch)]
fn min_mask_k<F: Float>(a: &Array<F>, target: &Array<F>, inv_count: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let zero = F::new(0.0);
        out[ABSOLUTE_POS] = select(a[ABSOLUTE_POS] == target[0], inv_count[0], zero);
    }
}

/// Max-mask kernel: produces 1/count where input == target_val, else 0.
#[cube(launch)]
fn max_mask_k<F: Float>(a: &Array<F>, target: &Array<F>, inv_count: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        let zero = F::new(0.0);
        out[ABSOLUTE_POS] = select(a[ABSOLUTE_POS] == target[0], inv_count[0], zero);
    }
}

/// Count-equal kernel: each thread checks one element, writes 1 or 0.
/// The host then sums these to get the count.
#[cube(launch)]
fn count_eq_k<F: Float>(a: &Array<F>, target: &Array<F>, out: &mut Array<F>) {
    if ABSOLUTE_POS < a.len() {
        out[ABSOLUTE_POS] = select(a[ABSOLUTE_POS] == target[0], F::new(1.0), F::new(0.0));
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

/// Upload a slice of T to the GPU, returning a GpuArray.
fn upload<T, R>(client: &ComputeClient<R>, data: &[T], shape: Vec<usize>) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement,
    R: Runtime,
{
    let handle = client.create_from_slice(T::as_bytes(data));
    GpuArray {
        handle,
        client: client.clone(),
        shape,
        len: data.len(),
    }
}

/// Download a GpuArray to a host Vec<T>.
fn download<T, R>(a: &GpuArray<R>) -> Vec<T>
where
    T: NumFloat + Send + Sync + CubeElement,
    R: Runtime,
{
    let bytes = a.client.read_one(a.handle.clone());
    T::from_bytes(&bytes).to_vec()
}

/// Determine output shape for a binary op with potential scalar broadcast.
fn broadcast_shape<R: Runtime>(a: &GpuArray<R>, b: &GpuArray<R>) -> (Vec<usize>, usize) {
    if a.len >= b.len {
        (a.shape.clone(), a.len)
    } else {
        (b.shape.clone(), b.len)
    }
}

/// Wrap `ArrayArg::from_raw_parts` in a safe helper.
///
/// The safety contract of `from_raw_parts` requires that:
///  - `handle` points to a valid GPU allocation containing at least `len` elements of `T`
///  - `line_size` divides `len`
///
/// Both invariants hold here because we always create handles via
/// `client.create_from_slice(T::as_bytes(data))` or `client.empty(len * size_of::<T>())`
/// and pass the corresponding `len` that matches the allocation.
fn array_arg<'a, T: CubePrimitive, R: Runtime>(handle: &'a Handle, len: usize) -> ArrayArg<'a, R> {
    // SAFETY: handles are created by upload/empty with exactly `len` elements of T.
    unsafe { ArrayArg::from_raw_parts::<T>(handle, len, 1) }
}

/// Helper: launch a binary kernel with scalar-broadcast support.
fn launch_binop<T, R>(
    a: &GpuArray<R>,
    b: &GpuArray<R>,
    kernel: fn(
        &ComputeClient<R>,
        CubeCount,
        CubeDim,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
    ) -> Result<(), cubecl::server::LaunchError>,
    name: &str,
    cpu_fallback: fn(ArrayD<T>, ArrayD<T>) -> ArrayD<T>,
) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    if a.len != b.len && a.len != 1 && b.len != 1 {
        return cpu_fallback_binop::<T, R>(a, b, cpu_fallback);
    }
    let (out_shape, out_len) = broadcast_shape(a, b);
    let out_handle = a.client.empty(out_len * std::mem::size_of::<T>());
    kernel(
        &a.client,
        cube_count_1d(out_len),
        cube_dim_1d(),
        array_arg::<T, R>(&a.handle, a.len),
        array_arg::<T, R>(&b.handle, b.len),
        array_arg::<T, R>(&out_handle, out_len),
    )
    .unwrap_or_else(|e| panic!("{name} kernel failed: {e}"));
    GpuArray {
        handle: out_handle,
        client: a.client.clone(),
        shape: out_shape,
        len: out_len,
    }
}

/// Helper: launch a unary kernel.
fn launch_unary<T, R>(
    a: &GpuArray<R>,
    kernel: fn(
        &ComputeClient<R>,
        CubeCount,
        CubeDim,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
    ) -> Result<(), cubecl::server::LaunchError>,
    name: &str,
) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    let out_handle = a.client.empty(a.len * std::mem::size_of::<T>());
    kernel(
        &a.client,
        cube_count_1d(a.len),
        cube_dim_1d(),
        array_arg::<T, R>(&a.handle, a.len),
        array_arg::<T, R>(&out_handle, a.len),
    )
    .unwrap_or_else(|e| panic!("{name} kernel failed: {e}"));
    GpuArray {
        handle: out_handle,
        client: a.client.clone(),
        shape: a.shape.clone(),
        len: a.len,
    }
}

/// Multi-pass GPU sum reduction. Returns a scalar GpuArray (shape `[]`, len 1).
fn gpu_reduce_sum<T, R>(a: &GpuArray<R>) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    let mut current_handle = a.handle.clone();
    let mut current_len = a.len;

    while current_len > 1 {
        let num_cubes = ((current_len as u32) + WG_SIZE - 1) / WG_SIZE;
        let out_handle = a
            .client
            .empty(num_cubes as usize * std::mem::size_of::<T>());
        reduce_sum_k::launch::<T, R>(
            &a.client,
            cube_count_1d(num_cubes as usize),
            cube_dim_1d(),
            array_arg::<T, R>(&current_handle, current_len),
            array_arg::<T, R>(&out_handle, num_cubes as usize),
            WG_SIZE,
        )
        .expect("reduce_sum kernel failed");
        current_handle = out_handle;
        current_len = num_cubes as usize;
    }

    GpuArray {
        handle: current_handle,
        client: a.client.clone(),
        shape: vec![],
        len: 1,
    }
}

/// Multi-pass GPU min reduction. Returns a scalar GpuArray.
fn gpu_reduce_min<T, R>(a: &GpuArray<R>) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    let mut current_handle = a.handle.clone();
    let mut current_len = a.len;

    while current_len > 1 {
        let num_cubes = ((current_len as u32) + WG_SIZE - 1) / WG_SIZE;
        let out_handle = a
            .client
            .empty(num_cubes as usize * std::mem::size_of::<T>());
        reduce_min_k::launch::<T, R>(
            &a.client,
            cube_count_1d(num_cubes as usize),
            cube_dim_1d(),
            array_arg::<T, R>(&current_handle, current_len),
            array_arg::<T, R>(&out_handle, num_cubes as usize),
            WG_SIZE,
        )
        .expect("reduce_min kernel failed");
        current_handle = out_handle;
        current_len = num_cubes as usize;
    }

    GpuArray {
        handle: current_handle,
        client: a.client.clone(),
        shape: vec![],
        len: 1,
    }
}

/// Multi-pass GPU max reduction. Returns a scalar GpuArray.
fn gpu_reduce_max<T, R>(a: &GpuArray<R>) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    let mut current_handle = a.handle.clone();
    let mut current_len = a.len;

    while current_len > 1 {
        let num_cubes = ((current_len as u32) + WG_SIZE - 1) / WG_SIZE;
        let out_handle = a
            .client
            .empty(num_cubes as usize * std::mem::size_of::<T>());
        reduce_max_k::launch::<T, R>(
            &a.client,
            cube_count_1d(num_cubes as usize),
            cube_dim_1d(),
            array_arg::<T, R>(&current_handle, current_len),
            array_arg::<T, R>(&out_handle, num_cubes as usize),
            WG_SIZE,
        )
        .expect("reduce_max kernel failed");
        current_handle = out_handle;
        current_len = num_cubes as usize;
    }

    GpuArray {
        handle: current_handle,
        client: a.client.clone(),
        shape: vec![],
        len: 1,
    }
}

/// GPU mask helper: produces the mask array for min_mask / max_mask.
/// `target_val` is the min/max scalar already on GPU, `a` is the input.
/// The count of matching elements is computed via a GPU sum reduction.
fn gpu_mask<T, R>(
    a: &GpuArray<R>,
    target_val: &GpuArray<R>,
    mask_kernel: fn(
        &ComputeClient<R>,
        CubeCount,
        CubeDim,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
        ArrayArg<'_, R>,
    ) -> Result<(), cubecl::server::LaunchError>,
    name: &str,
) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    // Step 1: GPU count of matching elements via count_eq_k + reduce_sum.
    let count_handle = a.client.empty(a.len * std::mem::size_of::<T>());
    count_eq_k::launch::<T, R>(
        &a.client,
        cube_count_1d(a.len),
        cube_dim_1d(),
        array_arg::<T, R>(&a.handle, a.len),
        array_arg::<T, R>(&target_val.handle, 1),
        array_arg::<T, R>(&count_handle, a.len),
    )
    .expect("count_eq kernel failed");

    let count_arr = GpuArray {
        handle: count_handle,
        client: a.client.clone(),
        shape: a.shape.clone(),
        len: a.len,
    };
    let count_scalar = gpu_reduce_sum::<T, R>(&count_arr);

    // Step 2: Compute inv_count = 1/count on CPU (single scalar read).
    let count_val: T = {
        let bytes = a.client.read_one(count_scalar.handle.clone());
        T::from_bytes(&bytes)[0]
    };
    let inv_count = T::one() / count_val;
    let inv_handle = a.client.create_from_slice(T::as_bytes(&[inv_count]));

    // Step 3: Launch the mask kernel.
    let out_handle = a.client.empty(a.len * std::mem::size_of::<T>());
    mask_kernel(
        &a.client,
        cube_count_1d(a.len),
        cube_dim_1d(),
        array_arg::<T, R>(&a.handle, a.len),
        array_arg::<T, R>(&target_val.handle, 1),
        array_arg::<T, R>(&inv_handle, 1),
        array_arg::<T, R>(&out_handle, a.len),
    )
    .unwrap_or_else(|e| panic!("{name} kernel failed: {e}"));

    GpuArray {
        handle: out_handle,
        client: a.client.clone(),
        shape: a.shape.clone(),
        len: a.len,
    }
}

// ---------------------------------------------------------------------------
// Backend implementation
// ---------------------------------------------------------------------------

impl<T, R> Backend<T> for CubeclBackend<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    type Array = GpuArray<R>;

    // -- constructors -------------------------------------------------------

    fn scalar(val: T) -> GpuArray<R> {
        let client = default_client::<R>();
        upload::<T, R>(&client, &[val], vec![])
    }

    fn from_ndarray(arr: ArrayD<T>) -> GpuArray<R> {
        let client = default_client::<R>();
        let shape = arr.shape().to_vec();
        let flat: Vec<T> = arr.iter().copied().collect();
        upload::<T, R>(&client, &flat, shape)
    }

    fn full(shape: &[usize], val: T) -> GpuArray<R> {
        let client = default_client::<R>();
        let len: usize = shape.iter().product::<usize>().max(1);

        let val_handle = client.create_from_slice(T::as_bytes(&[val]));
        let out_handle = client.empty(len * std::mem::size_of::<T>());

        fill_k::launch::<T, R>(
            &client,
            cube_count_1d(len),
            cube_dim_1d(),
            array_arg::<T, R>(&val_handle, 1),
            array_arg::<T, R>(&out_handle, len),
        )
        .expect("fill kernel launch failed");

        GpuArray {
            handle: out_handle,
            client,
            shape: shape.to_vec(),
            len,
        }
    }

    // -- accessors ----------------------------------------------------------

    fn shape(a: &GpuArray<R>) -> &[usize] {
        &a.shape
    }

    fn to_ndarray(a: &GpuArray<R>) -> ArrayD<T> {
        let data = download::<T, R>(a);
        ArrayD::from_shape_vec(IxDyn(&a.shape), data)
            .expect("shape / data length mismatch in to_ndarray")
    }

    fn len(a: &GpuArray<R>) -> usize {
        a.len
    }

    // -- element-wise binary ops -------------------------------------------

    fn add(a: &GpuArray<R>, b: &GpuArray<R>) -> GpuArray<R> {
        launch_binop::<T, R>(a, b, add_k::launch::<T, R>, "add", |x, y| x + y)
    }

    fn sub(a: &GpuArray<R>, b: &GpuArray<R>) -> GpuArray<R> {
        launch_binop::<T, R>(a, b, sub_k::launch::<T, R>, "sub", |x, y| x - y)
    }

    fn mul(a: &GpuArray<R>, b: &GpuArray<R>) -> GpuArray<R> {
        launch_binop::<T, R>(a, b, mul_k::launch::<T, R>, "mul", |x, y| x * y)
    }

    fn div(a: &GpuArray<R>, b: &GpuArray<R>) -> GpuArray<R> {
        launch_binop::<T, R>(a, b, div_k::launch::<T, R>, "div", |x, y| x / y)
    }

    // -- element-wise unary ops --------------------------------------------

    fn neg(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, neg_k::launch::<T, R>, "neg")
    }

    fn pow(a: &GpuArray<R>, exponent: T) -> GpuArray<R> {
        let exp_handle = a.client.create_from_slice(T::as_bytes(&[exponent]));
        let out_handle = a.client.empty(a.len * std::mem::size_of::<T>());
        pow_k::launch::<T, R>(
            &a.client,
            cube_count_1d(a.len),
            cube_dim_1d(),
            array_arg::<T, R>(&a.handle, a.len),
            array_arg::<T, R>(&exp_handle, 1),
            array_arg::<T, R>(&out_handle, a.len),
        )
        .expect("pow kernel failed");
        GpuArray {
            handle: out_handle,
            client: a.client.clone(),
            shape: a.shape.clone(),
            len: a.len,
        }
    }

    fn exp(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, exp_k::launch::<T, R>, "exp")
    }

    fn ln(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, ln_k::launch::<T, R>, "ln")
    }

    fn relu(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, relu_k::launch::<T, R>, "relu")
    }

    fn sigmoid(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, sigmoid_k::launch::<T, R>, "sigmoid")
    }

    fn tanh(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, tanh_k::launch::<T, R>, "tanh")
    }

    // -- reductions (GPU tree reduction) ------------------------------------

    fn sum(a: &GpuArray<R>) -> GpuArray<R> {
        gpu_reduce_sum::<T, R>(a)
    }

    fn mean(a: &GpuArray<R>) -> GpuArray<R> {
        let total = gpu_reduce_sum::<T, R>(a);
        let n_handle = a
            .client
            .create_from_slice(T::as_bytes(&[T::from(a.len).unwrap()]));
        let out_handle = a.client.empty(std::mem::size_of::<T>());
        div_k::launch::<T, R>(
            &a.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            array_arg::<T, R>(&total.handle, 1),
            array_arg::<T, R>(&n_handle, 1),
            array_arg::<T, R>(&out_handle, 1),
        )
        .expect("mean div kernel failed");
        GpuArray {
            handle: out_handle,
            client: a.client.clone(),
            shape: vec![],
            len: 1,
        }
    }

    fn min(a: &GpuArray<R>) -> GpuArray<R> {
        gpu_reduce_min::<T, R>(a)
    }

    fn max(a: &GpuArray<R>) -> GpuArray<R> {
        gpu_reduce_max::<T, R>(a)
    }

    // -- backward helpers ---------------------------------------------------

    fn relu_mask(a: &GpuArray<R>) -> GpuArray<R> {
        launch_unary::<T, R>(a, relu_mask_k::launch::<T, R>, "relu_mask")
    }

    fn min_mask(a: &GpuArray<R>, min_val: T) -> GpuArray<R> {
        let target = upload::<T, R>(&a.client, &[min_val], vec![]);
        gpu_mask::<T, R>(a, &target, min_mask_k::launch::<T, R>, "min_mask")
    }

    fn max_mask(a: &GpuArray<R>, max_val: T) -> GpuArray<R> {
        let target = upload::<T, R>(&a.client, &[max_val], vec![]);
        gpu_mask::<T, R>(a, &target, max_mask_k::launch::<T, R>, "max_mask")
    }

    fn reduce_to_shape(grad: &GpuArray<R>, target_shape: &[usize]) -> GpuArray<R> {
        let nd: ArrayD<T> = Self::to_ndarray(grad);
        let result = crate::backend::NdarrayBackend::reduce_to_shape(&nd, target_shape);
        Self::from_ndarray(result)
    }

    fn first(a: &GpuArray<R>) -> T {
        let data = download::<T, R>(a);
        data[0]
    }
}

// ---------------------------------------------------------------------------
// CPU fallback for general-broadcast binary ops
// ---------------------------------------------------------------------------

fn cpu_fallback_binop<T, R>(
    a: &GpuArray<R>,
    b: &GpuArray<R>,
    op: fn(ArrayD<T>, ArrayD<T>) -> ArrayD<T>,
) -> GpuArray<R>
where
    T: NumFloat + Send + Sync + CubeElement + CubeFloat,
    R: Runtime,
{
    let a_nd = <CubeclBackend<R> as Backend<T>>::to_ndarray(a);
    let b_nd = <CubeclBackend<R> as Backend<T>>::to_ndarray(b);
    let result = op(a_nd, b_nd);
    <CubeclBackend<R> as Backend<T>>::from_ndarray(result)
}

// ---------------------------------------------------------------------------
// Convenience type aliases
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu-wgpu")]
/// CubeCL backend using the wgpu runtime (Metal / Vulkan / WebGPU).
pub type WgpuBackend = CubeclBackend<cubecl::wgpu::WgpuRuntime>;
