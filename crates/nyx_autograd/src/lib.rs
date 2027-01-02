//! NYXO reverse-mode automatic differentiation.
//!
//! A [`Var`] wraps a [`Tensor`] with an optional gradient and a node in a
//! dynamically built computation graph.  Leaves created with
//! `requires_grad = true` accumulate gradients in `.grad` when `backward()` is
//! called.  Intermediate (non-leaf) variables keep their gradients only when
//! `retain_grad()` was requested, so activation memory is released as soon as
//! the backward pass has consumed it.
//!
//! Gradients are always checked against the input shape and cast back to the
//! input dtype; broadcasting is reversed by summation over the broadcast axes.

mod backward_ops;
pub mod gradcheck;
pub mod ops;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

/// Small non-cryptographic hasher for dense graph-node identities.  Node ids
/// are pointer values already unique per live node, so SipHash's collision
/// resistance buys nothing and costs noticeably on per-op backward walks.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
        self.0 = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

use nyx_tensor::{DType, Device, Tensor, TensorError};

pub use ops::*;

/// Error type for autograd operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutogradError {
    Tensor(TensorError),
    NoGrad(String),
    Shape(String),
    Invalid(String),
    IndexOutOfBounds(String),
}

impl fmt::Display for AutogradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AutogradError::Tensor(e) => write!(f, "{}", e),
            AutogradError::NoGrad(m) => write!(f, "autograd: {}", m),
            AutogradError::Shape(m) => write!(f, "autograd shape error: {}", m),
            AutogradError::Invalid(m) => write!(f, "autograd invalid argument: {}", m),
            AutogradError::IndexOutOfBounds(m) => write!(f, "autograd index out of bounds: {}", m),
        }
    }
}

impl std::error::Error for AutogradError {}

impl From<TensorError> for AutogradError {
    fn from(e: TensorError) -> Self {
        AutogradError::Tensor(e)
    }
}

impl From<AutogradError> for TensorError {
    fn from(e: AutogradError) -> Self {
        match e {
            AutogradError::Tensor(t) => t,
            other => TensorError::InvalidArgument(other.to_string()),
        }
    }
}

pub type VResult<T> = Result<T, AutogradError>;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Whether new operations record gradient history.  Enabled by default.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|c| c.get())
}

/// RAII guard returned by [`no_grad`]; restores the previous setting on drop.
pub struct NoGradGuard {
    prev: bool,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|c| c.set(self.prev));
    }
}

/// Disable gradient graph construction until the returned guard is dropped.
pub fn no_grad() -> NoGradGuard {
    let prev = GRAD_ENABLED.with(|c| c.replace(false));
    NoGradGuard { prev }
}

/// Run a closure with gradient recording disabled.
pub fn with_no_grad<T>(f: impl FnOnce() -> T) -> T {
    let _g = no_grad();
    f()
}

pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> VResult<Vec<Option<Tensor>>>>;

pub(crate) struct Node {
    pub op: &'static str,
    pub inputs: Vec<Var>,
    pub backward: BackwardFn,
}

pub(crate) struct VarInner {
    pub data: Tensor,
    pub grad: Option<Tensor>,
    pub requires_grad: bool,
    pub node: Option<Rc<Node>>,
    pub retain_grad: bool,
}

/// A differentiable tensor.
#[derive(Clone)]
pub struct Var {
    pub(crate) inner: Rc<RefCell<VarInner>>,
}

/// Tear down long chains iteratively.  Without this, dropping the result of a
/// 10 000-op chain would recurse once per node through `Node::inputs` and can
/// overflow the native stack (especially on Windows' 1 MiB test threads).
impl Drop for VarInner {
    fn drop(&mut self) {
        let Some(node) = self.node.take() else {
            return;
        };
        let Ok(mut node) = Rc::try_unwrap(node) else {
            return;
        };
        let mut stack: Vec<Var> = std::mem::take(&mut node.inputs);
        while let Some(v) = stack.pop() {
            if Rc::strong_count(&v.inner) != 1 {
                // Another node or caller still holds this variable; dropping
                // `v` at the end of this iteration only decrements the count.
                continue;
            }
            let Ok(cell) = Rc::try_unwrap(v.inner) else {
                continue;
            };
            let mut inner = cell.into_inner();
            if let Some(child) = inner.node.take() {
                if let Ok(mut child_node) = Rc::try_unwrap(child) {
                    stack.append(&mut child_node.inputs);
                }
            }
            // `inner` now has `node == None`, so its drop cannot recurse.
        }
    }
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let i = self.inner.borrow();
        write!(
            f,
            "Var(op={:?}, shape={:?}, dtype={}, requires_grad={}, has_grad={})",
            i.node.as_ref().map(|n| n.op).unwrap_or("leaf"),
            i.data.shape(),
            i.data.dtype(),
            i.requires_grad,
            i.grad.is_some()
        )
    }
}

/// Public read-only description of a graph node.
pub struct NodeInfo {
    pub op: &'static str,
    pub inputs: Vec<Var>,
    pub out_shape: Vec<usize>,
}

fn var_id(v: &Var) -> usize {
    Rc::as_ptr(&v.inner) as usize
}

impl Var {
    /// Create a variable.  `requires_grad` is only honoured for floating-point
    /// tensors; integer and boolean tensors cannot carry gradients.
    pub fn new(data: Tensor, requires_grad: bool) -> Var {
        let rg = requires_grad && data.dtype().is_float();
        Var {
            inner: Rc::new(RefCell::new(VarInner {
                data,
                grad: None,
                requires_grad: rg,
                node: None,
                retain_grad: false,
            })),
        }
    }

    /// A leaf variable that does not require gradients.
    pub fn leaf(data: Tensor) -> Var {
        Var::new(data, false)
    }

    /// A leaf variable that requires gradients (must be floating point).
    pub fn leaf_requires_grad(data: Tensor) -> VResult<Var> {
        if !data.dtype().is_float() {
            return Err(AutogradError::Invalid(format!(
                "only floating-point tensors can require gradients, got {}",
                data.dtype()
            )));
        }
        Ok(Var::new(data, true))
    }

    pub fn data(&self) -> Tensor {
        self.inner.borrow().data.clone()
    }

    /// Borrow the underlying tensor for a read-only closure without cloning
    /// its shape/stride metadata.  The closure must not mutate this variable.
    pub fn with_data<R>(&self, f: impl FnOnce(&Tensor) -> R) -> R {
        let i = self.inner.borrow();
        f(&i.data)
    }

    /// Borrow both the data and current gradient without cloning either.
    /// Used by fused optimisers that only read the tensors to build an updated
    /// parameter value.
    pub fn with_data_grad<R>(&self, f: impl FnOnce(&Tensor, Option<&Tensor>) -> R) -> R {
        let i = self.inner.borrow();
        f(&i.data, i.grad.as_ref())
    }

    /// Mutably borrow the underlying data and shared-borrow the current
    /// gradient.  Uses `Tensor`'s copy-on-write semantics, so any other alias
    /// of the old data keeps its previous values, matching `set_data`.
    pub fn with_data_grad_mut<R>(&self, f: impl FnOnce(&mut Tensor, Option<&Tensor>) -> R) -> R {
        let mut i = self.inner.borrow_mut();
        let VarInner { data, grad, .. } = &mut *i;
        f(data, grad.as_ref())
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.borrow().data.shape().to_vec()
    }

    /// Size of the last dimension without allocating a full shape vector.
    pub fn last_dim(&self) -> Option<usize> {
        self.inner.borrow().data.shape().last().copied()
    }

    pub fn ndim(&self) -> usize {
        self.inner.borrow().data.ndim()
    }

    pub fn numel(&self) -> usize {
        self.inner.borrow().data.numel()
    }

    pub fn dtype(&self) -> DType {
        self.inner.borrow().data.dtype()
    }

    pub fn device(&self) -> Device {
        self.inner.borrow().data.device()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.borrow().requires_grad
    }

    /// Enable or disable gradient tracking on this variable.  Enabling on a
    /// non-floating tensor is an error.
    pub fn set_requires_grad(&self, flag: bool) -> VResult<()> {
        let mut i = self.inner.borrow_mut();
        if flag && !i.data.dtype().is_float() {
            return Err(AutogradError::Invalid(format!(
                "only floating-point tensors can require gradients, got {}",
                i.data.dtype()
            )));
        }
        i.requires_grad = flag;
        if !flag {
            i.node = None;
        }
        Ok(())
    }

    pub fn requires_grad_(&self) -> VResult<()> {
        self.set_requires_grad(true)
    }

    /// Replace the underlying data in place (used by optimisers).  Shape must
    /// match the current shape.  Gradient history is untouched.
    pub fn set_data(&self, data: Tensor) -> VResult<()> {
        let mut i = self.inner.borrow_mut();
        if data.shape() != i.data.shape() {
            return Err(AutogradError::Shape(format!(
                "set_data shape mismatch: {:?} vs {:?}",
                data.shape(),
                i.data.shape()
            )));
        }
        i.data = data;
        Ok(())
    }

    /// Replace data and allow a different shape (used when loading checkpoints
    /// into fresh variables of the same parameter name).
    pub fn set_data_unchecked(&self, data: Tensor) {
        self.inner.borrow_mut().data = data;
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.inner.borrow().grad.clone()
    }

    /// Clear the accumulated gradient of this variable.
    pub fn zero_grad(&self) {
        self.inner.borrow_mut().grad = None;
    }

    /// Replace the stored gradient, validating shape and dtype.  `None` clears
    /// it.  Used by gradient clipping and manual gradient injection.
    pub fn set_grad(&self, grad: Option<Tensor>) -> VResult<()> {
        if let Some(g) = &grad {
            let (shape, dtype) = {
                let inner = self.inner.borrow();
                (inner.data.shape().to_vec(), inner.data.dtype())
            };
            if g.shape() != shape.as_slice() {
                return Err(AutogradError::Shape(format!(
                    "gradient shape {:?} does not match variable shape {:?}",
                    g.shape(),
                    shape
                )));
            }
            if g.dtype() != dtype {
                return Err(AutogradError::Invalid(format!(
                    "gradient dtype {} does not match variable dtype {}",
                    g.dtype().name(),
                    dtype.name()
                )));
            }
        }
        self.inner.borrow_mut().grad = grad;
        Ok(())
    }

    /// Add `g` to the stored gradient (validating and casting is the caller's
    /// responsibility; shape and dtype must match the variable).
    pub fn accumulate_grad(&self, g: &Tensor) -> VResult<()> {
        accumulate_grad(self, g)
    }

    /// Request retention of the gradient for a non-leaf variable.
    pub fn retain_grad(&self) {
        self.inner.borrow_mut().retain_grad = true;
    }

    pub fn is_leaf(&self) -> bool {
        self.inner.borrow().node.is_none()
    }

    pub fn op_name(&self) -> Option<&'static str> {
        self.inner.borrow().node.as_ref().map(|n| n.op)
    }

    pub fn node_info(&self) -> Option<NodeInfo> {
        let i = self.inner.borrow();
        i.node.as_ref().map(|n| NodeInfo {
            op: n.op,
            inputs: n.inputs.clone(),
            out_shape: i.data.shape().to_vec(),
        })
    }

    /// Detach from the graph, producing a fresh leaf with the same data.
    pub fn detach(&self) -> Var {
        Var::leaf(self.data())
    }

    /// Alias returning a view sharing this variable's storage.
    pub fn alias(&self) -> Var {
        self.clone()
    }

    pub fn item_f64(&self) -> VResult<f64> {
        Ok(self.inner.borrow().data.item_f64()?)
    }

    /// Run backpropagation from this (usually scalar) variable, using a seed
    /// of ones with the variable's shape.
    pub fn backward(&self) -> VResult<()> {
        if !self.requires_grad() {
            return Err(AutogradError::NoGrad(
                "backward() called on a tensor that does not require grad".to_string(),
            ));
        }
        let seed = if self.ndim() == 0 {
            Tensor::scalar(1.0, self.dtype())
        } else {
            Tensor::ones(&self.shape(), self.dtype())
        };
        self.backward_from(&seed)
    }

    /// Run backpropagation with an explicit gradient for this variable.
    pub fn backward_from(&self, grad_out: &Tensor) -> VResult<()> {
        let (shape_ok, self_dtype, self_requires_grad) = {
            let i = self.inner.borrow();
            (
                grad_out.shape() == i.data.shape(),
                i.data.dtype(),
                i.requires_grad,
            )
        };
        if !self_requires_grad {
            return Err(AutogradError::NoGrad(
                "backward() called on a tensor that does not require grad".to_string(),
            ));
        }
        if !shape_ok {
            return Err(AutogradError::Shape(format!(
                "backward seed shape {:?} does not match output shape {:?}",
                grad_out.shape(),
                self.shape()
            )));
        }
        // Small graphs (a training step has only a handful of nodes) allocated
        // fresh traversal vectors and a hash map on every `backward()` call.
        // Reuse a per-thread workspace instead, clearing all retained `Var` /
        // `Tensor` references before returning so the thread-local never keeps
        // a graph or its gradients alive.
        BACKWARD_SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut ws) => {
                let result = self.backward_from_with_scratch(grad_out, self_dtype, &mut ws);
                ws.clear();
                result
            }
            Err(_) => {
                // Re-entrant backward (a backward closure cannot recurse in
                // the built-in ops, but stay safe): use a private workspace.
                let mut ws = BackwardScratch::new();
                self.backward_from_with_scratch(grad_out, self_dtype, &mut ws)
            }
        })
    }

    fn backward_from_with_scratch(
        &self,
        grad_out: &Tensor,
        self_dtype: DType,
        ws: &mut BackwardScratch,
    ) -> VResult<()> {
        ws.clear();
        let BackwardScratch {
            index,
            vars,
            order,
            stack,
            grads,
        } = ws;
        // Iterative post-order DFS so deep graphs do not overflow the stack.
        // Reachable graph nodes get dense indices; gradients live in a dense
        // slot vector instead of a hash map, and the id map only translates
        // pointer identities to slots once per node.
        stack.push((self.clone(), false));
        while let Some((v, expanded)) = stack.pop() {
            let id = var_id(&v);
            if expanded {
                if let Some(&idx) = index.get(&id) {
                    order.push(idx);
                }
                continue;
            }
            if index.contains_key(&id) {
                continue;
            }
            let idx = vars.len() as u32;
            index.insert(id, idx);
            let node = v.inner.borrow().node.clone();
            vars.push(v.clone());
            stack.push((v, true));
            if let Some(n) = node {
                // Reversed push keeps input order deterministic in `order`.
                for inp in n.inputs.iter().rev() {
                    if inp.requires_grad() && !index.contains_key(&var_id(inp)) {
                        stack.push((inp.clone(), false));
                    }
                }
            }
        }
        grads.resize_with(vars.len(), || None);
        let seed = if grad_out.dtype() == self_dtype {
            grad_out.clone()
        } else {
            grad_out.cast(self_dtype)
        };
        if let Some(&root) = index.get(&var_id(self)) {
            grads[root as usize] = Some(seed);
        }

        for &slot in order.iter().rev() {
            let slot = slot as usize;
            let Some(g) = grads[slot].take() else {
                continue;
            };
            let (node, retain) = {
                let i = vars[slot].inner.borrow();
                (i.node.clone(), i.retain_grad)
            };
            match node {
                None => {
                    accumulate_grad_owned(&vars[slot], g)?;
                }
                Some(n) => {
                    if retain {
                        accumulate_grad_owned(&vars[slot], g.clone())?;
                    }
                    let input_grads = (n.backward)(&g)?;
                    if input_grads.len() != n.inputs.len() {
                        return Err(AutogradError::Invalid(format!(
                            "backward of '{}' returned {} gradients for {} inputs",
                            n.op,
                            input_grads.len(),
                            n.inputs.len()
                        )));
                    }
                    for (inp, ig) in n.inputs.iter().zip(input_grads.into_iter()) {
                        let Some(ig) = ig else { continue };
                        let (need, expected_dtype) = {
                            let i = inp.inner.borrow();
                            (i.requires_grad, i.data.dtype())
                        };
                        if !need {
                            continue;
                        }
                        let shape_ok = inp.inner.borrow().data.shape() == ig.shape();
                        if !shape_ok {
                            let target_shape = inp.shape();
                            return Err(AutogradError::Shape(format!(
                                "gradient of '{}' for input has shape {:?}, expected {:?}",
                                n.op,
                                ig.shape(),
                                target_shape
                            )));
                        }
                        let ig = if ig.dtype() == expected_dtype {
                            ig
                        } else {
                            ig.cast(expected_dtype)
                        };
                        let Some(&target_slot) = index.get(&var_id(inp)) else {
                            continue;
                        };
                        let target_slot = target_slot as usize;
                        if let Some(existing) = grads[target_slot].take() {
                            let summed = nyx_tensor::ops::add(&existing, &ig)?;
                            grads[target_slot] = Some(if summed.dtype() == expected_dtype {
                                summed
                            } else {
                                summed.cast(expected_dtype)
                            });
                        } else {
                            grads[target_slot] = Some(ig);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Reusable per-thread traversal storage for [`Var::backward_from`].
struct BackwardScratch {
    index: FastMap<usize, u32>,
    vars: Vec<Var>,
    order: Vec<u32>,
    stack: Vec<(Var, bool)>,
    grads: Vec<Option<Tensor>>,
}

impl BackwardScratch {
    fn new() -> Self {
        Self {
            index: FastMap::default(),
            vars: Vec::new(),
            order: Vec::new(),
            stack: Vec::new(),
            grads: Vec::new(),
        }
    }

    /// Release every retained graph reference while keeping backing capacity.
    fn clear(&mut self) {
        self.index.clear();
        self.vars.clear();
        self.order.clear();
        self.stack.clear();
        self.grads.clear();
    }
}

thread_local! {
    static BACKWARD_SCRATCH: RefCell<BackwardScratch> = RefCell::new(BackwardScratch::new());
}

fn accumulate_grad_owned(v: &Var, g: Tensor) -> VResult<()> {
    let mut i = v.inner.borrow_mut();
    if g.shape() != i.data.shape() {
        return Err(AutogradError::Shape(format!(
            "accumulated gradient shape {:?} does not match variable shape {:?}",
            g.shape(),
            i.data.shape()
        )));
    }
    let target_dtype = i.data.dtype();
    let g = if g.dtype() == target_dtype {
        g
    } else {
        g.cast(target_dtype)
    };
    match i.grad.take() {
        Some(existing) => {
            let summed = nyx_tensor::ops::add(&existing, &g)?;
            i.grad = Some(if summed.dtype() == target_dtype {
                summed
            } else {
                summed.cast(target_dtype)
            });
        }
        None => i.grad = Some(g),
    }
    Ok(())
}

fn accumulate_grad(v: &Var, g: &Tensor) -> VResult<()> {
    accumulate_grad_owned(v, g.clone())
}

/// Build an op result variable.  When no input requires grad (or grad mode is
/// disabled) the output is a plain leaf without a graph node.
pub(crate) fn make_op<F>(inputs: Vec<Var>, out: Tensor, name: &'static str, bwd: F) -> Var
where
    F: Fn(&Tensor) -> VResult<Vec<Option<Tensor>>> + 'static,
{
    let requires_grad = is_grad_enabled() && inputs.iter().any(|v| v.requires_grad());
    if !requires_grad {
        return Var::new(out, false);
    }
    let node = Rc::new(Node {
        op: name,
        inputs,
        backward: Box::new(bwd),
    });
    Var {
        inner: Rc::new(RefCell::new(VarInner {
            data: out,
            grad: None,
            requires_grad: true,
            node: Some(node),
            retain_grad: false,
        })),
    }
}

/// Reduce a broadcast gradient back to `target`'s shape by summing over the
/// added leading dimensions and over dimensions that were broadcast from size 1.
pub fn unbroadcast(grad: &Tensor, target: &[usize]) -> VResult<Tensor> {
    let mut g = grad.contiguous();
    if g.shape() == target {
        return Ok(g);
    }
    if g.ndim() < target.len() {
        return Err(AutogradError::Shape(format!(
            "cannot unbroadcast gradient of shape {:?} to {:?}",
            g.shape(),
            target
        )));
    }
    while g.ndim() > target.len() {
        g = nyx_tensor::ops::sum_axis(&g, 0, false)?;
    }
    let gshape = g.shape().to_vec();
    for d in 0..target.len() {
        if target[d] == 1 && gshape[d] != 1 {
            g = nyx_tensor::ops::sum_axis(&g, d, true)?;
        } else if target[d] != gshape[d] {
            return Err(AutogradError::Shape(format!(
                "cannot unbroadcast gradient of shape {:?} to {:?}",
                g.shape(),
                target
            )));
        }
    }
    Ok(g)
}

/// Create a leaf from `f32` data.
pub fn var_f32(shape: &[usize], data: &[f32], requires_grad: bool) -> VResult<Var> {
    let t = Tensor::from_slice_f32(shape, data)?;
    if requires_grad {
        Var::leaf_requires_grad(t)
    } else {
        Ok(Var::leaf(t))
    }
}

/// Create a leaf from `f64` data.
pub fn var_f64(shape: &[usize], data: &[f64], requires_grad: bool) -> VResult<Var> {
    let t = Tensor::from_slice_f64(shape, data)?;
    if requires_grad {
        Var::leaf_requires_grad(t)
    } else {
        Ok(Var::leaf(t))
    }
}

/// A scalar f32 variable.
pub fn var_scalar(x: f32, requires_grad: bool) -> VResult<Var> {
    var_f32(&[], &[x], requires_grad)
}
