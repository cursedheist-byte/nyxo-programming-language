//! Layers, parameters and the [`Module`] trait.
//!
//! Every layer owns autograd leaf variables for its trainable parameters.  A
//! [`Parameter`] is a named handle to one such leaf; cloning it keeps pointing
//! at the same underlying variable, so an optimizer that updates the leaf's
//! data is immediately visible to the module that owns it.

use std::cell::{Cell, RefCell};

use nyx_autograd::ops as A;
use nyx_autograd::{with_no_grad, Var};
use nyx_tensor::{DType, Tensor};

use crate::{init, NnError, Result};

/// A named, trainable variable.
#[derive(Clone)]
pub struct Parameter {
    pub name: String,
    pub var: Var,
}

impl Parameter {
    pub fn new(name: impl Into<String>, var: Var) -> Self {
        Parameter {
            name: name.into(),
            var,
        }
    }

    pub fn data(&self) -> Tensor {
        self.var.data()
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.var.grad()
    }

    pub fn zero_grad(&self) {
        self.var.zero_grad();
    }

    pub fn numel(&self) -> usize {
        self.var.numel()
    }

    pub fn prefixed(&self, prefix: &str) -> Parameter {
        if prefix.is_empty() {
            self.clone()
        } else {
            Parameter {
                name: format!("{}.{}", prefix, self.name),
                var: self.var.clone(),
            }
        }
    }
}

fn prefix_params(prefix: &str, params: Vec<Parameter>) -> Vec<Parameter> {
    params.into_iter().map(|p| p.prefixed(prefix)).collect()
}

/// Common behaviour for neural-network modules.
pub trait Module {
    /// Run the forward pass on a differentiable input.
    fn forward(&self, x: &Var) -> Result<Var>;

    /// All parameters, including frozen ones (`requires_grad == false`).
    fn parameters(&self) -> Vec<Parameter>;

    /// All parameters with hierarchical names.
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        self.parameters()
            .into_iter()
            .map(|p| (p.name.clone(), p))
            .collect()
    }

    fn set_training(&mut self, _training: bool) {}

    fn training(&self) -> bool {
        true
    }

    /// Persistent non-trainable tensors (for example BatchNorm running
    /// statistics) stored alongside parameters in a `state_dict`.
    fn buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    /// Restore buffers from the tensors of a `state_dict` that are not
    /// parameters.  The default accepts none so extra keys stay an error.
    fn load_buffers(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        if let Some((k, _)) = tensors.first() {
            return Err(NnError::Invalid(format!(
                "unexpected tensor '{}' in state dict",
                k
            )));
        }
        Ok(())
    }

    /// Flattened named parameter and buffer tensors (a `state_dict`).
    fn state_dict(&self) -> Vec<(String, Tensor)> {
        let mut out: Vec<(String, Tensor)> = self
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (name, p.data()))
            .collect();
        out.extend(self.buffers());
        out
    }

    /// Load a strict `state_dict` into the live parameters and buffers.
    /// Names, shapes and dtypes must match exactly; missing or extra keys are
    /// errors.
    fn load_state_dict(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        let params = self.named_parameters();
        let mut used = vec![false; tensors.len()];
        for (name, p) in &params {
            let Some(idx) = tensors.iter().position(|(k, _)| k == name) else {
                return Err(NnError::NotFound(format!(
                    "missing parameter '{}' in state dict",
                    name
                )));
            };
            let t = &tensors[idx].1;
            if t.shape() != p.var.shape().as_slice() {
                return Err(NnError::Shape(format!(
                    "parameter '{}' expects shape {:?}, checkpoint has {:?}",
                    name,
                    p.var.shape(),
                    t.shape()
                )));
            }
            if t.dtype() != p.var.dtype() {
                return Err(NnError::Invalid(format!(
                    "parameter '{}' expects dtype {}, checkpoint has {}",
                    name,
                    p.var.dtype().name(),
                    t.dtype().name()
                )));
            }
            used[idx] = true;
            p.var.set_data(t.clone())?;
        }
        let remaining: Vec<(String, Tensor)> = tensors
            .iter()
            .enumerate()
            .filter(|(i, _)| !used[*i])
            .map(|(_, t)| t.clone())
            .collect();
        self.load_buffers(&remaining)
    }
}

impl<T: Module + ?Sized> Module for Box<T> {
    fn forward(&self, x: &Var) -> Result<Var> {
        (**self).forward(x)
    }
    fn parameters(&self) -> Vec<Parameter> {
        (**self).parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        (**self).named_parameters()
    }
    fn set_training(&mut self, training: bool) {
        (**self).set_training(training)
    }
    fn training(&self) -> bool {
        (**self).training()
    }
    fn buffers(&self) -> Vec<(String, Tensor)> {
        (**self).buffers()
    }
    fn load_buffers(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        (**self).load_buffers(tensors)
    }
}

// ---------------------------------------------------------------------------
// Linear (+ LoRA)
// ---------------------------------------------------------------------------

/// Fully connected layer `y = x @ W^T + b`.
///
/// When LoRA adapters are attached the effective weight is `W + scale * B @ A`
/// where `A` has shape `[rank, in]` and `B` has shape `[out, rank]`; the base
/// `weight` is frozen.  The forward pass computes through the effective weight
/// so gradients flow to `A` and `B` using the normal autograd rules.
#[derive(Clone)]
pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
    pub in_features: usize,
    pub out_features: usize,
    pub lora: Option<LoraParts>,
    pub name: String,
}

#[derive(Clone)]
pub struct LoraParts {
    pub a: Var,
    pub b: Var,
    pub rank: usize,
    pub alpha: f64,
    pub scale: f64,
}

impl Linear {
    fn make_weight(in_f: usize, out_f: usize, dtype: DType, seed: u64) -> Result<Var> {
        let w = init::kaiming_uniform(&[out_f, in_f], in_f, dtype, seed)?;
        Ok(Var::leaf_requires_grad(w)?)
    }

    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        dtype: DType,
        seed: u64,
    ) -> Result<Linear> {
        if in_features == 0 || out_features == 0 {
            return Err(NnError::Invalid(format!(
                "Linear dimensions must be positive, got in={} out={}",
                in_features, out_features
            )));
        }
        let weight = Self::make_weight(in_features, out_features, dtype, seed)?;
        let bias = if bias {
            let bound = 1.0 / (in_features as f64).sqrt();
            let b = init::uniform(&[out_features], -bound, bound, dtype, seed ^ 0xA5A5_5A5A)?;
            Some(Var::leaf_requires_grad(b)?)
        } else {
            None
        };
        Ok(Linear {
            weight,
            bias,
            in_features,
            out_features,
            lora: None,
            name: String::new(),
        })
    }

    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> Result<Linear> {
        if weight.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "Linear weight must be 2-D, got {:?}",
                weight.shape()
            )));
        }
        let out_f = weight.shape()[0];
        let in_f = weight.shape()[1];
        if let Some(b) = &bias {
            if b.shape() != [out_f] {
                return Err(NnError::Shape(format!(
                    "Linear bias shape {:?} does not match out_features {}",
                    b.shape(),
                    out_f
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(NnError::Invalid(
                    "Linear bias and weight dtypes differ".to_string(),
                ));
            }
        }
        Ok(Linear {
            weight: Var::leaf_requires_grad(weight)?,
            bias: match bias {
                Some(b) => Some(Var::leaf_requires_grad(b)?),
                None => None,
            },
            in_features: in_f,
            out_features: out_f,
            lora: None,
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Attach a LoRA adapter and freeze the base weight and bias.
    ///
    /// `B` is initialised to zeros so the adapted layer initially computes the
    /// same function as the base layer.
    pub fn attach_lora(&mut self, rank: usize, alpha: f64, seed: u64) -> Result<()> {
        if rank == 0 || rank > self.in_features.min(self.out_features) {
            return Err(NnError::Invalid(format!(
                "LoRA rank {} must be in 1..={}",
                rank,
                self.in_features.min(self.out_features)
            )));
        }
        if self.lora.is_some() {
            return Err(NnError::Invalid(
                "LoRA adapter already attached to this Linear layer".to_string(),
            ));
        }
        let dtype = self.weight.dtype();
        let a = init::kaiming_uniform(&[rank, self.in_features], self.in_features, dtype, seed)?;
        let b = init::zeros(&[self.out_features, rank], dtype)?;
        self.weight.set_requires_grad(false)?;
        if let Some(bias) = &self.bias {
            bias.set_requires_grad(false)?;
        }
        self.lora = Some(LoraParts {
            a: Var::leaf_requires_grad(a)?,
            b: Var::leaf_requires_grad(b)?,
            rank,
            alpha,
            scale: alpha / rank as f64,
        });
        Ok(())
    }

    /// Freeze or unfreeze every parameter of this layer (including LoRA).
    pub fn set_requires_grad(&self, flag: bool) -> Result<()> {
        if !self.lora.is_some() || flag {
            self.weight.set_requires_grad(flag)?;
            if let Some(b) = &self.bias {
                b.set_requires_grad(flag)?;
            }
        }
        if let Some(l) = &self.lora {
            l.a.set_requires_grad(flag)?;
            l.b.set_requires_grad(flag)?;
        }
        Ok(())
    }

    /// Effective weight as a differentiable variable.
    pub fn effective_weight(&self) -> Result<Var> {
        match &self.lora {
            None => Ok(self.weight.clone()),
            Some(l) => {
                let delta = A::matmul(&l.b, &l.a)?.mul_scalar(l.scale)?;
                Ok(self.weight.add(&delta)?)
            }
        }
    }

    /// Merge LoRA deltas into the base weight and drop the adapters.  After
    /// merging the layer computes the same function without adapter overhead.
    pub fn merge_lora(&mut self) -> Result<()> {
        let Some(l) = self.lora.take() else {
            return Ok(());
        };
        let delta = with_no_grad(|| -> Result<Tensor> {
            let ba = nyx_tensor::ops::matmul(&l.b.data(), &l.a.data())?;
            Ok(nyx_tensor::ops::mul_scalar(&ba, l.scale)?)
        })?;
        let merged = nyx_tensor::ops::add(&self.weight.data(), &delta)?;
        self.weight.set_data(merged)?;
        self.weight.set_requires_grad(true)?;
        if let Some(b) = &self.bias {
            b.set_requires_grad(true)?;
        }
        Ok(())
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> Result<Var> {
        let last = x.shape().last().copied().unwrap_or(0);
        if last != self.in_features {
            return Err(NnError::Shape(format!(
                "Linear expects last dimension {}, got input shape {:?}",
                self.in_features,
                x.shape()
            )));
        }
        let w = self.effective_weight()?;
        let mut y = x.matmul(&w.t()?)?;
        if let Some(b) = &self.bias {
            y = y.add(b)?;
        }
        Ok(y)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut out = Vec::new();
        let prefix = if self.name.is_empty() {
            String::new()
        } else {
            format!("{}", self.name)
        };
        let nm = |s: &str| {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", prefix, s)
            }
        };
        out.push(Parameter::new(nm("weight"), self.weight.clone()));
        if let Some(b) = &self.bias {
            out.push(Parameter::new(nm("bias"), b.clone()));
        }
        if let Some(l) = &self.lora {
            out.push(Parameter::new(nm("lora_a"), l.a.clone()));
            out.push(Parameter::new(nm("lora_b"), l.b.clone()));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Embedding {
    pub weight: Var,
    pub vocab_size: usize,
    pub dim: usize,
    pub padding_idx: Option<usize>,
    name: String,
}

impl Embedding {
    pub fn new(vocab_size: usize, dim: usize, dtype: DType, seed: u64) -> Result<Embedding> {
        let w = init::normal(&[vocab_size, dim], 0.0, 0.02, dtype, seed)?;
        Ok(Embedding {
            weight: Var::leaf_requires_grad(w)?,
            vocab_size,
            dim,
            padding_idx: None,
            name: String::new(),
        })
    }

    pub fn from_weight(weight: Tensor, padding_idx: Option<usize>) -> Result<Embedding> {
        if weight.ndim() != 2 {
            return Err(NnError::Shape(format!(
                "Embedding weight must be 2-D, got {:?}",
                weight.shape()
            )));
        }
        Ok(Embedding {
            vocab_size: weight.shape()[0],
            dim: weight.shape()[1],
            weight: Var::leaf_requires_grad(weight)?,
            padding_idx,
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Embed integer token ids held in a plain tensor.
    pub fn forward_ids(&self, ids: &Tensor) -> Result<Var> {
        if !ids.dtype().is_int() && ids.dtype() != DType::Bool {
            return Err(NnError::Invalid(format!(
                "Embedding indices must be integer, got {}",
                ids.dtype().name()
            )));
        }
        let idx = Var::leaf(ids.clone());
        Ok(A::embedding(&self.weight, &idx)?)
    }
}

impl Module for Embedding {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(A::embedding(&self.weight, x)?)
    }

    fn parameters(&self) -> Vec<Parameter> {
        vec![Parameter {
            name: if self.name.is_empty() {
                "weight".to_string()
            } else {
                format!("{}.weight", self.name)
            },
            var: self.weight.clone(),
        }]
    }
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

pub const DEFAULT_EPS: f64 = 1e-5;

#[derive(Clone)]
pub struct LayerNorm {
    pub weight: Var,
    pub bias: Var,
    pub normalized_shape: Vec<usize>,
    pub eps: f64,
    name: String,
}

impl LayerNorm {
    pub fn new(normalized_shape: &[usize], eps: f64, dtype: DType) -> Result<LayerNorm> {
        if normalized_shape.is_empty() || normalized_shape.contains(&0) {
            return Err(NnError::Invalid(format!(
                "invalid normalized shape {:?}",
                normalized_shape
            )));
        }
        let w = Var::leaf_requires_grad(Tensor::ones(normalized_shape, dtype))?;
        let b = Var::leaf_requires_grad(Tensor::zeros(normalized_shape, dtype))?;
        Ok(LayerNorm {
            weight: w,
            bias: b,
            normalized_shape: normalized_shape.to_vec(),
            eps,
            name: String::new(),
        })
    }

    pub fn from_tensors(weight: Tensor, bias: Tensor, eps: f64) -> Result<LayerNorm> {
        if weight.shape() != bias.shape() || weight.shape().is_empty() {
            return Err(NnError::Shape(format!(
                "LayerNorm weight {:?} and bias {:?} must have equal non-empty shape",
                weight.shape(),
                bias.shape()
            )));
        }
        if weight.dtype() != bias.dtype() {
            return Err(NnError::Invalid(
                "LayerNorm weight/bias dtype mismatch".to_string(),
            ));
        }
        Ok(LayerNorm {
            normalized_shape: weight.shape().to_vec(),
            weight: Var::leaf_requires_grad(weight)?,
            bias: Var::leaf_requires_grad(bias)?,
            eps,
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn norm(&self, x: &Var) -> Result<Var> {
        Ok(A::layer_norm(
            x,
            &self.normalized_shape,
            Some(&self.weight),
            Some(&self.bias),
            self.eps,
        )?)
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.norm(x)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        vec![
            Parameter::new(nm("weight"), self.weight.clone()),
            Parameter::new(nm("bias"), self.bias.clone()),
        ]
    }
}

#[derive(Clone)]
pub struct RmsNorm {
    pub weight: Var,
    pub normalized_shape: Vec<usize>,
    pub eps: f64,
    name: String,
}

impl RmsNorm {
    pub fn new(normalized_shape: &[usize], eps: f64, dtype: DType) -> Result<RmsNorm> {
        if normalized_shape.is_empty() || normalized_shape.contains(&0) {
            return Err(NnError::Invalid(format!(
                "invalid normalized shape {:?}",
                normalized_shape
            )));
        }
        let w = Var::leaf_requires_grad(Tensor::ones(normalized_shape, dtype))?;
        Ok(RmsNorm {
            weight: w,
            normalized_shape: normalized_shape.to_vec(),
            eps,
            name: String::new(),
        })
    }

    pub fn from_tensors(weight: Tensor, eps: f64) -> Result<RmsNorm> {
        if weight.shape().is_empty() {
            return Err(NnError::Shape(
                "RmsNorm weight must be non-empty".to_string(),
            ));
        }
        Ok(RmsNorm {
            normalized_shape: weight.shape().to_vec(),
            weight: Var::leaf_requires_grad(weight)?,
            eps,
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn norm(&self, x: &Var) -> Result<Var> {
        Ok(A::rms_norm(
            x,
            &self.normalized_shape,
            Some(&self.weight),
            self.eps,
        )?)
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.norm(x)
    }
    fn parameters(&self) -> Vec<Parameter> {
        vec![Parameter {
            name: if self.name.is_empty() {
                "weight".to_string()
            } else {
                format!("{}.weight", self.name)
            },
            var: self.weight.clone(),
        }]
    }
}

/// Batch normalisation over `[N, C]` or `[N, C, ...]` inputs.
///
/// Training uses batch statistics and updates the exponential moving average
/// of the per-channel mean and unbiased variance; evaluation (`set_training(false)`)
/// normalises with those running statistics.
#[derive(Clone)]
pub struct BatchNorm1d {
    pub num_features: usize,
    pub weight: Var,
    pub bias: Var,
    running_mean: RefCell<Tensor>,
    running_var: RefCell<Tensor>,
    pub momentum: f64,
    pub eps: f64,
    training: Cell<bool>,
    name: String,
}

impl BatchNorm1d {
    pub fn new(num_features: usize, eps: f64, momentum: f64, dtype: DType) -> Result<BatchNorm1d> {
        if num_features == 0 {
            return Err(NnError::Invalid(
                "BatchNorm num_features must be positive".to_string(),
            ));
        }
        if !(eps > 0.0 && eps.is_finite()) {
            return Err(NnError::Invalid(format!("invalid BatchNorm eps {}", eps)));
        }
        if !(0.0..=1.0).contains(&momentum) {
            return Err(NnError::Invalid(format!(
                "BatchNorm momentum must be in [0, 1], got {}",
                momentum
            )));
        }
        Ok(BatchNorm1d {
            num_features,
            weight: Var::leaf_requires_grad(Tensor::ones(&[num_features], dtype))?,
            bias: Var::leaf_requires_grad(Tensor::zeros(&[num_features], dtype))?,
            running_mean: RefCell::new(Tensor::zeros(&[num_features], dtype)),
            running_var: RefCell::new(Tensor::ones(&[num_features], dtype)),
            momentum,
            eps,
            training: Cell::new(true),
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn running_mean(&self) -> Tensor {
        self.running_mean.borrow().clone()
    }

    pub fn running_var(&self) -> Tensor {
        self.running_var.borrow().clone()
    }

    fn update_running(&self, x: &Tensor) -> Result<()> {
        let shape = x.shape();
        if shape.len() < 2 || shape[1] != self.num_features {
            return Err(NnError::Shape(format!(
                "BatchNorm expects [N, {}] or [N, {}, ...], got {:?}",
                self.num_features,
                self.num_features,
                shape
            )));
        }
        let n = shape[0];
        let c = self.num_features;
        let spatial: usize = shape[2..].iter().product();
        let count = (n * spatial) as f64;
        if count == 0.0 {
            return Err(NnError::Shape(
                "BatchNorm over an empty batch".to_string(),
            ));
        }
        let vals = x.contiguous().to_vec_f64();
        let old_mean = self.running_mean.borrow().to_vec_f64();
        let old_var = self.running_var.borrow().to_vec_f64();
        let mut new_mean = vec![0f64; c];
        let mut new_var = vec![0f64; c];
        let m = self.momentum;
        for ch in 0..c {
            let mut mean = 0.0f64;
            for ni in 0..n {
                for s in 0..spatial {
                    mean += vals[(ni * c + ch) * spatial + s];
                }
            }
            mean /= count;
            let mut var = 0.0f64;
            for ni in 0..n {
                for s in 0..spatial {
                    let d = vals[(ni * c + ch) * spatial + s] - mean;
                    var += d * d;
                }
            }
            var /= count;
            let unbiased = if count > 1.0 {
                var * count / (count - 1.0)
            } else {
                var
            };
            new_mean[ch] = (1.0 - m) * old_mean[ch] + m * mean;
            new_var[ch] = (1.0 - m) * old_var[ch] + m * unbiased;
        }
        let dt = self.running_mean.borrow().dtype();
        *self.running_mean.borrow_mut() =
            Tensor::from_slice_with_dtype(&[c], &new_mean, dt)?;
        *self.running_var.borrow_mut() =
            Tensor::from_slice_with_dtype(&[c], &new_var, dt)?;
        Ok(())
    }

    pub fn normalized(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() < 2 || shape[1] != self.num_features {
            return Err(NnError::Shape(format!(
                "BatchNorm expects [N, {}] or [N, {}, ...], got {:?}",
                self.num_features,
                self.num_features,
                shape
            )));
        }
        let training = self.training.get();
        if training {
            self.update_running(&x.data())?;
        }
        let rm = self.running_mean.borrow();
        let rv = self.running_var.borrow();
        Ok(A::batch_norm(
            x,
            Some(&self.weight),
            Some(&self.bias),
            Some(&rm),
            Some(&rv),
            training,
            self.momentum,
            self.eps,
        )?)
    }
}

impl Module for BatchNorm1d {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.normalized(x)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        vec![
            Parameter::new(nm("weight"), self.weight.clone()),
            Parameter::new(nm("bias"), self.bias.clone()),
        ]
    }

    fn buffers(&self) -> Vec<(String, Tensor)> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        vec![
            (nm("running_mean"), self.running_mean.borrow().clone()),
            (nm("running_var"), self.running_var.borrow().clone()),
        ]
    }

    fn load_buffers(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        let mean_name = nm("running_mean");
        let var_name = nm("running_var");
        let mut seen_mean = false;
        let mut seen_var = false;
        for (k, t) in tensors {
            if t.shape() != [self.num_features] {
                return Err(NnError::Shape(format!(
                    "buffer '{}' expects shape [{}], got {:?}",
                    k,
                    self.num_features,
                    t.shape()
                )));
            }
            if *k == mean_name {
                *self.running_mean.borrow_mut() = t.clone();
                seen_mean = true;
            } else if *k == var_name {
                *self.running_var.borrow_mut() = t.clone();
                seen_var = true;
            } else {
                return Err(NnError::Invalid(format!(
                    "unexpected tensor '{}' in state dict",
                    k
                )));
            }
        }
        if !seen_mean || !seen_var {
            return Err(NnError::NotFound(format!(
                "BatchNorm state dict is missing '{}' or '{}'",
                mean_name, var_name
            )));
        }
        Ok(())
    }

    fn set_training(&mut self, training: bool) {
        self.training.set(training);
    }

    fn training(&self) -> bool {
        self.training.get()
    }
}

/// A normalisation layer selected by model configuration.
#[derive(Clone)]
pub enum NormLayer {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl NormLayer {
    pub fn layer(dim: usize, eps: f64, dtype: DType) -> Result<NormLayer> {
        Ok(NormLayer::Layer(LayerNorm::new(&[dim], eps, dtype)?))
    }
    pub fn rms(dim: usize, eps: f64, dtype: DType) -> Result<NormLayer> {
        Ok(NormLayer::Rms(RmsNorm::new(&[dim], eps, dtype)?))
    }
    pub fn with_name(self, name: &str) -> NormLayer {
        match self {
            NormLayer::Layer(l) => NormLayer::Layer(l.with_name(name)),
            NormLayer::Rms(r) => NormLayer::Rms(r.with_name(name)),
        }
    }
    pub fn norm(&self, x: &Var) -> Result<Var> {
        match self {
            NormLayer::Layer(l) => l.norm(x),
            NormLayer::Rms(r) => r.norm(x),
        }
    }
}

impl Module for NormLayer {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.norm(x)
    }
    fn parameters(&self) -> Vec<Parameter> {
        match self {
            NormLayer::Layer(l) => l.parameters(),
            NormLayer::Rms(r) => r.parameters(),
        }
    }
}

// ---------------------------------------------------------------------------
// Activations, dropout, softmax, flatten
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct ReLU;

impl Module for ReLU {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.relu()?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Sigmoid;

impl Module for Sigmoid {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.sigmoid()?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Tanh;

impl Module for Tanh {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.tanh()?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Silu;

impl Module for Silu {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.silu()?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Gelu {
    pub approximate_tanh: bool,
}

impl Gelu {
    pub fn exact() -> Self {
        Gelu {
            approximate_tanh: false,
        }
    }
    pub fn tanh() -> Self {
        Gelu {
            approximate_tanh: true,
        }
    }
}

impl Module for Gelu {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(A::gelu(x, self.approximate_tanh)?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Softmax {
    pub axis: isize,
}

impl Softmax {
    pub fn last() -> Self {
        Softmax { axis: -1 }
    }
}

impl Module for Softmax {
    fn forward(&self, x: &Var) -> Result<Var> {
        Ok(x.softmax(self.axis)?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

/// Inverted dropout.  Deterministic for a fixed `seed`: every training call
/// advances an internal counter so successive calls use distinct masks.
#[derive(Clone)]
pub struct Dropout {
    pub p: f64,
    training: bool,
    seed: u64,
    counter: Cell<u64>,
}

impl Dropout {
    pub fn new(p: f64, seed: u64) -> Result<Dropout> {
        if !(0.0..1.0).contains(&p) {
            return Err(NnError::Invalid(format!(
                "dropout probability must be in [0, 1), got {}",
                p
            )));
        }
        Ok(Dropout {
            p,
            training: true,
            seed,
            counter: Cell::new(0),
        })
    }
    pub fn eval_only(p: f64) -> Result<Dropout> {
        let mut d = Self::new(p, 0)?;
        d.training = false;
        Ok(d)
    }
    /// Number of training masks drawn since construction or restore.
    pub fn counter(&self) -> u64 {
        self.counter.get()
    }
    /// Restore a checkpointed mask counter so resumed training draws the
    /// same mask sequence as an uninterrupted run.
    pub fn set_counter(&self, value: u64) {
        self.counter.set(value);
    }
    /// Seed mixed with the mask counter.
    pub fn seed(&self) -> u64 {
        self.seed
    }
    /// Restore the seed of a checkpointed dropout module.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Var) -> Result<Var> {
        if !self.training || self.p == 0.0 {
            return Ok(x.clone());
        }
        let c = self.counter.get().wrapping_add(1);
        self.counter.set(c);
        let s = self
            .seed
            .wrapping_add(c.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Ok(A::dropout(x, self.p, true, s)?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn training(&self) -> bool {
        self.training
    }
}

/// Flatten all dimensions after the batch dimension.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flatten;

impl Module for Flatten {
    fn forward(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() <= 1 {
            return Ok(x.clone());
        }
        let rest: usize = shape[1..].iter().product();
        Ok(x.reshape(&[shape[0], rest])?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Convolution and pooling
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Conv2d {
    pub weight: Var,
    pub bias: Option<Var>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
    name: String,
}

impl Conv2d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        bias: bool,
        dtype: DType,
        seed: u64,
    ) -> Result<Conv2d> {
        if in_channels == 0
            || out_channels == 0
            || groups == 0
            || in_channels % groups != 0
            || out_channels % groups != 0
        {
            return Err(NnError::Invalid(format!(
                "invalid Conv2d channel configuration: in={} out={} groups={}",
                in_channels, out_channels, groups
            )));
        }
        if kernel.0 == 0 || kernel.1 == 0 {
            return Err(NnError::Invalid(
                "Conv2d kernel dimensions must be positive".to_string(),
            ));
        }
        let fan_in = (in_channels / groups) * kernel.0 * kernel.1;
        let w = init::kaiming_uniform(
            &[out_channels, in_channels / groups, kernel.0, kernel.1],
            fan_in,
            dtype,
            seed,
        )?;
        let bound = 1.0 / (fan_in as f64).sqrt();
        let b = if bias {
            Some(Var::leaf_requires_grad(init::uniform(
                &[out_channels],
                -bound,
                bound,
                dtype,
                seed ^ 0x5A5A,
            )?)?)
        } else {
            None
        };
        Ok(Conv2d {
            weight: Var::leaf_requires_grad(w)?,
            bias: b,
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            groups,
            name: String::new(),
        })
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn conv(&self, x: &Var) -> Result<Var> {
        Ok(x.conv2d(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )?)
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.conv(x)
    }
    fn parameters(&self) -> Vec<Parameter> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        let mut p = vec![Parameter::new(nm("weight"), self.weight.clone())];
        if let Some(b) = &self.bias {
            p.push(Parameter::new(nm("bias"), b.clone()));
        }
        p
    }
}

#[derive(Clone, Debug)]
pub struct Pool2d {
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub is_max: bool,
}

impl Pool2d {
    pub fn max(kernel: (usize, usize), stride: (usize, usize), padding: (usize, usize)) -> Self {
        Pool2d {
            kernel,
            stride,
            padding,
            is_max: true,
        }
    }
    pub fn avg(kernel: (usize, usize), stride: (usize, usize), padding: (usize, usize)) -> Self {
        Pool2d {
            kernel,
            stride,
            padding,
            is_max: false,
        }
    }
    pub fn pool(&self, x: &Var) -> Result<Var> {
        Ok(x.pool2d(self.kernel, self.stride, self.padding, self.is_max)?)
    }
}

impl Module for Pool2d {
    fn forward(&self, x: &Var) -> Result<Var> {
        self.pool(x)
    }
    fn parameters(&self) -> Vec<Parameter> {
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Recurrent layers
// ---------------------------------------------------------------------------

/// Multi-layer-free vanilla RNN cell applied over a sequence.
/// Input: `[batch, seq, input]`; output: `[batch, seq, hidden]` (tanh).
#[derive(Clone)]
pub struct Rnn {
    pub weight_ih: Var,
    pub weight_hh: Var,
    pub bias_ih: Var,
    pub bias_hh: Var,
    pub input_size: usize,
    pub hidden_size: usize,
    name: String,
}

impl Rnn {
    pub fn new(input_size: usize, hidden_size: usize, dtype: DType, seed: u64) -> Result<Rnn> {
        let bound = 1.0 / (hidden_size as f64).sqrt();
        let weight_ih = init::uniform(&[hidden_size, input_size], -bound, bound, dtype, seed)?;
        let weight_hh = init::uniform(
            &[hidden_size, hidden_size],
            -bound,
            bound,
            dtype,
            seed ^ 0x1111,
        )?;
        let bias_ih = init::uniform(&[hidden_size], -bound, bound, dtype, seed ^ 0x2222)?;
        let bias_hh = init::uniform(&[hidden_size], -bound, bound, dtype, seed ^ 0x3333)?;
        Ok(Rnn {
            weight_ih: Var::leaf_requires_grad(weight_ih)?,
            weight_hh: Var::leaf_requires_grad(weight_hh)?,
            bias_ih: Var::leaf_requires_grad(bias_ih)?,
            bias_hh: Var::leaf_requires_grad(bias_hh)?,
            input_size,
            hidden_size,
            name: String::new(),
        })
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
    pub fn run(&self, x: &Var) -> Result<Var> {
        self.forward(x)
    }
}

impl Module for Rnn {
    fn forward(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(NnError::Shape(format!(
                "Rnn expects [batch, seq, input], got {:?}",
                shape
            )));
        }
        if shape[2] != self.input_size {
            return Err(NnError::Shape(format!(
                "Rnn expects input size {}, got {}",
                self.input_size, shape[2]
            )));
        }
        let (batch, seq) = (shape[0], shape[1]);
        let mut h: Option<Var> = None;
        let mut outputs: Vec<Var> = Vec::with_capacity(seq);
        let wih_t = self.weight_ih.t()?;
        let whh_t = self.weight_hh.t()?;
        for t in 0..seq {
            let xt = x.narrow(1, t, 1)?.reshape(&[batch, self.input_size])?;
            let mut pre = xt.matmul(&wih_t)?.add(&self.bias_ih)?;
            if let Some(prev) = &h {
                pre = pre.add(&prev.matmul(&whh_t)?.add(&self.bias_hh)?)?;
            }
            let ht = pre.tanh()?;
            outputs.push(ht.unsqueeze(1)?);
            h = Some(ht);
        }
        Ok(A::concat(&outputs, 1)?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        vec![
            Parameter::new(nm("weight_ih"), self.weight_ih.clone()),
            Parameter::new(nm("weight_hh"), self.weight_hh.clone()),
            Parameter::new(nm("bias_ih"), self.bias_ih.clone()),
            Parameter::new(nm("bias_hh"), self.bias_hh.clone()),
        ]
    }
}

/// Single-layer LSTM over a sequence.
/// Input: `[batch, seq, input]`; output: `[batch, seq, hidden]`.
/// Gate order follows PyTorch: input, forget, cell (candidate), output.
#[derive(Clone)]
pub struct Lstm {
    pub weight_ih: Var,
    pub weight_hh: Var,
    pub bias_ih: Var,
    pub bias_hh: Var,
    pub input_size: usize,
    pub hidden_size: usize,
    name: String,
}

impl Lstm {
    pub fn new(input_size: usize, hidden_size: usize, dtype: DType, seed: u64) -> Result<Lstm> {
        let bound = 1.0 / (hidden_size as f64).sqrt();
        let weight_ih = init::uniform(&[4 * hidden_size, input_size], -bound, bound, dtype, seed)?;
        let weight_hh = init::uniform(
            &[4 * hidden_size, hidden_size],
            -bound,
            bound,
            dtype,
            seed ^ 0x4444,
        )?;
        let bias_ih = init::uniform(&[4 * hidden_size], -bound, bound, dtype, seed ^ 0x5555)?;
        let bias_hh_raw = init::uniform(&[4 * hidden_size], -bound, bound, dtype, seed ^ 0x6666)?;
        // Forget-gate bias of 1 (common practice, matches PyTorch default init).
        let bhh = with_no_grad(|| -> Result<Tensor> {
            let mut vals = bias_hh_raw.to_vec_f64();
            for v in vals.iter_mut().skip(hidden_size).take(hidden_size) {
                *v += 1.0;
            }
            Ok(Tensor::from_slice_with_dtype(
                &[4 * hidden_size],
                &vals,
                dtype,
            )?)
        })?;
        Ok(Lstm {
            weight_ih: Var::leaf_requires_grad(weight_ih)?,
            weight_hh: Var::leaf_requires_grad(weight_hh)?,
            bias_ih: Var::leaf_requires_grad(bias_ih)?,
            bias_hh: Var::leaf_requires_grad(bhh)?,
            input_size,
            hidden_size,
            name: String::new(),
        })
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
    pub fn run(&self, x: &Var) -> Result<Var> {
        self.forward(x)
    }
}

impl Module for Lstm {
    fn forward(&self, x: &Var) -> Result<Var> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(NnError::Shape(format!(
                "Lstm expects [batch, seq, input], got {:?}",
                shape
            )));
        }
        let (batch, seq, hdim) = (shape[0], shape[1], self.hidden_size);
        if shape[2] != self.input_size {
            return Err(NnError::Shape(format!(
                "Lstm expects input size {}, got {}",
                self.input_size, shape[2]
            )));
        }
        let wih_t = self.weight_ih.t()?;
        let whh_t = self.weight_hh.t()?;
        let bias_total = self.bias_ih.add(&self.bias_hh)?;
        let mut h: Option<Var> = None;
        let mut c: Option<Var> = None;
        let mut outputs: Vec<Var> = Vec::with_capacity(seq);
        for t in 0..seq {
            let xt = x.narrow(1, t, 1)?.reshape(&[batch, self.input_size])?;
            let mut gates = xt.matmul(&wih_t)?.add(&bias_total)?;
            if let Some(prev_h) = &h {
                gates = gates.add(&prev_h.matmul(&whh_t)?)?;
            }
            let gi = gates.narrow(1, 0, hdim)?.sigmoid()?;
            let gf = gates.narrow(1, hdim, hdim)?.sigmoid()?;
            let gg = gates.narrow(1, 2 * hdim, hdim)?.tanh()?;
            let go = gates.narrow(1, 3 * hdim, hdim)?.sigmoid()?;
            let prev_c = match &c {
                Some(cv) => cv.clone(),
                None => Var::leaf(Tensor::zeros(&[batch, hdim], x.dtype())),
            };
            let new_c = gf.mul(&prev_c)?.add(&gi.mul(&gg)?)?;
            let new_h = go.mul(&new_c.tanh()?)?;
            outputs.push(new_h.unsqueeze(1)?);
            h = Some(new_h);
            c = Some(new_c);
        }
        Ok(A::concat(&outputs, 1)?)
    }
    fn parameters(&self) -> Vec<Parameter> {
        let nm = |s: &str| {
            if self.name.is_empty() {
                s.to_string()
            } else {
                format!("{}.{}", self.name, s)
            }
        };
        vec![
            Parameter::new(nm("weight_ih"), self.weight_ih.clone()),
            Parameter::new(nm("weight_hh"), self.weight_hh.clone()),
            Parameter::new(nm("bias_ih"), self.bias_ih.clone()),
            Parameter::new(nm("bias_hh"), self.bias_hh.clone()),
        ]
    }
}

// ---------------------------------------------------------------------------
// Sequential container
// ---------------------------------------------------------------------------

pub struct Sequential {
    pub layers: Vec<Box<dyn Module>>,
    training: bool,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn Module>>) -> Self {
        Sequential {
            layers,
            training: true,
        }
    }

    pub fn push(&mut self, layer: Box<dyn Module>) {
        self.layers.push(layer);
    }

    pub fn set_training_all(&mut self, training: bool) {
        self.training = training;
        for l in &mut self.layers {
            l.set_training(training);
        }
    }

    pub fn run(&self, x: &Var) -> Result<Var> {
        self.forward(x)
    }

    pub fn forward_with_names(&self, x: &Var) -> Result<Var> {
        self.forward(x)
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Var) -> Result<Var> {
        let mut cur = x.clone();
        for layer in &self.layers {
            cur = layer.forward(&cur)?;
        }
        Ok(cur)
    }
    fn parameters(&self) -> Vec<Parameter> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let p = prefix_params(&format!("{}", i), layer.parameters());
            out.extend(p);
        }
        out
    }
    fn buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (k, t) in layer.buffers() {
                out.push((format!("{}.{}", i, k), t));
            }
        }
        out
    }
    fn load_buffers(&mut self, tensors: &[(String, Tensor)]) -> Result<()> {
        let mut used = vec![false; tensors.len()];
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("{}.", i);
            let mut sub: Vec<(String, Tensor)> = Vec::new();
            for (j, (k, t)) in tensors.iter().enumerate() {
                if let Some(rest) = k.strip_prefix(&prefix) {
                    sub.push((rest.to_string(), t.clone()));
                    used[j] = true;
                }
            }
            layer.load_buffers(&sub)?;
        }
        if let Some((_, (k, _))) = tensors
            .iter()
            .enumerate()
            .find(|(j, _)| !used[*j])
        {
            return Err(NnError::Invalid(format!(
                "unexpected tensor '{}' in state dict",
                k
            )));
        }
        Ok(())
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        for l in &mut self.layers {
            l.set_training(training);
        }
    }
    fn training(&self) -> bool {
        self.training
    }
}

/// Prefix all parameter names with `prefix + "."` (or return unchanged when
/// prefix is empty).  Used by composite modules.
pub fn with_prefix(prefix: &str, params: Vec<Parameter>) -> Vec<Parameter> {
    prefix_params(prefix, params)
}
