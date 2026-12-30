//! Pixelago's engine: tensors on the GPU, a weight store, and the op library models are written with.
//!
//! Model code holds an `Engine` and calls ops from `ops`. Every op checks its inputs' dtypes and shapes, queues its
//! kernels on the one compute stream and returns at once; results are read back with `Tensor::to_bytes` and friends,
//! which wait for the queue.

pub mod access;
pub mod device;
pub mod edges;
pub mod error;
pub mod exec;
pub mod fetch;
pub mod fileio;
pub mod files;
pub mod flac;
pub mod fma;
pub mod folder;
pub mod formats;
pub mod graph;
mod launch;
pub mod mask;
mod model_names;
pub mod models;
pub mod nodes;
pub mod ops;
pub mod picture;
pub mod png;
pub mod queue_file;
pub mod resize;
pub mod safetensors;
pub mod sampling;
pub mod scale;
pub mod server;
pub mod sound;
pub mod system;
pub mod tensor;
pub mod testing;
pub mod tls;
pub mod tokenizer;
pub mod torch_rng;
pub mod unchanged;
pub mod video;
pub mod weights;

use std::sync::Arc;

pub use device::Device;
pub use error::{Error, Result};
pub use tensor::{DType, Shape, Tensor};
pub use weights::{Convert, Residence, Residency, Weight, WeightStore};

/// What model code runs against: the GPU and its weight store.
pub struct Engine {
    pub dev: Arc<Device>,
    pub weights: WeightStore,
}

impl Engine {
    /// Opens GPU `ordinal` and starts its weight store.
    pub fn new(ordinal: usize) -> Result<Engine> {
        let dev = Device::new(ordinal)?;
        let weights = WeightStore::new(&dev)?;
        Ok(Engine { dev, weights })
    }
}
