//! The engine's error type. Model code passes errors up with `?`; a node reports the first one to the frontend.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// A CUDA driver, cuBLAS or NVRTC call failed.
    Cuda(String),
    /// A CUDA driver call failed with CUDA_ERROR_OUT_OF_MEMORY (the GPU's memory was full). Shown as `Cuda` is; the
    /// executor matches on it to make room and run the node again.
    OutOfMemory(String),
    /// An op was given tensors whose dtypes or shapes it does not take.
    Shape(String),
    /// A node's inputs are not ones it can run with (a size the model does not take, a missing wire): said as is,
    /// the message naming the node.
    Node(String),
    /// A checkpoint is missing a tensor, or its header is malformed.
    Checkpoint(String),
    /// Reading a file failed.
    Io(std::io::Error),
    /// The graph core's plan could not be carried out as made (a reused output missing from the cache).
    Core(String),
    /// The job was asked to stop.
    Interrupted,
    /// The engine's own code panicked (a bug): the message, so the job fails instead of the server.
    Internal(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// What went wrong, as the protocol's stable name (`pixelago_protocol::code`), for a run's `Failed`.
    pub fn code(&self) -> &'static str {
        use pixelago_protocol::code;
        match self {
            Error::OutOfMemory(_) => code::OUT_OF_MEMORY,
            Error::Cuda(_) => code::GPU,
            Error::Node(_) => code::NODE,
            Error::Checkpoint(_) => code::MODEL_FILE,
            Error::Io(_) => code::FILE,
            Error::Shape(_) | Error::Core(_) | Error::Internal(_) | Error::Interrupted => code::INTERNAL,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cuda(m) | Error::OutOfMemory(m) => write!(f, "CUDA: {m}"),
            Error::Shape(m) => write!(f, "shape: {m}"),
            Error::Node(m) => write!(f, "{m}"),
            Error::Checkpoint(m) => write!(f, "checkpoint: {m}"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Core(m) => write!(f, "core: {m}"),
            Error::Interrupted => write!(f, "interrupted"),
            Error::Internal(m) => write!(f, "internal error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    /// What went wrong alone, for a message that names what it went wrong with: what could not be read of a person's
    /// file is no fault of the engine's code, as a wrong shape elsewhere is.
    pub(crate) fn why(self) -> String {
        match self {
            Error::Shape(m) => m,
            e => e.to_string(),
        }
    }

    /// A failed driver call's error: `OutOfMemory` when the driver said so, otherwise `Cuda`, with message `m`.
    pub(crate) fn driver(r: cudarc::driver::sys::CUresult, m: String) -> Error {
        if r == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            Error::OutOfMemory(m)
        } else {
            Error::Cuda(m)
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<cudarc::driver::DriverError> for Error {
    fn from(e: cudarc::driver::DriverError) -> Self {
        Error::driver(e.0, format!("{e:?}"))
    }
}

impl From<cudarc::cublas::result::CublasError> for Error {
    fn from(e: cudarc::cublas::result::CublasError) -> Self {
        Error::Cuda(format!("cuBLAS {e:?}"))
    }
}

/// Turns a raw driver call's status into a `Result`, naming the call.
pub(crate) fn check(r: cudarc::driver::sys::CUresult, what: &str) -> Result<()> {
    if r == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::driver(r, format!("{what}: {r:?}")))
    }
}

/// Fails with a shape error unless `cond` holds.
macro_rules! ensure {
    ($cond:expr, $($fmt:tt)*) => {
        if !$cond {
            return Err($crate::error::Error::Shape(format!($($fmt)*)));
        }
    };
}
pub(crate) use ensure;

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::sys::CUresult;

    /// The driver's out-of-memory status becomes `OutOfMemory` (what the executor recovers from), every other failure
    /// `Cuda`; both read as before.
    #[test]
    fn out_of_memory_is_typed() {
        let e = check(CUresult::CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc").unwrap_err();
        assert!(matches!(e, Error::OutOfMemory(_)), "{e:?}");
        assert_eq!(e.to_string(), "CUDA: cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY");
        let e = Error::from(cudarc::driver::DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY));
        assert!(matches!(e, Error::OutOfMemory(_)), "{e:?}");
        let e = check(CUresult::CUDA_ERROR_INVALID_VALUE, "cuMemAlloc").unwrap_err();
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
        assert!(check(CUresult::CUDA_SUCCESS, "cuMemAlloc").is_ok());
    }
}
