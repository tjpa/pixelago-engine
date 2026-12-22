//! The graph core's request and answer, and their wire format: shared with the frontends, in
//! `pixelago_protocol::graph_core` (reading a graph into a request and the core's errors into problems are the same
//! code on both sides).

pub use pixelago_protocol::graph_core::*;

impl From<CoreError> for crate::error::Error {
    fn from(e: CoreError) -> Self {
        crate::error::Error::Core(e.0)
    }
}
