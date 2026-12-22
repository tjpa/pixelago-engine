//! Sampling shared by the families that take a sampler and a scheduler (MOSS-Image, FLUX.2 Klein): the standard
//! schedules over a model's sampling table, and the deterministic samplers, written once over a model's guided
//! velocity.

pub mod schedule;
pub mod solvers;

// (generated, kept as written)
#[cfg(test)]
#[rustfmt::skip]
#[allow(clippy::excessive_precision)] // generated: the values as torch printed them
pub(crate) mod fixture;
