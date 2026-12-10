//! What most of chickpea uses, in one `use crate::prelude::*`: logging,
//! `Arc`, clap's derives, and data-beans' and legume-numeric's sparse I/O,
//! matrix traits and random projection.

pub use log::info;
pub use std::sync::Arc;

pub use data_beans::sparse_io::*;
pub use data_beans::sparse_io_stack::*;
pub use data_beans::sparse_io_vector::*;

pub use clap::{Args, Parser, Subcommand, ValueEnum};

pub use legume_numeric::matrix::common_io::mkdir_parent;
pub use legume_numeric::matrix::traits::*;

pub use data_beans::alg::random_projection::*;
