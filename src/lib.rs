//! Neolang compiler (`neoc`) — built strictly from `spec/` (Core v1).
//!
//! Flat module structure: one file per compiler stage, no nested module folders.
//! Safety invariant: the compiler core is 100% safe Rust (`#![deny(unsafe_code)]`),
//! with `unsafe` quarantined strictly to JIT executable mapping, mmap, and runtime.

#![deny(unsafe_code)]

pub mod aarch64;
pub mod ast;
pub mod config;
pub mod driver;
pub mod gpu_msl;
pub mod gpu_spirv;
pub mod ir;
pub mod lexer;
pub mod link;
pub mod lower;
pub mod lsp;
pub mod opt;
pub mod parser;
pub mod regalloc;
pub mod runtime;
pub mod runtime_font;
pub mod runtime_gpu;
pub mod runtime_window;
pub mod sema;
pub mod span;
pub mod x86_64;
