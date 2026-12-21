//! Neolang compiler (`neoc`) — built strictly from `spec/` (Core v1).
//!
//! Flat module structure: one file per compiler stage, no nested module folders.
//! Safety invariant: the compiler core is 100% safe Rust (`#![deny(unsafe_code)]`),
//! with `unsafe` quarantined strictly to JIT executable mapping, mmap, and `neort`.

#![deny(unsafe_code)]

pub mod aarch64;
pub mod asm_verify;
pub mod ast;
pub mod config;
pub mod diag;
pub mod driver;
pub mod fmt;
pub mod gpu_msl;
pub mod gpu_spirv;
pub mod inspect;
pub mod ir;
pub mod lexer;
pub mod link;
pub mod lower;
pub mod lsp;
pub mod opt;
pub mod parser;
pub mod regalloc;
pub mod sema;
pub mod span;
pub mod x86_64;

pub use neort as runtime;
pub use neort::font as runtime_font;
pub use neort::gpu as runtime_gpu;
pub use neort::window as runtime_window;
