//! Compiler configuration, profiles (`sandbox` vs `native`), targets, and
//! independently toggleable optimization flags (`OptConfig`).

use std::fmt;

/// Compilation profile defined by `spec/09_reflection_profiling_ffi.typ` (`ffi.profiles`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CompileProfile {
    /// Rejects `extern:`, `unsafe:`, and `Ptr[T]` at compile time.
    Sandbox,
    /// Permits `extern:`, `unsafe:`, and `Ptr[T]` for FFI interop.
    #[default]
    Native,
}

/// Target operating system bitmask (`ffi.os`).
pub const OS_MACOS: u8 = 1 << 0;
pub const OS_WINDOWS: u8 = 1 << 1;
pub const OS_LINUX: u8 = 1 << 2;
pub const OS_UEFI: u8 = 1 << 3;
pub const OS_ALL: u8 = OS_MACOS | OS_WINDOWS | OS_LINUX | OS_UEFI;

/// Execution-domain capability `forbids` bitmask (`ffi.cap.mask`, bits 0..=7).
pub const CAP_NO_ALLOC: u64 = 1 << 0;
pub const CAP_NO_LOCK: u64 = 1 << 1;
pub const CAP_NO_IO: u64 = 1 << 2;
pub const CAP_NO_BLOCKING: u64 = 1 << 3;
pub const CAP_NO_FLOAT: u64 = 1 << 4;
pub const CAP_NO_SIMD: u64 = 1 << 5;

/// Execution-domain capability `needs`/`grants` bitmask (`ffi.cap.mask`, bits 8..=15).
/// Disjoint from `forbids` bits so masks never collide when formatted or combined.
pub const CAP_MAIN_THREAD: u64 = 1 << 8;
pub const CAP_COM_STA: u64 = 1 << 9;
pub const CAP_COM_MTA: u64 = 1 << 10;
pub const CAP_OFFTHREAD: u64 = 1 << 11;
pub const CAP_INTERRUPTS_DISABLED: u64 = 1 << 12;

/// Target operating system (`ffi.os`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetOs {
    MacOs,
    Windows,
    Linux,
    Uefi,
}

impl TargetOs {
    pub const fn host() -> Self {
        #[cfg(target_os = "macos")]
        {
            TargetOs::MacOs
        }
        #[cfg(target_os = "windows")]
        {
            TargetOs::Windows
        }
        #[cfg(target_os = "linux")]
        {
            TargetOs::Linux
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            TargetOs::Linux
        }
    }

    #[inline]
    pub const fn mask(self) -> u8 {
        match self {
            TargetOs::MacOs => OS_MACOS,
            TargetOs::Windows => OS_WINDOWS,
            TargetOs::Linux => OS_LINUX,
            TargetOs::Uefi => OS_UEFI,
        }
    }
}

/// Supported 64-bit native targets (`types.prim.targets`, `@arch(x64|arm64)`).
pub const ARCH_X64: u8 = 1 << 0;
pub const ARCH_ARM64: u8 = 1 << 1;
pub const ARCH_ALL: u8 = ARCH_X64 | ARCH_ARM64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetArch {
    X86_64,
    AArch64,
}

impl TargetArch {
    #[inline]
    pub const fn mask(self) -> u8 {
        match self {
            TargetArch::X86_64 => ARCH_X64,
            TargetArch::AArch64 => ARCH_ARM64,
        }
    }
    pub const fn host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            TargetArch::AArch64
        }
        #[cfg(target_arch = "x86_64")]
        {
            TargetArch::X86_64
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            compile_error!("neoc supports 64-bit x86_64 and aarch64 hosts only")
        }
    }

    pub fn default_simd_bytes(self) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if self == TargetArch::X86_64 && std::is_x86_feature_detected!("avx2") {
            return 32;
        }
        16
    }

    pub fn parse_spec(spec: &str) -> Option<(Self, u32)> {
        match spec {
            "aarch64" | "arm64" | "aarch64-neon" | "arm64-neon" | "aarch64-v8" | "arm64-v8"
            | "aarch64-lse" | "arm64-lse" => Some((Self::AArch64, 16)),
            "x86_64" | "x64" => Some((Self::X86_64, Self::X86_64.default_simd_bytes())),
            "x86_64-sse" | "x64-sse" => Some((Self::X86_64, 16)),
            "x86_64-avx2" | "x64-avx2" => Some((Self::X86_64, 32)),
            "x86_64-avx512" | "x64-avx512" => Some((Self::X86_64, 64)),
            _ => None,
        }
    }
}

/// Swappable register allocation strategies operating directly on `IrFunc`
/// and producing the identical `RegAllocation` output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RegAllocKind {
    #[default]
    LinearScan,
    ReverseSweep,
}

/// Independently toggleable optimizations for A/B benchmarking and bug bisection.
///
/// Invariant: no downstream stage may assume any optional pass ran.
/// `OptConfig::none()` and `OptConfig::default()` must always be semantically identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptConfig {
    // IR passes (each: IrFunc -> IrFunc, verified after each pass in debug/test)
    pub const_fold: bool,
    pub sroa: bool,
    pub inline: bool,
    pub cse: bool,
    pub licm: bool,
    pub dce: bool,
    pub tail_call: bool,

    // Backend strategies & passes
    pub regalloc: RegAllocKind,
    pub reg_hints: bool,
    pub addr_folding: bool,
    pub leaf_pruning: bool,
    pub shrink_wrap: bool,
    pub peephole: bool,
}

impl Default for OptConfig {
    /// The single fast default compiler configuration.
    fn default() -> Self {
        Self {
            const_fold: true,
            sroa: true,
            inline: true,
            cse: true,
            licm: true,
            dce: true,
            tail_call: true,
            regalloc: RegAllocKind::LinearScan,
            reg_hints: true,
            addr_folding: true,
            leaf_pruning: true,
            shrink_wrap: true,
            peephole: true,
        }
    }
}

impl OptConfig {
    /// Disables all optional passes (reference baseline for differential testing & bisection).
    pub const fn none() -> Self {
        Self {
            const_fold: false,
            sroa: false,
            inline: false,
            cse: false,
            licm: false,
            dce: false,
            tail_call: false,
            regalloc: RegAllocKind::LinearScan,
            reg_hints: false,
            addr_folding: false,
            leaf_pruning: false,
            shrink_wrap: false,
            peephole: false,
        }
    }

    /// Applies a comma-separated flag list such as
    /// `"none,+sroa,+shrink_wrap,regalloc=reverse_sweep"` or `"-licm,-tail_call"`.
    pub fn apply_flags(&mut self, spec: &str) -> Result<(), String> {
        for raw in spec.split(',') {
            let item = raw.trim();
            if item.is_empty() {
                continue;
            }
            if item == "none" {
                *self = Self::none();
                continue;
            }
            if item == "default" || item == "all" {
                *self = Self::default();
                continue;
            }
            if let Some(val) = item.strip_prefix("regalloc=") {
                self.regalloc = match val {
                    "linear_scan" => RegAllocKind::LinearScan,
                    "reverse_sweep" => RegAllocKind::ReverseSweep,
                    other => {
                        return Err(format!(
                            "unknown regalloc `{other}` (expected `linear_scan` or `reverse_sweep`)"
                        ));
                    }
                };
                continue;
            }
            let (enable, name) = if let Some(n) = item.strip_prefix('+') {
                (true, n)
            } else if let Some(n) = item.strip_prefix('-') {
                (false, n)
            } else {
                (true, item)
            };
            match name {
                "const_fold" => self.const_fold = enable,
                "sroa" => self.sroa = enable,
                "inline" => self.inline = enable,
                "cse" => self.cse = enable,
                "licm" => self.licm = enable,
                "dce" => self.dce = enable,
                "tail_call" => self.tail_call = enable,
                "reg_hints" => self.reg_hints = enable,
                "addr_folding" => self.addr_folding = enable,
                "leaf_pruning" => self.leaf_pruning = enable,
                "shrink_wrap" => self.shrink_wrap = enable,
                "peephole" => self.peephole = enable,
                other => return Err(format!("unknown optimization flag `{other}`")),
            }
        }
        Ok(())
    }

    /// Names of all boolean toggle flags (used by automated bug bisection).
    pub const BOOL_FLAGS: &'static [&'static str] = &[
        "const_fold",
        "sroa",
        "inline",
        "cse",
        "licm",
        "dce",
        "tail_call",
        "reg_hints",
        "addr_folding",
        "leaf_pruning",
        "shrink_wrap",
        "peephole",
    ];
}

impl fmt::Display for OptConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ra = match self.regalloc {
            RegAllocKind::LinearScan => "linear_scan",
            RegAllocKind::ReverseSweep => "reverse_sweep",
        };
        write!(f, "regalloc={ra}")?;
        let flags = [
            ("const_fold", self.const_fold),
            ("sroa", self.sroa),
            ("inline", self.inline),
            ("cse", self.cse),
            ("licm", self.licm),
            ("dce", self.dce),
            ("tail_call", self.tail_call),
            ("reg_hints", self.reg_hints),
            ("addr_folding", self.addr_folding),
            ("leaf_pruning", self.leaf_pruning),
            ("shrink_wrap", self.shrink_wrap),
            ("peephole", self.peephole),
        ];
        for (name, on) in flags {
            write!(f, ",{}{name}", if on { '+' } else { '-' })?;
        }
        Ok(())
    }
}

/// Top-level compiler options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    pub target: TargetArch,
    pub target_os: TargetOs,
    pub profile: CompileProfile,
    pub opt: OptConfig,
    pub enable_profiling: bool,
    /// When `true`, default integer arithmetic traps on overflow (always forced `true`
    /// in `CompileProfile::Sandbox`).
    pub check_overflow: bool,
    /// When `true`, emits AOT symbol-relocated stubs for runtime & `extern:` calls
    /// instead of baking JIT process-local function addresses.
    pub aot: bool,
    /// When `true`, compiles `@test` functions for execution under `neoc test`.
    /// When `false`, `@test` bodies are skipped during Pass 1.5 (zero codegen cost).
    pub test_mode: bool,
    /// When `true`, compiles `@bench` functions for execution under `neoc bench`.
    /// When `false`, `@bench` bodies are skipped during Pass 1.5 (zero codegen cost).
    pub bench_mode: bool,
    /// When `true`, records human-readable assembly text during codegen (`neoc asm`).
    pub emit_asm: bool,
    /// When `true`, records tagged lowering telemetry (`FnLoweringReport`) during codegen.
    pub inspect: bool,
    /// When `true`, reserves `RBP` and emits frame pointers on non-Win64 x86-64 for stack sampling.
    pub frame_pointers: bool,
    /// When `true`, records lightweight `(pc_offset, Span)` line mappings for profiler attribution.
    pub record_lines: bool,
    /// When `true`, unresolved reachable `extern:` symbols fail compilation in JIT mode.
    pub require_externs: bool,
    /// When `true` (and `!aot`), preloads `@link(...)` dynamic libraries for JIT execution.
    pub preload_jit_libs: bool,
    /// Target hardware SIMD vector width in bytes (`16`, `32`, or `64`).
    /// Drives `TARGET_SIMD_BYTES`, `simd_registers(T)`, and AVX2/NEON vector lowering.
    pub target_simd_bytes: u32,
    /// When `true` (or when `target_os == TargetOs::Uefi`), forbids `neort` runtime imports,
    /// lowers bounds traps to bare `ud2`/`brk`, and skips OS stack probes.
    pub freestanding: bool,
    /// When `true`, avoids emitting SSE/XMM instructions in compiler-generated code (e.g. `Memcpy`).
    pub no_simd: bool,
    /// When `true` on AArch64, emit ARMv8.1 LSE atomics (`ldadd`/`cas`); when `false` (`aarch64-v8`),
    /// emit baseline ARMv8.0 LL/SC (`ldxr`/`stxr`) loops.
    pub arm64_lse: bool,
}

impl CompileOptions {
    #[inline]
    pub const fn overflow_checks_enabled(self) -> bool {
        self.check_overflow || matches!(self.profile, CompileProfile::Sandbox)
    }

    #[inline]
    pub const fn is_freestanding(self) -> bool {
        self.freestanding || matches!(self.target_os, TargetOs::Uefi)
    }

    #[inline]
    pub const fn use_avx2(self) -> bool {
        !self.no_simd && matches!(self.target, TargetArch::X86_64) && self.target_simd_bytes >= 32
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        let target = TargetArch::host();
        Self {
            target,
            target_os: TargetOs::host(),
            profile: CompileProfile::Native,
            opt: OptConfig::default(),
            enable_profiling: false,
            check_overflow: true,
            aot: false,
            test_mode: false,
            bench_mode: false,
            emit_asm: false,
            inspect: false,
            frame_pointers: false,
            record_lines: false,
            require_externs: false,
            preload_jit_libs: true,
            target_simd_bytes: target.default_simd_bytes(),
            freestanding: false,
            no_simd: false,
            arm64_lse: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_flags_parse_and_bisect_names() {
        let mut cfg = OptConfig::default();
        cfg.apply_flags("-licm,-tail_call,regalloc=reverse_sweep")
            .unwrap();
        assert!(!cfg.licm);
        assert!(!cfg.tail_call);
        assert!(cfg.sroa);
        assert_eq!(cfg.regalloc, RegAllocKind::ReverseSweep);

        // Every flag in BOOL_FLAGS must parse cleanly.
        for &flag in OptConfig::BOOL_FLAGS {
            let mut c = OptConfig::none();
            c.apply_flags(&format!("+{flag}")).unwrap();
            assert_ne!(c, OptConfig::none());
            c.apply_flags(&format!("-{flag}")).unwrap();
            assert_eq!(c, OptConfig::none());
        }

        assert!(cfg.apply_flags("+unknown_pass").is_err());
        assert!(cfg.apply_flags("regalloc=invalid").is_err());
    }
}
