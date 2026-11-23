#import "template.typ": *

= Introduction

This document is the formal language specification for *Neolang*, a statically typed,
compiled, data-oriented systems language designed for high-throughput interactive
software—in particular software-rendered user interfaces, media applications, and
next-generation web/application platforms—and engineered to interoperate cleanly
alongside Rust.

== Design Goals

#rule("intro.goals.fast-compile")[
  *Millisecond-scale compilation.* Neolang's syntax and semantics are intentionally
  constrained to support a 1.5-pass, zero-link native compiler (x86-64 and AArch64) with
  both JIT and AOT execution. Every language feature MUST have a predictable, local
  lowering without global whole-program type solving or heavy monomorphization.
]

#rule("intro.goals.data-oriented")[
  *First-class Structure-of-Arrays (SoA) and SIMD.* Data-oriented layout (`Table[T]`),
  structural column projections (`view`), vectorizable kernels (`sys`), explicit 128-bit
  vector structs (`@simd`), and hazard-checked `pipeline`s are core language constructs
  rather than library patterns.
]

#rule("intro.goals.simple-safety")[
  *Lexical memory safety without lifetime annotations.* Neolang provides affine ownership,
  call-scoped and block-scoped lexical borrowing, origin-tracked slices (`from`),
  arena regions, and generational `Handle[T]` references instead of a general borrow
  checker with lifetime parameters.
]

#rule("intro.goals.ui-ergonomics")[
  *Zero-overhead declarative UI.* Indentation-scoped containers (`with` + `Scope` protocol)
  and stack-descriptor builder chains (`set` parameters) allow immediate-mode and
  arena-backed UI trees to be authored declaratively without closures or heap allocation.
]

== Notation and Conventions

Grammar productions throughout this specification use an EBNF notation modeled on the
Rust Reference:

#table(
  columns: (auto, 1fr),
  inset: 6pt,
  stroke: 0.5pt + luma(210),
  [*Notation*], [*Meaning*],
  [`RuleName`], [A reference to another named grammar rule defined in this specification (for example, `Expr` or `StructField`).],
  [`"token"` or `` `kw` ``], [An exact literal token, symbol, or keyword as written in source code.],
  [`A B`], [`A` followed by `B`.],
  [`A | B`], [Either `A` or `B`.],
  [`A?`], [Optional: zero or one occurrence of `A`.],
  [`A*`], [Zero or more occurrences of `A`.],
  [`A+`], [One or more occurrences of `A`.],
  [`INDENT` / `DEDENT` / `NEWLINE`], [Synthetic layout tokens emitted by the lexer to mark indentation blocks and line breaks.],
)

#rule("intro.normative")[
  The body text and `Syntax` boxes define the official language rules that a Neolang
  compiler must follow. *Note* boxes give extra context or examples without adding new
  rules. *Design Tension* boxes highlight open interactions between features that are
  still being finalized (summarized in Chapter 10).
]

== Compilation Model Overview

#rule("intro.compile.two-phase")[
  A Neolang translation unit is compiled in two lightweight phases (a "1.5-pass" architecture):
  1. *Pass 1 (Declaration & Layout Scan):* Scans all top-level declarations (`struct`, `enum`,
     `flags`, `view`, `const`, and signatures of `fn`, `sys`, `pipeline`) into a
     read-only symbol and layout table. Function bodies are captured as lazy token spans
     (`LazyTokens`) without constructing a persistent AST.
  2. *Pass 1.5 (Parallel Body Compilation):* Each function, system, or pipeline body is
     parsed into a reusable scratch arena, type-checked, and lowered directly to native
     machine code (or JIT buffer) in parallel across worker threads.
]

#rule("intro.compile.forward-ref")[
  Because Pass 1 resolves all top-level signatures and type layouts before any body is
  compiled, top-level items MAY reference one another in any declaration order without
  forward declarations or header files.
]
