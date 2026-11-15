// Static offline search index for Neolang Documentation
window.NEOLANG_SEARCH_INDEX = [
  // Language Guide & Syntax
  { name: "Primitive Types (i8..i64, u8..u64, f32, f64, bool, str)", category: "Language", desc: "Built-in numerical, boolean, string, and void types", url: "lang/types.html" },
  { name: "Slices [T]", category: "Language", desc: "Dual-word pointer + length slice views, subslicing, and iteration", url: "lang/slices.html" },
  { name: "struct", category: "Keyword", desc: "Contiguous composite structures with named and positional initializers", url: "lang/structs.html" },
  { name: "enum", category: "Keyword", desc: "Algebraic data types with unit and tuple payload variants", url: "lang/enums.html" },
  { name: "flags", category: "Keyword", desc: "First-class bitflags with automatic power-of-two values and bitwise folding", url: "lang/flags.html" },
  { name: "if / else", category: "Keyword", desc: "Conditional branching expressions and statements", url: "lang/control-flow.html#if-else" },
  { name: "loop .. in ..", category: "Keyword", desc: "Bounded range and slice iteration with optional where clauses", url: "lang/control-flow.html#loop" },
  { name: "match", category: "Keyword", desc: "Exhaustive pattern matching with guards, range patterns, and destructuring", url: "lang/control-flow.html#match" },
  { name: "fn (Functions & UFCS)", category: "Keyword", desc: "Function declarations, Uniform Function Call Syntax, and parameter modes", url: "lang/functions.html" },
  { name: "set (Fluent Call Builders)", category: "Keyword", desc: "Default parameter declarations and chained fluent method call ABI", url: "lang/functions.html#set-builders" },
  
  // Data-Oriented Design (DOD)
  { name: "table", category: "Keyword", desc: "Structure of Arrays (SoA) tables with generational index handles", url: "lang/tables-and-handles.html" },
  { name: "table.spawn()", category: "Function", desc: "Allocates a new slot in an SoA table and returns a generational handle", url: "lang/tables-and-handles.html#spawn" },
  { name: "table.destroy()", category: "Function", desc: "Frees a table slot and bumps slot generation to prevent dangling handles", url: "lang/tables-and-handles.html#destroy" },
  { name: "view", category: "Keyword", desc: "Sub-table column projections with zero-copy safety and compile-time isolation", url: "lang/views.html" },
  { name: "sys", category: "Keyword", desc: "Systems operating over tables or views with automatic column access masks", url: "lang/systems-pipelines.html#systems" },
  { name: "pipeline", category: "Keyword", desc: "Concurrency pipeline with automatic hazard batching and hardware barriers", url: "lang/systems-pipelines.html#pipelines" },
  { name: "Column SIMD Reductions", category: "Language", desc: "Vectorized SoA reductions: .sum(), .min(), .max(), and .any()", url: "lang/simd.html" },
  
  // Memory, Ownership & Concurrency
  { name: "own (Affine Ownership)", category: "Keyword", desc: "Affine single-ownership transfer and move semantics enforcement", url: "lang/ownership-borrowing.html#own" },
  { name: "with / with mut (Borrow Blocks)", category: "Keyword", desc: "Scoped borrowing blocks ensuring aliasing safety and exclusive access", url: "lang/ownership-borrowing.html#with" },
  { name: "from (Lifetime Provenance)", category: "Keyword", desc: "Lifetime tracking tying return slice validity to input buffer parameters", url: "lang/ownership-borrowing.html#from" },
  { name: "bind .. as Scope", category: "Keyword", desc: "General scope protocol for indentation-scoped containers and allocators", url: "lang/scopes-containers.html" },
  { name: "scope", category: "Keyword", desc: "Structured concurrency scope waiting for all spawned child fibers", url: "lang/concurrency.html#scope" },
  { name: "spawn", category: "Keyword", desc: "Dispatches a function to the runtime worker thread pool", url: "lang/concurrency.html#spawn" },
  { name: "parallel", category: "Keyword", desc: "Dual concurrent task dispatch executed simultaneously across threads", url: "lang/concurrency.html#parallel" },
  { name: "par loop", category: "Keyword", desc: "Work-stealing parallel loop dividing iterations across worker threads", url: "lang/concurrency.html#par-loop" },
  
  // Metaprogramming & Diagnostics
  { name: "Compile-Time Reflection", category: "Language", desc: "Intrinsics: type_name, size_of, align_of, field_offset, variant_count", url: "lang/reflection.html" },
  { name: "fields_of (Loop Unrolling)", category: "Keyword", desc: "Machine-code compile-time loop unrolling over struct fields", url: "lang/reflection.html#fields-of" },
  { name: "profile", category: "Keyword", desc: "Hardware cycle timing blocks, Chrome trace export, and flamegraph dumps", url: "lang/profiling.html" },
  
  // Standard Library
  { name: "std::core", category: "Module", desc: "Core builtins: print, panic, len, math intrinsics, and region allocation", url: "std/core.html" },
  { name: "Window (std::window)", category: "Struct", desc: "Native window handle with framebuffer presentation and event loop", url: "std/window.html#window" },
  { name: "window_create (std::window)", category: "Function", desc: "Creates a new native OS window with given width, height, and title", url: "std/window.html#window_create" },
  { name: "clear (std::window)", category: "Function", desc: "Fills the window framebuffer with an ARGB 32-bit color", url: "std/window.html#clear" },
  { name: "fill_rect (std::window)", category: "Function", desc: "Draws a filled rectangle on the window framebuffer", url: "std/window.html#fill_rect" },
  { name: "poll_events (std::window)", category: "Function", desc: "Pumps native OS events and updates keyboard/mouse state", url: "std/window.html#poll_events" },
  { name: "is_key_pressed (std::window)", category: "Function", desc: "Returns true if a key transitioned from released to pressed this frame", url: "std/window.html#is_key_pressed" },
  { name: "std::ui (NeoUI)", category: "Module", desc: "High-performance immediate/retained UI container tree and controls", url: "std/ui.html" }
];
