#import "template.typ": *

#show: spec-doc.with(
  title: "The Neolang Language Specification",
  subtitle: "Formal Syntax, Semantics, and Data-Oriented Execution Model",
  version: "0.1-draft",
  date: "November 2026",
)

#include "01_introduction.typ"
#include "02_lexical_structure.typ"
#include "03_types.typ"
#include "04_items_and_modules.typ"
#include "05_expressions_and_statements.typ"
#include "06_memory_and_ownership.typ"
#include "07_tables_views_systems.typ"
#include "08_concurrency_and_parallelism.typ"
#include "09_reflection_profiling_ffi.typ"
#include "10_gpu_programming.typ"
#include "11_ui.typ"
#include "12_ffi_com_objc.typ"
