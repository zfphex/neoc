use super::json::escape_json;
use super::state::{format_sem_type, token_at_position, ServerState};
use crate::sema::{PassMode, SemType};
use crate::token::TokenKind;

pub fn get_hover(state: &mut ServerState, uri: &str, line: u32, col: u32) -> Option<String> {
    let analysis = state.analyze(uri)?;
    let offset = super::state::file_and_offset_for_position(analysis, uri, line, col)?;
    let (tok_idx, kind, _span, text) = token_at_position(analysis, uri, line, col)?;

    let mut markdown = String::new();

    if kind == TokenKind::Ident {
        let ident = text;
        let prev_tok = if tok_idx > 0 { Some(analysis.tokens.get(tok_idx - 1)) } else { None };
        let next_tok = if tok_idx + 1 < analysis.tokens.len() { Some(analysis.tokens.get(tok_idx + 1)) } else { None };

        let prev_is_fn = prev_tok.map(|t| t.kind()) == Some(TokenKind::Fn);
        let prev_is_struct = prev_tok.map(|t| t.kind()) == Some(TokenKind::Struct);
        let prev_is_dot = prev_tok.map(|t| t.kind()) == Some(TokenKind::Dot);
        let next_is_paren = next_tok.map(|t| t.kind()) == Some(TokenKind::LParen);
        let next_is_colon = next_tok.map(|t| t.kind()) == Some(TokenKind::Colon);

        // 1. Set builder method: e.g. .x(30.0) or .width(350.0)
        if prev_is_dot {
            if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
                markdown.push_str("```neolang\n");
                markdown.push_str(&format!("(set parameter) {}.{}: {}\n", target.fn_name, target.param_name, target.ty_str));
                markdown.push_str("```\n");
            }
        }

        // 2. Function declaration or function call: ident(...)
        if markdown.is_empty() && (prev_is_fn || next_is_paren) {
            for f in &analysis.sema.functions {
                if f.name == ident {
                    let params_str: Vec<String> = f.params.iter().map(|p| {
                        let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
                        let ty_str = format_sem_type(&analysis.sema, p.1);
                        match p.2 {
                            PassMode::BorrowMut => format!("mut {}: {}", name, ty_str),
                            PassMode::Own => format!("own {}: {}", name, ty_str),
                            PassMode::Borrow => format!("{}: {}", name, ty_str),
                        }
                    }).collect();
                    let ret_str = if f.ret_type != SemType::Void {
                        format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
                    } else {
                        String::new()
                    };
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("fn {}({}){}\n", f.name, params_str.join(", "), ret_str));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 2. Struct declaration or constructor call: Foo(...)
        if markdown.is_empty() && (prev_is_struct || next_is_paren) {
            for s in &analysis.sema.structs {
                if s.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("struct {}:\n", s.name));
                    for field in &s.fields {
                        markdown.push_str(&format!("    {}: {}\n", field.name, format_sem_type(&analysis.sema, field.ty)));
                    }
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 3. Member access: obj.field or set builder call: .x(...)
        if markdown.is_empty() && prev_is_dot {
            if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
                markdown.push_str("```neolang\n");
                markdown.push_str(&format!("(set parameter) {}.{}: {}\n", target.fn_name, target.param_name, target.ty_str));
                markdown.push_str("```\n");
            } else {
                let mut found_field = false;
                if tok_idx >= 2 && analysis.tokens.get(tok_idx - 1).kind() == TokenKind::Dot {
                    let obj_tok = analysis.tokens.get(tok_idx - 2);
                    if obj_tok.kind() == TokenKind::Ident {
                        let obj_name = &analysis.combined_src[obj_tok.start() as usize..obj_tok.start() as usize + obj_tok.len() as usize];
                        if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, obj_tok.start()) {
                            if let Some(item) = scope_items.iter().find(|it| it.name == obj_name) {
                                for s in &analysis.sema.structs {
                                    if s.name == item.ty_str {
                                        for field in &s.fields {
                                            if field.name.as_ref() == ident {
                                                markdown.push_str("```neolang\n");
                                                markdown.push_str(&format!("(field) {}.{}: {}\n", s.name, field.name, format_sem_type(&analysis.sema, field.ty)));
                                                markdown.push_str("```\n");
                                                found_field = true;
                                                break;
                                            }
                                        }
                                        if found_field { break; }
                                    }
                                }
                                if !found_field {
                                    for t in &analysis.sema.tables {
                                        if t.name == item.ty_str {
                                            for col in &t.columns {
                                                if col.name == ident {
                                                    markdown.push_str("```neolang\n");
                                                    markdown.push_str(&format!("(column) {}.{}: {}\n", t.name, col.name, format_sem_type(&analysis.sema, col.ty)));
                                                    markdown.push_str("```\n");
                                                    found_field = true;
                                                    break;
                                                }
                                            }
                                            if found_field { break; }
                                        }
                                    }
                                }
                                if !found_field {
                                    for v in &analysis.sema.views {
                                        if v.name == item.ty_str {
                                            for field in &v.fields {
                                                if field.0 == ident {
                                                    markdown.push_str("```neolang\n");
                                                    markdown.push_str(&format!("(view field) {}.{}: {}\n", v.name, field.0, format_sem_type(&analysis.sema, field.1)));
                                                    markdown.push_str("```\n");
                                                    found_field = true;
                                                    break;
                                                }
                                            }
                                            if found_field { break; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !found_field {
                    for s in &analysis.sema.structs {
                        for field in &s.fields {
                            if field.name.as_ref() == ident {
                                markdown.push_str("```neolang\n");
                                markdown.push_str(&format!("(field) {}.{}: {}\n", s.name, field.name, format_sem_type(&analysis.sema, field.ty)));
                                markdown.push_str("```\n");
                                break;
                            }
                        }
                        if !markdown.is_empty() {
                            break;
                        }
                    }
                }
            }
        }

        // 4. Named argument or struct field position: field: val or field: type
        if markdown.is_empty() && next_is_colon && !prev_is_fn {
            // First check if it is a local parameter in a function declaration: fn foo(ident: type)
            if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
                for item in &scope_items {
                    if item.name == ident && item.is_param {
                        markdown.push_str("```neolang\n");
                        let mut_prefix = if item.is_mut { "mut " } else { "" };
                        if !item.ty_str.is_empty() {
                            markdown.push_str(&format!("({}) {}{}: {}\n", item.kind_label, mut_prefix, item.name, item.ty_str));
                        } else {
                            markdown.push_str(&format!("({}) {}{}\n", item.kind_label, mut_prefix, item.name));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                }
            }
            if markdown.is_empty() {
                for s in &analysis.sema.structs {
                    for field in &s.fields {
                        if field.name.as_ref() == ident {
                            markdown.push_str("```neolang\n");
                            markdown.push_str(&format!("(field) {}.{}: {}\n", s.name, field.name, format_sem_type(&analysis.sema, field.ty)));
                            markdown.push_str("```\n");
                            break;
                        }
                    }
                    if !markdown.is_empty() {
                        break;
                    }
                }
            }
        }

        // 5. Check enclosing local scope FIRST (parameters, set parameters, local variables)
        if markdown.is_empty() {
            if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
                for item in &scope_items {
                    if item.name == ident {
                        markdown.push_str("```neolang\n");
                        let mut_prefix = if item.is_mut { "mut " } else { "" };
                        if !item.ty_str.is_empty() {
                            markdown.push_str(&format!("({}) {}{}: {}\n", item.kind_label, mut_prefix, item.name, item.ty_str));
                        } else {
                            markdown.push_str(&format!("({}) {}{}\n", item.kind_label, mut_prefix, item.name));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                }
            }
        }

        // 6. Global Function fallback
        if markdown.is_empty() {
            for f in &analysis.sema.functions {
                if f.name == ident {
                    let params_str: Vec<String> = f.params.iter().map(|p| {
                        let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
                        let ty_str = format_sem_type(&analysis.sema, p.1);
                        match p.2 {
                            PassMode::BorrowMut => format!("mut {}: {}", name, ty_str),
                            PassMode::Own => format!("own {}: {}", name, ty_str),
                            PassMode::Borrow => format!("{}: {}", name, ty_str),
                        }
                    }).collect();
                    let ret_str = if f.ret_type != SemType::Void {
                        format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
                    } else {
                        String::new()
                    };
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("fn {}({}){}\n", f.name, params_str.join(", "), ret_str));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 7. Struct fallback
        if markdown.is_empty() {
            for s in &analysis.sema.structs {
                if s.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("struct {}:\n", s.name));
                    for field in &s.fields {
                        markdown.push_str(&format!("    {}: {}\n", field.name, format_sem_type(&analysis.sema, field.ty)));
                    }
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 8. Enum, Flags, or Variants
        if markdown.is_empty() {
            for e in &analysis.sema.enums {
                if e.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("enum {}:\n", e.name));
                    for v in &e.variants {
                        if !v.payload_types.is_empty() {
                            let payloads: Vec<String> = v.payload_types.iter().map(|p| format_sem_type(&analysis.sema, *p)).collect();
                            markdown.push_str(&format!("    {}({})\n", v.name, payloads.join(", ")));
                        } else {
                            markdown.push_str(&format!("    {}\n", v.name));
                        }
                    }
                    markdown.push_str("```\n");
                    break;
                }
                for v in &e.variants {
                    if v.name == ident {
                        markdown.push_str("```neolang\n");
                        if !v.payload_types.is_empty() {
                            let payloads: Vec<String> = v.payload_types.iter().map(|p| format_sem_type(&analysis.sema, *p)).collect();
                            markdown.push_str(&format!("(variant) {}.{}({})\n", e.name, v.name, payloads.join(", ")));
                        } else {
                            markdown.push_str(&format!("(variant) {}.{}\n", e.name, v.name));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                }
                if !markdown.is_empty() {
                    break;
                }
            }
            if markdown.is_empty() {
                for f in &analysis.sema.flags {
                    if f.name == ident {
                        markdown.push_str("```neolang\n");
                        markdown.push_str(&format!("flags {}:\n", f.name));
                        for v in &f.variants {
                            markdown.push_str(&format!("    {} = {}\n", v.name, v.value));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                    for v in &f.variants {
                        if v.name == ident {
                            markdown.push_str("```neolang\n");
                            markdown.push_str(&format!("(flag) {}.{} = {}\n", f.name, v.name, v.value));
                            markdown.push_str("```\n");
                            break;
                        }
                    }
                    if !markdown.is_empty() {
                        break;
                    }
                }
            }
        }

        // 9. Table
        if markdown.is_empty() {
            for t in &analysis.sema.tables {
                if t.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("table {}\n", t.name));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 10. Set parameter fallback
        if markdown.is_empty() {
            for f in &analysis.sema.functions {
                if let Some(sp) = f.set_params.iter().find(|p| p.name == ident) {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("(set parameter) {}.{}: {}\n", f.name, sp.name, format_sem_type(&analysis.sema, sp.ty)));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 11. Built-in intrinsics
        if markdown.is_empty() {
            match ident {
                "alloc_slice" => markdown.push_str("```neolang\nfn alloc_slice(T: type, count: usize) -> [T]\n```\nAllocates a contiguous slice of `count` elements of type `T` on the heap or region."),
                "alloc_bytes" => markdown.push_str("```neolang\nfn alloc_bytes(size: usize) -> [u8]\n```\nAllocates a raw byte buffer of `size` bytes."),
                "print" => markdown.push_str("```neolang\nfn print(args: ...) -> void\n```\nPrints values or formatted template to standard output, followed by a newline."),
                "write" => markdown.push_str("```neolang\nfn write(args: ...) -> void\n```\nPrints values or formatted template to standard output without a trailing newline."),
                "debug" => markdown.push_str("```neolang\nfn debug<T>(val: T) -> T\n```\nPrints value to standard error with source location diagnostics and returns the value."),
                "assert" => markdown.push_str("```neolang\nfn assert(condition: bool) -> void\n```\nAsserts condition is true; panics otherwise."),
                "assert_eq" => markdown.push_str("```neolang\nfn assert_eq(a: any, b: any) -> void\n```\nAsserts two values are equal; panics with debug information otherwise."),
                "len" => markdown.push_str("```neolang\nfn len(container: any) -> i32\n```\nReturns element count of slice, table, string, or collection."),
                "sqrt" => markdown.push_str("```neolang\nfn sqrt(x: f32 | f64) -> f32 | f64\n```\nReturns square root of a floating-point number."),
                "sin" => markdown.push_str("```neolang\nfn sin(x: f32 | f64) -> f32 | f64\n```\nReturns the sine of an angle (in radians)."),
                "cos" => markdown.push_str("```neolang\nfn cos(x: f32 | f64) -> f32 | f64\n```\nReturns the cosine of an angle (in radians)."),
                "tan" => markdown.push_str("```neolang\nfn tan(x: f32 | f64) -> f32 | f64\n```\nReturns the tangent of an angle (in radians)."),
                "asin" => markdown.push_str("```neolang\nfn asin(x: f32 | f64) -> f32 | f64\n```\nReturns the arc sine of a number in radians [-π/2, π/2]."),
                "acos" => markdown.push_str("```neolang\nfn acos(x: f32 | f64) -> f32 | f64\n```\nReturns the arc cosine of a number in radians [0, π]."),
                "atan" => markdown.push_str("```neolang\nfn atan(x: f32 | f64) -> f32 | f64\n```\nReturns the arc tangent of a number in radians [-π/2, π/2]."),
                "atan2" => markdown.push_str("```neolang\nfn atan2(y: T, x: T) -> T\n```\nReturns the four-quadrant arc tangent of y and x in radians [-π, π]."),
                "sincos" => markdown.push_str("```neolang\nfn sincos(x: f32 | f64) -> (f32 | f64, f32 | f64)\n```\nComputes sine and cosine simultaneously with shared range reduction."),
                "min" => markdown.push_str("```neolang\nfn min(a: T, b: T) -> T\n```\nReturns minimum of two values."),
                "max" => markdown.push_str("```neolang\nfn max(a: T, b: T) -> T\n```\nReturns maximum of two values."),
                "abs" => markdown.push_str("```neolang\nfn abs(x: T) -> T\n```\nReturns absolute value of a number."),
                "clamp" => markdown.push_str("```neolang\nfn clamp(val: T, min: T, max: T) -> T\n```\nClamps value between min and max bounds."),
                "str_len" => markdown.push_str("```neolang\nfn str_len(s: str) -> i64\n```\nReturns byte length of a string."),
                "str_byte" => markdown.push_str("```neolang\nfn str_byte(s: str, idx: i64) -> u8\n```\nReturns byte at index `idx` in string."),

                // Profiling & Timers
                "clock_cycles" => markdown.push_str("```neolang\nfn clock_cycles() -> i64\n```\nReturns current CPU cycle counter using high-precision hardware registers (`rdtsc` on x86_64, `cntvct_el0` on AArch64). Ideal for sub-nanosecond micro-benchmarks."),
                "clock_nanos" => markdown.push_str("```neolang\nfn clock_nanos() -> i64\n```\nReturns monotonic elapsed system time in nanoseconds."),
                "clock_frequency" => markdown.push_str("```neolang\nfn clock_frequency() -> i64\n```\nReturns system hardware timer / CPU frequency in Hertz (cycles per second)."),
                "timer_overhead" => markdown.push_str("```neolang\nfn timer_overhead() -> i64\n```\nReturns calibrated probe measurement overhead in timer ticks."),
                "profile_start" => markdown.push_str("```neolang\nfn profile_start() -> void\n```\nStarts or resets a programmatic performance profiling session."),
                "profile_stop" => markdown.push_str("```neolang\nfn profile_stop() -> void\n```\nStops the active profiling session and processes collected span events into a report."),
                "profile_dump_summary" => markdown.push_str("```neolang\nfn profile_dump_summary() -> void\n```\nDumps a formatted ASCII summary table of all recorded profile spans to stdout."),
                "profile_dump_chrome_trace" => markdown.push_str("```neolang\nfn profile_dump_chrome_trace(path: str) -> void\n```\nExports profiling session events as Google Chrome Trace Event format JSON (viewable at chrome://tracing or https://ui.perfetto.dev)."),
                "profile_dump_flamegraph" => markdown.push_str("```neolang\nfn profile_dump_flamegraph(path: str) -> void\n```\nExports profiling session events as an interactive SVG flamegraph visualization."),
                "profile_is_active" => markdown.push_str("```neolang\nfn profile_is_active() -> i32\n```\nReturns 1 if a profiling session is currently active and recording, 0 otherwise."),
                "profile_enter" => markdown.push_str("```neolang\nfn profile_enter(name: str) -> void\n```\nManually enters a named profiling span."),
                "profile_exit" => markdown.push_str("```neolang\nfn profile_exit() -> void\n```\nManually exits the current profiling span."),

                // Compile-Time Reflection
                "type_name" => markdown.push_str("```neolang\nfn type_name(target: type | any) -> str\n```\nEvaluates to the string name of a type or instance's schema at compile time.\nMethod syntax: `val.type_name()`"),
                "type_id" => markdown.push_str("```neolang\nfn type_id(target: type | any) -> i32\n```\nReturns unique 32-bit type identifier used for runtime reflection and schema lookups.\nMethod syntax: `val.type_id()`"),
                "size_of" => markdown.push_str("```neolang\nfn size_of(target: type | any) -> i32\n```\nEvaluates to total byte size of a type or instance at compile time.\nMethod syntax: `val.size_of()`"),
                "align_of" => markdown.push_str("```neolang\nfn align_of(target: type | any) -> i32\n```\nEvaluates to byte alignment requirement of a type or instance at compile time.\nMethod syntax: `val.align_of()`"),
                "field_count" => markdown.push_str("```neolang\nfn field_count(target: type | any) -> i32\n```\nEvaluates to number of fields in a struct type or instance at compile time.\nMethod syntax: `val.field_count()`"),
                "field_name" => markdown.push_str("```neolang\nfn field_name(target: type, index: i32) -> str\n```\nEvaluates to string name of struct field at given 0-based index at compile time."),
                "field_offset" => markdown.push_str("```neolang\nfn field_offset(target: type, index: i32) -> i32\n```\nEvaluates to byte offset of struct field at given 0-based index at compile time."),
                "field_type" => markdown.push_str("```neolang\nfn field_type(target: type, index: i32) -> i32\n```\nEvaluates to type ID of struct field at given 0-based index at compile time."),
                "fields_of" => markdown.push_str("```neolang\nfn fields_of(target: any) -> Iterable<Field>\n```\nIterates over all fields of a struct type or instance with native machine-code unrolling (providing `.name`, `.value`, `.offset`).\nMethod syntax: `loop f in val.fields_of():`"),
                "variant_count" => markdown.push_str("```neolang\nfn variant_count(target: enum | flags) -> i32\n```\nEvaluates to number of variants in enum or flags type at compile time."),
                "variant_name" => markdown.push_str("```neolang\nfn variant_name(target: enum | flags, index: i32) -> str\n```\nEvaluates to string name of enum or flags variant at given 0-based index at compile time."),
                "variant_value" => markdown.push_str("```neolang\nfn variant_value(target: enum | flags, index: i32) -> i64\n```\nEvaluates to numeric discriminant or bitmask value of variant at given 0-based index at compile time."),
                "column_count" => markdown.push_str("```neolang\nfn column_count(target: table) -> i32\n```\nEvaluates to number of columns in SoA table at compile time."),
                "column_name" => markdown.push_str("```neolang\nfn column_name(target: table, index: i32) -> str\n```\nEvaluates to string name of table column at given 0-based index at compile time."),
                "column_size" => markdown.push_str("```neolang\nfn column_size(target: table, index: i32) -> i32\n```\nEvaluates to element byte size of table column at given 0-based index at compile time."),

                // Dynamic Runtime Reflection (NEOREFL2)
                "reflect_get" => markdown.push_str("```neolang\nfn reflect_get(target: any, type_id: i32, field_idx: i32) -> i64\n```\nDynamically reads 64-bit field value from struct or buffer at `field_idx` using runtime type metadata."),
                "reflect_set" => markdown.push_str("```neolang\nfn reflect_set(target: any, type_id: i32, field_idx: i32, val: i64) -> void\n```\nDynamically writes 64-bit value to struct or buffer field at `field_idx` using runtime type metadata."),
                "reflect_print" => markdown.push_str("```neolang\nfn reflect_print(target: any, type_id: i32) -> void\n```\nGeneric runtime pretty-printer that inspects NEOREFL2 binary descriptors and prints type and field values to stdout."),
                "reflect_field_ptr" => markdown.push_str("```neolang\nfn reflect_field_ptr(target: any, type_id: i32, field_idx: i32) -> i64\n```\nReturns raw memory address pointer to struct field at `field_idx`."),
                _ => {}
            }
        }

        if markdown.is_empty() {
            if let Some(&cid) = analysis.sema.const_map.get(ident) {
                let cdef = &analysis.sema.constants[cid as usize];
                markdown.push_str("```neolang\n");
                let val_str = match &cdef.val {
                    crate::sema::ConstValue::Int(i) => format!("{}", i),
                    crate::sema::ConstValue::Float(f) => format!("{}", f),
                    crate::sema::ConstValue::Bool(b) => format!("{}", b),
                    crate::sema::ConstValue::Str(s) => format!("\"{}\"", s),
                };
                markdown.push_str(&format!("const {}: {} = {}\n", cdef.name, format_sem_type(&analysis.sema, cdef.ty), val_str));
                markdown.push_str("```\n");
            }
        }
    } else {
        // Keyword hover hints
        let kw_doc = match kind {
            TokenKind::Fn => Some("`fn` declares a function with typed parameters and optional return type (`-> T`)."),
            TokenKind::Const => Some("`const` declares a compile-time constant with zero runtime overhead."),
            TokenKind::Struct => Some("`struct` declares a product type with named fields."),
            TokenKind::Enum => Some("`enum` declares a sum type with distinct variants."),
            TokenKind::Table => Some("`table` declares a Struct-of-Arrays (SoA) contiguous memory container."),
            TokenKind::View => Some("`view` declares a slice or subview into an existing table or buffer."),
            TokenKind::Match => Some("`match` pattern-matches on values, enum variants, or flags."),
            TokenKind::Parallel => Some("`parallel` executes statements in a work-stealing threadpool."),
            TokenKind::Spawn => Some("`spawn` dispatches a fiber or task concurrently."),
            TokenKind::Borrow => Some("`borrow` blocks take explicit shared or mutable references."),
            TokenKind::Mut => Some("`mut` specifies mutable binding or parameter."),
            TokenKind::With => Some("`with` executes a scoped block with direct or mutable access to a target."),
            TokenKind::Defer => Some("`defer` executes an expression on scope exit in LIFO order."),
            TokenKind::As => Some("`as` performs explicit type casting or defines an alias."),
            TokenKind::Where => Some("`where` adds a conditional guard filter to loops."),
            TokenKind::Reads => Some("`reads` declares read permission requirements."),
            TokenKind::Writes => Some("`writes` declares write permission requirements."),
            TokenKind::Use => Some("`use` imports declarations from another `.neo` module."),
            TokenKind::Profile => Some("`profile \"tag\":` executes a scoped block with sub-nanosecond hardware cycle profiling. Compiles to zero overhead when profiling is disabled."),
            TokenKind::OrReturn => Some("`or_return` propagates Result error (or custom override) with early return and scope cleanups."),
            TokenKind::OrElse => Some("`or_else` unwraps Result on Ok or evaluates fallback expression on Err."),
            _ => None,
        };
        if let Some(doc) = kw_doc {
            markdown.push_str(doc);
        }
    }

    if markdown.is_empty() {
        return None;
    }

    Some(format!(
        r#"{{"contents":{{"kind":"markdown","value":"{}"}}}}"#,
        escape_json(&markdown)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hover_profile_and_reflection() {
        let mut state = ServerState::new();
        let uri = "file:///hover_test.neo";
        let src = r#"struct Point:
    x: f32
    y: f32

fn main() -> i64:
    profile "frame":
        c = clock_cycles()
        name = type_name(Point)
        p = Point(x: 1.0, y: 2.0)
        sz = p.size_of()
        v = reflect_get(p, 0, 0)
    return 0
"#;
        state.set_document(uri, src.to_string());

        // Line 5: `    profile "frame":` (profile is at col 4)
        let h_prof = get_hover(&mut state, uri, 5, 5).expect("must find hover for profile keyword");
        assert!(h_prof.contains("profile \\\"tag\\\":"), "hover must contain profile docs: {}", h_prof);

        // Line 6: `        c = clock_cycles()` (clock_cycles is at col 14)
        let h_clk = get_hover(&mut state, uri, 6, 14).expect("must find hover for clock_cycles");
        assert!(h_clk.contains("clock_cycles"), "hover must contain clock_cycles: {}", h_clk);

        // Line 7: `        name = type_name(Point)` (type_name is at col 16)
        let h_tn = get_hover(&mut state, uri, 7, 16).expect("must find hover for type_name");
        assert!(h_tn.contains("type_name"), "hover must contain type_name: {}", h_tn);

        // Line 9: `        sz = p.size_of()` (size_of is at col 16)
        let h_sz = get_hover(&mut state, uri, 9, 16).expect("must find hover for size_of");
        assert!(h_sz.contains("size_of"), "hover must contain size_of: {}", h_sz);

        // Line 10: `        v = reflect_get(p, 0, 0)` (reflect_get is at col 15)
        let h_rg = get_hover(&mut state, uri, 10, 15).expect("must find hover for reflect_get");
        assert!(h_rg.contains("reflect_get"), "hover must contain reflect_get: {}", h_rg);
    }

    #[test]
    fn test_hover_local_variable_type_hints() {
        let mut state = ServerState::new();
        let uri = "file:///types_test.neo";
        let src = r#"struct Point:
    x: f32
    y: f32

flags WindowFlags:
    Resizable = 1
    Fullscreen = 2

fn compute(count: i32, mut ctx: Point) -> i32:
    val = 42
    rate: f32 = 3.14
    mut pt = Point(x: 1.0, y: 2.0)
    buf = alloc_slice(u8, 64)
    px = pt.x
    loop i in 0..10:
        step = i * 2
    return val
"#;
        state.set_document(uri, src.to_string());

        // Parameter `count`: line 8, col 12
        let h_param = get_hover(&mut state, uri, 8, 12).expect("parameter count hover");
        assert!(h_param.contains("(parameter) count: i32"), "got: {}", h_param);

        // Parameter `mut ctx`: line 8, col 29
        let h_param_mut = get_hover(&mut state, uri, 8, 29).expect("parameter mut ctx hover");
        assert!(h_param_mut.contains("(parameter) mut ctx: Point"), "got: {}", h_param_mut);

        // Inferred local variable `val`: line 9, col 5
        let h_val = get_hover(&mut state, uri, 9, 5).expect("local variable val hover");
        assert!(h_val.contains("(local variable) val: i32"), "got: {}", h_val);

        // Explicit declared variable `rate`: line 10, col 5
        let h_rate = get_hover(&mut state, uri, 10, 5).expect("local variable rate hover");
        assert!(h_rate.contains("(local variable) rate: f32"), "got: {}", h_rate);

        // Mutable struct instance `mut pt`: line 11, col 9
        let h_pt = get_hover(&mut state, uri, 11, 9).expect("local variable pt hover");
        assert!(h_pt.contains("(local variable) mut pt: Point"), "got: {}", h_pt);

        // Slice allocation `buf`: line 12, col 5
        let h_buf = get_hover(&mut state, uri, 12, 5).expect("local variable buf hover");
        assert!(h_buf.contains("(local variable) buf: [u8]"), "got: {}", h_buf);

        // Type-aware member access `pt.x`: line 13, col 12
        let h_px = get_hover(&mut state, uri, 13, 12).expect("member access x hover");
        assert!(h_px.contains("(field) Point.x: f32"), "got: {}", h_px);

        // Loop variable `i`: line 14, col 9
        let h_loop = get_hover(&mut state, uri, 14, 9).expect("loop variable i hover");
        assert!(h_loop.contains("(loop variable) i: i32"), "got: {}", h_loop);

        // Loop body variable `step`: line 15, col 9
        let h_step = get_hover(&mut state, uri, 15, 9).expect("loop body variable step hover");
        assert!(h_step.contains("(local variable) step: i32"), "got: {}", h_step);

        // Flags hover: line 4, col 6
        let h_flags = get_hover(&mut state, uri, 4, 6).expect("flags hover");
        assert!(h_flags.contains("flags WindowFlags:"), "got: {}", h_flags);

        // Flag variant hover: line 5, col 6
        let h_flag_var = get_hover(&mut state, uri, 5, 6).expect("flag variant hover");
        assert!(h_flag_var.contains("(flag) WindowFlags.Resizable = 1"), "got: {}", h_flag_var);
    }

    #[test]
    fn test_hover_shadowing_and_scoping() {
        let mut state = ServerState::new();
        let uri = "file:///scope_test.neo";
        let src = r#"fn test(cond: bool) -> i32:
    x = 10
    if cond:
        x: str = "inner_shadow"
        y = x
    else:
        z = x
    return x
"#;
        state.set_document(uri, src.to_string());

        // Line 1: `    x = 10`: outer x at col 5 -> i32
        let h_outer = get_hover(&mut state, uri, 1, 5).expect("outer x hover");
        assert!(h_outer.contains("(local variable) x: i32"), "got: {}", h_outer);

        // Line 3: `        x: str = "inner_shadow"`: inner x at col 8 -> str
        let h_inner = get_hover(&mut state, uri, 3, 8).expect("inner x hover");
        assert!(h_inner.contains("(local variable) x: str"), "got: {}", h_inner);

        // Line 4: `        y = x`: usage of inner x at col 12 -> str
        let h_inner_use = get_hover(&mut state, uri, 4, 12).expect("inner x usage hover");
        assert!(h_inner_use.contains("(local variable) x: str"), "got: {}", h_inner_use);

        // Line 6: `        z = x`: usage in else branch where inner x is not in scope -> i32
        let h_else_use = get_hover(&mut state, uri, 6, 12).expect("else x usage hover");
        assert!(h_else_use.contains("(local variable) x: i32"), "got: {}", h_else_use);

        // Line 7: `    return x`: usage outside if-else -> i32
        let h_final_use = get_hover(&mut state, uri, 7, 11).expect("final x usage hover");
        assert!(h_final_use.contains("(local variable) x: i32"), "got: {}", h_final_use);
    }

    #[test]
    fn test_hover_generic_result_enum_name() {
        let mut state = ServerState::new();
        let uri = "file:///error.neo";
        let src = r#"enum Error:
    A
    B

fn open_connection() -> Result[f32, Error]:
    if 1 > 2:
        Result.Ok(32.2)
    else:
        Result.Err(Error.A)

fn main():
    result = open_connection()
    debug(result)
"#;
        state.set_document(uri, src.to_string());

        // Line 11: `    result = open_connection()`: hovering over `result` at col 5
        let h_res = get_hover(&mut state, uri, 11, 5).expect("hover on result");
        assert!(
            h_res.contains("(local variable) result: Result[f32, Error]"),
            "expected 'Result[f32, Error]', got: {}",
            h_res
        );

        // Line 12: `    debug(result)`: hovering over `result` at col 11
        let h_res_use = get_hover(&mut state, uri, 12, 11).expect("hover on result usage");
        assert!(
            h_res_use.contains("(local variable) result: Result[f32, Error]"),
            "expected 'Result[f32, Error]', got: {}",
            h_res_use
        );

        // Line 4: `fn open_connection() -> Result[f32, Error]:`: hovering over function name `open_connection` at col 4
        let h_fn = get_hover(&mut state, uri, 4, 4).expect("hover on open_connection fn");
        assert!(
            h_fn.contains("fn open_connection() -> Result[f32, Error]"),
            "expected 'fn open_connection() -> Result[f32, Error]', got: {}",
            h_fn
        );

        // Also verify generic Result with struct payload: Result[Test, Error]
        let uri2 = "file:///error_struct.neo";
        let src2 = r#"struct Test:
    a: f32

enum Error:
    A
    B

fn open_connection() -> Result[Test, Error]:
    if true:
        Result.Ok(Test(a: 32.2))
    else:
        Result.Err(Error.A)

fn main():
    result = open_connection()
"#;
        state.set_document(uri2, src2.to_string());
        let h_res2 = get_hover(&mut state, uri2, 14, 5).expect("hover on result with struct payload");
        assert!(
            h_res2.contains("(local variable) result: Result[Test, Error]"),
            "expected 'Result[Test, Error]', got: {}",
            h_res2
        );
    }
}
