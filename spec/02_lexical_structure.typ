#import "template.typ": *

= Lexical Structure

== Input Encoding and Line Endings

#rule("lex.encoding")[
  Neolang source files MUST be valid UTF-8. Identifiers and keywords are restricted to
  ASCII; string literals and comments MAY contain arbitrary UTF-8 byte sequences.
]

#rule("lex.newline")[
  Line endings are `\n` (LF), `\r\n` (CRLF), or standalone `\r` (CR). A logical line ends
  at a `NEWLINE` token unless inside unclosed delimiters `( )`, `[ ]`, or `{ }`.
]

== Off-Side Indentation

#syntax[
```
Block :
    ":" NEWLINE ( INDENT Statement+ DEDENT )?
```
]

#rule("lex.indent.stack")[
  The lexer maintains a dynamically sized indentation stack initialized to `[0]`. Leading
  indentation is measured in columns where each space adds 1 column and each horizontal tab
  (`\t`) adds 4 columns. At the start of each non-empty, non-comment logical line (when
  delimiter nesting depth is zero):
  - If the leading column count exceeds the top of the stack, it is pushed and one
    `INDENT` token is emitted.
  - If it equals the top of the stack, no layout token is emitted.
  - If it is less than the top of the stack, values are popped and one `DEDENT` token is
    emitted per popped level. If the resulting column does not match any level on the
    stack, it is a lexical error.
]

#rule("lex.indent.empty-block")[
  Any `:`-introduced block (`fn`, `if`, `else`, `loop`, `with`, `unsafe`, `parallel`,
  `profile`, `or:`, `match` arms, and `struct`) MAY be empty: if `:` is followed by a
  newline, `DEDENT`, or `EOF` with no indented statements underneath (including when only
  blank lines or comments appear), the block parses as an empty block (a no-op yielding
  `void`) with no `pass` placeholder required. Placing a statement inline on the same line
  after `:` remains a syntax error (except for single-line `match` arms).
]

#rule("lex.indent.delimiters")[
  While inside parenthesized `(...)`, bracketed `[...]`, or braced `{...}` expressions
  (`paren_depth > 0`), newlines and leading whitespace are ignored and do not emit
  `NEWLINE`, `INDENT`, or `DEDENT` tokens.
]

#rule("lex.indent.continuation")[
  When a non-empty logical line at delimiter depth zero begins with a single `.` (not
  `..`) at an indentation column greater than or equal to the current block level, and
  the previous logical line did not end with `:`, the preceding `NEWLINE` is suppressed
  and indentation changes are ignored for that line. This allows multi-line method and
  builder chains (including inside `with` and `if` headers) without enclosing
  parentheses:
  ```
  with ui.flow_right()
      .w(FILL)
      .h(32.0):
      ui.text("hello")
  ```
]

#rule("lex.indent.eof")[
  At end-of-file (`EOF`), one `DEDENT` token is emitted for every remaining non-zero
  indentation level on the stack.
]

== Comments

#syntax[
```
LineComment :
    "#" [^\n]*
```
]

#rule("lex.comment")[
  Comments begin with `#` outside a string literal and extend to the end of the line.
  Lines containing only whitespace and a comment do not affect the indentation stack.
]

== Identifiers

#syntax[
```
Identifier :
    [a-zA-Z_] [a-zA-Z0-9_]*
```
]

#rule("lex.ident")[
  An identifier begins with an ASCII letter or underscore `_` followed by zero or more
  ASCII letters, digits, or underscores, and MUST NOT be a reserved keyword, except in the
  following syntactic positions:
  - Immediately following `.` for built-in methods and member access (`.spawn`, `.set`,
    `.from`, `.in`, `.where`, `.profile`, `.match`).
  - Immediately following `@` as an attribute name (any reserved keyword is permitted, e.g. `@with`).
  `static_assert`, `flags`, `view`, `vtable`, and `objc` are contextual keywords
  recognized at top-level column 0 and remain valid as identifiers (such as struct fields,
  parameters, and locals) elsewhere. A lone `_` is tokenized as `Underscore` and serves as
  a wildcard pattern or discarded assignment target.
]

== Keywords

#rule("lex.keywords")[
  The following identifiers are reserved keywords in the current compiler:
]

#table(
  columns: (auto, 1fr),
  inset: 5pt,
  stroke: 0.5pt + luma(210),
  [*Category*], [*Keywords*],
  [Declarations], [`use`, `fn`, `kernel`, `asm`, `const`, `type`, `struct`, `enum`, `extern`],
  [Control Flow], [`if`, `else`, `or`, `is`, `match`, `loop`, `in`, `break`, `continue`, `return`, `defer`, `with`, `unsafe`],
  [Ownership & Views], [`mut`, `own`, `from`, `as`, `set`],
  [Data & Concurrency], [`where`, `simd`, `spawn`, `parallel`, `par`],
  [Diagnostics & Literals], [`profile`, `true`, `false`],
)

#note[
  `parallel:` introduces a structured parallel block, whereas `par loop` introduces a
  data-parallel loop. `ref` and `borrow` are intentionally omitted; borrowing is expressed
  via default parameter mode (`x: T`), `mut`, and lexical `with` blocks.
]

== Literals

#syntax[
```
Literal :
      IntLiteral
    | FloatLiteral
    | StringLiteral
    | CharLiteral
    | ByteLiteral
    | BoolLiteral

IntSuffix :
    "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"

FloatSuffix :
    "f32" | "f64"

IntLiteral :
      [0-9] [0-9_]* (IntSuffix | FloatSuffix)?
    | ("0x" | "0X") [0-9a-fA-F_]* [0-9a-fA-F] [0-9a-fA-F_]* IntSuffix?
    | ("0b" | "0B") [01_]* [01] [01_]* IntSuffix?
    | ("0o" | "0O") [0-7_]* [0-7] [0-7_]* IntSuffix?

FloatLiteral :
    [0-9] [0-9_]* "." [0-9] [0-9_]* ([eE] [+-]? [0-9_]* [0-9] [0-9_]*)? FloatSuffix?

StringLiteral :
      '"' ( EscapeSeq | [^"\\\n] )* '"'
    | 'r' '#'* '"' .* '"' '#'*

EscapeSeq :
      '\n' | '\r' | '\t' | '\0' | '\\' | '\"' | "\'" | '\%'
    | '\x' [0-7] [0-9a-fA-F]
    | '\u{' [0-9a-fA-F]{1,6} '}'

CharLiteral :
    "'" ( EscapeSeq | ([^'\\\n]) ) "'"

ByteEscape :
      '\n' | '\r' | '\t' | '\0' | '\\' | "\'" | '\"'
    | '\x' [0-9a-fA-F] [0-9a-fA-F]

ByteLiteral :
    "b'" ( ByteEscape | ([\x00-\x7F] - ['\\\n]) ) "'"

BoolLiteral :
    "true" | "false"
```
]

#rule("lex.lit.int")[
  Integer literals are parsed up to 128-bit precision (`i128` in the AST) and MAY carry an
  explicit type suffix (`i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, or on decimal
  literals `f32`/`f64`, optionally preceded by `_`, e.g. `0u32`, `1_000_u64`, `0xFF_u32`,
  `0f32`). Non-decimal literals (`0x`, `0b`, `0o`) accept only integer suffixes (in `0x`
  literals, `f`, `3`, and `2` remain hexadecimal digits); a decimal literal with `f32` or
  `f64` lexes as a float literal. A suffixed literal fixes its concrete type directly and
  opts out of numeric inference. Without a suffix, when checked against a concrete numeric
  target type, the literal adopts that type directly (including float targets such as
  `mut x: f32 = 0` or `draw_offset(42)`). Otherwise it introduces a body-local numeric
  inference variable (see `types.prim.infer`) that is constrained by subsequent uses within
  the function body. Unary `-` on an integer literal restricts it to signed integer or
  float types. When unconstrained, an unsuffixed integer literal defaults to `i32` (or
  `i64` if outside `i32` range).
]

#rule("lex.lit.float")[
  Floating-point literals require digits on both sides of the decimal point (so `0..10`
  lexes unambiguously as `IntLiteral` `DotDot` `IntLiteral`) and MAY carry an explicit
  `f32` or `f64` suffix (e.g. `0.0f32`, `1.5_f64`). A suffixed float literal has that
  concrete type directly. Without a suffix, when checked against `f32` or `f64`, the
  literal adopts that type directly. Otherwise it introduces a body-local float inference
  variable (`f32` or `f64`, see `types.prim.infer`) that is constrained by subsequent uses
  within the function body—including local bindings (`mut dp = 0.0; dp += a * b`), binary
  and compound operations, function arguments, `if`/`match`/`select` branches, `@simd`
  scalar broadcasts, and math intrinsics—and defaults to `f64` only when unconstrained.
]

#rule("lex.lit.str")[
  Double-quoted string literals (`"..."`) are single-line UTF-8 strings supporting escape
  sequences `\n`, `\r`, `\t`, `\0`, `\\`, `\"`, `\'`, ASCII hex `\xHH` (`\x00`..`\x7F`),
  and Unicode scalar escapes `\u{H..H}` (1–6 hex digits). The format-template escape `\%`
  is also accepted by the lexer and preserved verbatim in ordinary string values, where
  format builtins (`print`, `format`, etc.) interpret `\%` (or `%%`) as a literal `%`.
  Unknown or malformed escape sequences are compile-time errors. Rust-style raw string
  literals (`r"..."`, `r#"..."#`, `r##"..."##`, etc.) perform no escape processing and may
  span multiple lines.
]

#rule("lex.lit.char")[
  Single-quoted character literals (`'A'`, `'é'`, `'\n'`, `'\x7F'`, `'\u{1F3B5}'`) evaluate
  to a 4-byte Unicode scalar value with concrete type `char`. Character literals support the
  same escape sequences as double-quoted strings (excluding `\%`) and MUST contain exactly
  one valid Unicode scalar value (`0x0000`..`0xD7FF` or `0xE000`..`0x10FFFF`). Empty
  literals, multi-scalar literals, and invalid escapes are compile-time errors.
]

#rule("lex.lit.byte")[
  Byte literals (`b'A'`, `b'0'`, `b'\n'`, `b'\r'`, `b'\t'`, `b'\0'`, `b'\\'`, `b'\''`,
  `b'\"'`, `b'\xHH'`) evaluate to a single byte with concrete type `u8`. Unescaped characters
  MUST be single ASCII bytes (`\x00`..`\x7F`), while `b'\xHH'` accepts any byte value
  (`\x00`..`\xFF`). Empty literals and non-ASCII or multi-byte unescaped characters inside
  byte quotes are compile-time errors.
]

== Operators and Punctuation

#table(
  columns: (auto, 1fr),
  inset: 5pt,
  stroke: 0.5pt + luma(210),
  [*Category*], [*Tokens*],
  [Arithmetic], [`+`, `-`, `*`, `/`, `%`, `+%`, `-%`, `*%`, `+|`, `-|`, `*|`],
  [Bitwise], [`&`, `|`, `^`, `~`, `<<`, `>>`],
  [Logical], [`&&`, `||`, `!`],
  [Comparison], [`==`, `!=`, `<`, `<=`, `>`, `>=`],
  [Assignment], [`=`, `+=`, `-=`, `*=`, `/=`, `%=`, `+=%`, `-=%`, `*=%`, `+=|`, `-=|`, `*=|`, `&=`, `|=`, `^=`, `<<=`, `>>=`],
  [Delimiters & Structural], [`(`, `)`, `[`, `]`, `{`, `}`, `:`, `,`, `.`, `..`, `->`, `?`, `@`, `_`],
)
