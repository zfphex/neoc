// Neolang Language Specification — Multi-Page HTML Bundle Entrypoint
// Build with: typst compile --root . _site.typ public --format bundle --features bundle,html

#let css = read("_spec.css")

#let chapters = (
  (slug: "01_introduction", num: "01", title: "Introduction", desc: "Design goals, EBNF notation, and 1.5-pass compilation model."),
  (slug: "02_lexical_structure", num: "02", title: "Lexical Structure", desc: "Indentation, comments, identifiers, keywords, literals, operators."),
  (slug: "03_types", num: "03", title: "Type System", desc: "Primitives, structs, @simd vectors, enums, flags, and slices."),
  (slug: "04_items_and_modules", num: "04", title: "Items, Functions & Attributes", desc: "Packages, attributes, UFCS, multi-return, set builders, @drop/@scope_exit."),
  (slug: "05_expressions_and_statements", num: "05", title: "Expressions & Statements", desc: "Bindings, defer, with blocks, loops, match, error propagation."),
  (slug: "06_memory_and_ownership", num: "06", title: "Memory & Ownership", desc: "Affine ownership, lexical borrowing, origin tracking, arenas, handles."),
  (slug: "07_tables_views_systems", num: "07", title: "Tables, Views & Systems", desc: "SoA tables, structural views, SIMD sys kernels, hazard pipelines."),
  (slug: "08_concurrency_and_parallelism", num: "08", title: "Concurrency & Parallelism", desc: "Structured scope/spawn, parallel blocks, and par loop."),
  (slug: "09_reflection_profiling_ffi", num: "09", title: "Reflection, Profiling & FFI", desc: "O(1) reflection, fields_of unrolling, profiling, Rust/C interop."),
  (slug: "10_open_questions", num: "10", title: "Design Decision Log", desc: "Final resolution of all 16 cross-feature design decisions (T1–T16)."),
)

#let page-shell(page-title, active-slug, prev-ch, next-ch, body) = {
  show math.equation.where(block: false): it => html.span(class: "math-inline", html.frame(it))
  show math.equation.where(block: true): it => html.div(class: "math-block", html.frame(it))

  html.html(lang: "en", {
    html.head({
      html.meta(charset: "utf-8")
      html.meta(name: "viewport", content: "width=device-width, initial-scale=1.0")
      html.title(page-title + " — Neolang Specification")
      html.style(css)
    })

    html.body({
      html.nav(class: "sidebar", {
        html.div(class: "sidebar-header", {
          html.a(class: "sidebar-brand", href: "index.html", "Neolang Specification")
          html.div(class: "sidebar-meta", "v0.1-draft · Working Reference")
        })
        html.ul(class: "nav-list", {
          html.li({
            let cls = if active-slug == "index" { "active" } else { "" }
            html.a(href: "index.html", class: cls, {
              html.span(class: "nav-num", "00")
              "Overview"
            })
          })
          for ch in chapters {
            html.li({
              let cls = if active-slug == ch.slug { "active" } else { "" }
              html.a(href: ch.slug + ".html", class: cls, {
                html.span(class: "nav-num", ch.num)
                ch.title
              })
            })
          }
        })
      })

      html.div(class: "content-wrap", {
        html.main(body)

        if prev-ch != none or next-ch != none {
          html.nav(class: "pager", {
            if prev-ch != none {
              html.a(href: prev-ch.slug + ".html", "← " + prev-ch.num + ". " + prev-ch.title)
            } else {
              html.span("")
            }
            if next-ch != none {
              html.a(href: next-ch.slug + ".html", next-ch.num + ". " + next-ch.title + " →")
            }
          })
        }
      })
    })
  })
}

// Landing page: index.html
#document("index.html", title: "The Neolang Language Specification")[
  #page-shell("Overview", "index", none, chapters.first())[
    = The Neolang Language Specification

    #html.div(class: "hero")[
      *Working Draft (v0.1-draft)* — Formal syntax, semantics, memory model, data-oriented
      execution (`table`, `view`, `sys`, `pipeline`), and concurrency specification for
      Neolang. Highlighted *Design Tension* callouts track open cross-feature interactions
      to resolve for *Neolang v1.0*.
    ]

    == Chapters

    #html.div(class: "chapter-grid", {
      for ch in chapters {
        html.a(class: "chapter-card", href: ch.slug + ".html", {
          html.div(class: "chapter-card-num", "CHAPTER " + ch.num)
          html.div(class: "chapter-card-title", ch.title)
          html.div(class: "chapter-card-desc", ch.desc)
        })
      }
    })
  ]
]

// One HTML page per chapter
#for (i, ch) in chapters.enumerate() {
  let prev-ch = if i > 0 { chapters.at(i - 1) } else { none }
  let next-ch = if i + 1 < chapters.len() { chapters.at(i + 1) } else { none }

  document(ch.slug + ".html", title: ch.title + " — Neolang Specification")[
    #page-shell(ch.title, ch.slug, prev-ch, next-ch)[
      #include (ch.slug + ".typ")
    ]
  ]
}
