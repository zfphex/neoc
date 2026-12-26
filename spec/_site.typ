// Neolang Language Specification — Multi-Page HTML Bundle Entrypoint
// Build with: typst compile --root . _site.typ public --format bundle --features bundle,html

#let css = read("_spec.css")

#let chapters = (
  (slug: "01_introduction", href: "index.html", num: "01", title: "Introduction"),
  (slug: "02_lexical_structure", href: "02_lexical_structure.html", num: "02", title: "Lexical Structure"),
  (slug: "03_types", href: "03_types.html", num: "03", title: "Type System"),
  (slug: "04_items_and_modules", href: "04_items_and_modules.html", num: "04", title: "Items, Functions & Attributes"),
  (slug: "05_expressions_and_statements", href: "05_expressions_and_statements.html", num: "05", title: "Expressions & Statements"),
  (slug: "06_memory_and_ownership", href: "06_memory_and_ownership.html", num: "06", title: "Memory & Ownership"),
  (slug: "07_tables_views_systems", href: "07_tables_views_systems.html", num: "07", title: "Tables, Views & SIMD Loops"),
  (slug: "08_concurrency_and_parallelism", href: "08_concurrency_and_parallelism.html", num: "08", title: "Concurrency & Parallelism"),
  (slug: "09_reflection_profiling_ffi", href: "09_reflection_profiling_ffi.html", num: "09", title: "Reflection, Profiling & Tooling"),
  (slug: "10_gpu_programming", href: "10_gpu_programming.html", num: "10", title: "Native GPU Programming (v2)"),
  (slug: "11_ui", href: "11_ui.html", num: "11", title: "User Interface (v2)"),
  (slug: "12_ffi_com_objc", href: "12_ffi_com_objc.html", num: "12", title: "Native Interop: FFI, COM & ObjC (v2)"),
)

#let theme-init-js = "
(function() {
  var saved = localStorage.getItem('neolang-theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
})();
"

#let theme-toggle-js = "
(function() {
  var btn = document.getElementById('theme-toggle');
  if (!btn) return;
  function sync() {
    var t = document.documentElement.getAttribute('data-theme') || 'light';
    btn.textContent = t === 'dark' ? '☀ Light' : '☾ Dark';
  }
  sync();
  btn.addEventListener('click', function() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('neolang-theme', next);
    sync();
  });
})();
"

#let page-shell(page-title, active-slug, prev-ch, next-ch, body) = {
  show math.equation.where(block: false): it => html.span(class: "math-inline", html.frame(it))
  show math.equation.where(block: true): it => html.div(class: "math-block", html.frame(it))

  html.html(lang: "en", {
    html.head({
      html.meta(charset: "utf-8")
      html.meta(name: "viewport", content: "width=device-width, initial-scale=1.0")
      html.title(page-title + " — Neolang Specification")
      html.script(theme-init-js)
      html.style(css)
    })

    html.body({
      html.nav(class: "sidebar", {
        html.div(class: "sidebar-header", {
          html.div({
            html.a(class: "sidebar-brand", href: "index.html", "Neolang Spec")
            html.div(class: "sidebar-meta", "v1.0 · Reference")
          })
          html.button(id: "theme-toggle", class: "theme-toggle", type: "button", "☾ Dark")
        })
        html.ul(class: "nav-list", {
          for ch in chapters {
            html.li({
              let cls = if active-slug == ch.slug { "active" } else { "" }
              html.a(href: ch.href, class: cls, {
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
              html.a(href: prev-ch.href, "← " + prev-ch.num + ". " + prev-ch.title)
            } else {
              html.span("")
            }
            if next-ch != none {
              html.a(href: next-ch.href, next-ch.num + ". " + next-ch.title + " →")
            }
          })
        }
      })
      html.script(theme-toggle-js)
    })
  })
}

// One HTML page per chapter (Chapter 01 is index.html)
#for (i, ch) in chapters.enumerate() {
  let prev-ch = if i > 0 { chapters.at(i - 1) } else { none }
  let next-ch = if i + 1 < chapters.len() { chapters.at(i + 1) } else { none }

  document(ch.href, title: ch.title + " — Neolang Specification")[
    #page-shell(ch.title, ch.slug, prev-ch, next-ch)[
      #include (ch.slug + ".typ")
    ]
  ]
}
