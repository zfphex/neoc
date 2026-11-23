// Neolang Language Specification — Dual Paged (PDF) + HTML Template
// Styled after the Rust Reference: clear grammar boxes, clickable normative
// rule IDs, and callouts for open design tensions.

#let accent = rgb("#2b4c7e")
#let accent-light = rgb("#eef3fa")
#let syntax-bg = rgb("#f6f7f9")
#let syntax-border = rgb("#c8d1dc")
#let warn-bg = rgb("#fff8e6")
#let warn-border = rgb("#d99b26")
#let note-bg = rgb("#f3f4f6")
#let note-border = rgb("#6b7280")
#let code-bg = rgb("#f4f5f7")

#let spec-doc(
  title: "The Neolang Language Specification",
  subtitle: "Draft Reference & Formalization",
  version: "0.1-draft",
  date: "November 2026",
  body,
) = {
  set document(title: title)
  set page(
    paper: "a4",
    margin: (top: 2.2cm, bottom: 2.2cm, left: 2.2cm, right: 2.2cm),
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 8.5pt, fill: luma(110))
        grid(
          columns: (1fr, 1fr),
          align(left)[#title],
          align(right)[Version #version],
        )
        v(-0.4em)
        line(length: 100%, stroke: 0.4pt + luma(210))
      }
    },
    footer: context {
      if counter(page).get().first() > 1 {
        set text(size: 8.5pt, fill: luma(110))
        align(center)[#counter(page).display("1 / 1", both: true)]
      }
    },
  )

  set text(
    font: ("Charter", "Georgia", "New Computer Modern"),
    size: 10.5pt,
    fill: luma(25),
  )
  set par(justify: true, leading: 0.62em)
  set heading(numbering: "1.1.")

  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    v(0.4em)
    block(below: 0.8em)[
      #text(size: 18pt, weight: "bold", fill: accent)[#it]
      #v(-0.4em)
      #line(length: 100%, stroke: 1.2pt + accent)
    ]
  }

  show heading.where(level: 2): it => {
    v(0.9em)
    block(below: 0.45em, sticky: true)[
      #text(size: 13pt, weight: "bold", fill: luma(20))[#it]
    ]
  }

  show heading.where(level: 3): it => {
    v(0.6em)
    block(below: 0.35em, sticky: true)[
      #text(size: 11pt, weight: "bold", fill: luma(45))[#it]
    ]
  }

  show raw.where(block: true): it => {
    block(
      width: 100%,
      fill: code-bg,
      stroke: 0.5pt + luma(215),
      radius: 3pt,
      inset: (x: 10pt, y: 8pt),
      breakable: true,
    )[
      #set text(font: ("JetBrains Mono", "Menlo", "DejaVu Sans Mono"), size: 8.8pt)
      #set par(justify: false, leading: 0.52em)
      #it
    ]
  }

  show raw.where(block: false): it => {
    box(
      fill: code-bg,
      inset: (x: 3pt, y: 1pt),
      outset: (y: 1pt),
      radius: 2pt,
    )[
      #set text(font: ("JetBrains Mono", "Menlo", "DejaVu Sans Mono"), size: 9pt)
      #it
    ]
  }

  // Title Page
  v(2.5cm)
  align(left)[
    #text(size: 10pt, weight: "bold", fill: accent, tracking: 1.2pt)[LANGUAGE SPECIFICATION]
    #v(0.4em)
    #text(size: 28pt, weight: "bold", fill: luma(15))[#title]
    #v(0.3em)
    #text(size: 13pt, fill: luma(90))[#subtitle]
    #v(1.2em)
    #line(length: 40%, stroke: 2pt + accent)
    #v(1.2em)
    #text(size: 10pt, fill: luma(70))[
      *Version:* #version \
      *Date:* #date \
      *Status:* Working Draft — Formalizing features & resolving cross-feature interactions
    ]
  ]
  v(2cm)
  block(
    width: 100%,
    fill: accent-light,
    stroke: (left: 3pt + accent),
    inset: 12pt,
    radius: (right: 3pt),
  )[
    *About this document.* This specification defines the syntax, type system, memory model,
    data-oriented primitives (`table`, `view`, `sys`, `pipeline`), and concurrency semantics
    of Neolang. Highlighted *Design Tension* callouts mark places where features currently
    overlap or conflict and require a final design decision.
  ]

  pagebreak()
  outline(title: "Table of Contents", depth: 3, indent: 1.2em)

  body
}

// Formal grammar / EBNF box (Rust Reference style)
#let syntax(title: "Syntax", body) = context {
  if target() == "html" {
    html.div(class: "syntax-box", {
      html.div(class: "syntax-title", upper(title))
      body
    })
  } else {
    block(
      width: 100%,
      fill: syntax-bg,
      stroke: (left: 3pt + accent, rest: 0.5pt + syntax-border),
      radius: (right: 3pt),
      inset: (x: 10pt, y: 8pt),
      breakable: true,
    )[
      #text(size: 8.5pt, weight: "bold", fill: accent, tracking: 0.6pt)[#upper(title)]
      #v(0.25em)
      #set text(font: ("JetBrains Mono", "Menlo", "DejaVu Sans Mono"), size: 8.6pt)
      #set par(justify: false, leading: 0.52em)
      #body
    ]
  }
}

// Normative rule paragraph (renders as clean full-width prose; keeps silent HTML anchor)
#let rule(id, body) = context {
  if target() == "html" {
    html.div(class: "rule", id: "r-" + id, body)
  } else {
    block(above: 0.55em, below: 0.55em, breakable: true)[#body]
  }
}

// Informative note
#let note(body) = context {
  if target() == "html" {
    html.div(class: "note-box", {
      html.strong("Note: ")
      body
    })
  } else {
    block(
      width: 100%,
      fill: note-bg,
      stroke: (left: 2.5pt + note-border),
      inset: (x: 10pt, y: 7pt),
      radius: (right: 2pt),
      breakable: true,
    )[
      #text(size: 9pt, weight: "bold", fill: luma(60))[Note: ]
      #text(size: 9.5pt)[#body]
    ]
  }
}

// Open design tension / interaction to resolve
#let tension(id, title, body) = context {
  if target() == "html" {
    let anchor = "tension-" + lower(id)
    html.div(class: "tension-box", id: anchor, {
      html.div(class: "tension-title", {
        html.a(href: "#" + anchor, "Design Tension " + id + " — " + title)
      })
      html.div(class: "tension-body", body)
    })
  } else {
    block(
      width: 100%,
      fill: warn-bg,
      stroke: (left: 3pt + warn-border, rest: 0.5pt + rgb("#edd19a")),
      inset: (x: 10pt, y: 8pt),
      radius: (right: 3pt),
      breakable: true,
    )[
      #text(size: 9pt, weight: "bold", fill: rgb("#8a5a00"))[Design Tension #id — #title]
      #v(0.2em)
      #text(size: 9.5pt)[#body]
    ]
  }
}

// Feature status pill
#let status(label) = context {
  if target() == "html" {
    let cls = if label == "Core v1" {
      "status-pill status-core"
    } else if label == "Needs Cleanup" {
      "status-pill status-cleanup"
    } else {
      "status-pill status-deferred"
    }
    html.span(class: cls, label)
  } else {
    let (bg, fg) = if label == "Core v1" {
      (rgb("#e6f4ea"), rgb("#137333"))
    } else if label == "Needs Cleanup" {
      (rgb("#fef3c7"), rgb("#92400e"))
    } else {
      (rgb("#ede9fe"), rgb("#5b21b6"))
    }
    h(0.5em)
    box(
      fill: bg,
      inset: (x: 5pt, y: 1.5pt),
      radius: 3pt,
      baseline: 15%,
    )[#text(size: 7.5pt, weight: "bold", fill: fg)[#label]]
  }
}
