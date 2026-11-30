#set page(width: auto, height: auto, margin: 2pt)
// #import "@preview/fig-plucker:0.1.0": fig-plucker, fig
#import "plot.typ": *
// #import "figure3-circuit-like.typ": circuit-like-counterexamples
#import "@preview/fletcher:0.5.8" as fletcher: diagram as f-diagram, node as f-node, edge as f-edge
#import fletcher.shapes: diamond, rect,house, hexagon
#import "@preview/quill:0.7.2": *
#import "@preview/quill:0.7.2" as quill: tequila as tq

#let r = 0.4
#let scale = 150%
#let text_size = 18pt
#let phase_size = text_size
#let small_phase_size = text_size*4/5
#let figure-font-size = text_size
#let figure-single-width = 16.5cm
#let figure-double-width = 30cm
#let figure-inline-width = auto
#let figure-frame-inset = 6pt
#set text(size: figure-font-size)
#let figure-frame(body, kind: "single", align-mode: center, width: auto) = {
  let frame-width = if width == auto {
    if kind == "inline" {
      figure-inline-width
    } else if kind == "double" {
      figure-double-width
    } else {
      figure-single-width
    }
  } else {
    width
  }

  block(
    width: frame-width,
    inset: figure-frame-inset,
    fill: none,
    stroke: none,
  )[
    #align(align-mode)[
      #body
    ]
  ]
}

// Spiders
#figure-frame[
  #figure(align(center+bottom)[
    #stack(
    dir: ltr,
    spacing: 0.55cm,
    
    let h = 1.5,
    [
      #set text(size: 14pt)
      #z-spider(r,h,phase:$alpha$,text_size: phase_size, show-label: true)
    ],
    [
      #set text(size: 14pt)
      #x-spider(r,h,phase:$alpha$,text_size: phase_size, show-label: true)
    ],
    )
  ])
]

#pagebreak()
// Common states and gates represented by ZX-diagram.
#figure-frame[
  #figure(align(center)[
    

    #set math.mat(delim: "[")
    #show table.cell.where(y: 0): strong
    #table(
      columns: (auto, auto, auto),
      align: (x, y) => (if x == 0 { center } else { center }) + horizon,
      inset: (x: 0.8em, y: 1em),
      stroke: none,
      table.hline(y: 0, stroke: 1.2pt),
      table.hline(y: 1, stroke: 0.6pt),
      
      [Standard formulation], [Circuit representation], [ZX-calculus representation],
      
      text(size:text_size,$mat(1; 0)$), $ket(0)$, graph-0(r),
      text(size:text_size,$mat(1; 1)$), $ket(+)$, graph-p(r),
      text(size:text_size,$mat(1,0; 0,-1)$), gate-z(scale), graph-z(r,text_size: phase_size),
      text(size:text_size,$mat(1,0; 0,"i")$), gate-s(scale), graph-s(r,text_size: phase_size),
      text(size:text_size,$mat(1,0; 0,"e"^("i"pi/4))$), gate-t(scale), graph-t(r,text_size: phase_size),
      text(size:text_size,$mat(1,1;1, -1)$), gate-h(scale), graph-h(r,text_size: phase_size),
      text(size:text_size,$mat(1,,,;,1,,;,,,1;,,-1,)$), gate-cx(scale), graph-cx(r,text_size: phase_size),
      text(size:text_size,$mat(1,,,;,1,,;,,1,;,,,-1)$), gate-cz(scale), graph-cz(r,text_size: phase_size),
      
      table.hline(y: 9, stroke: 1.2pt),
    )
  ])
]

#pagebreak()
// Hadamard gate
#figure-frame(kind: "inline")[
  #figure(align(center+bottom)[
    #cetz.canvas({
    import cetz.draw: *
    node(3,r,(0,0),name:"a")
    on-layer(-1, {
      line((-3*r,0),"a")
      line((3*r,0),"a")})
    })
  ])
]

#pagebreak()
#figure-frame[
  #figure(align(center+horizon)[
    #stack(
    dir: ltr,
    spacing: 0.3cm,

    cetz.canvas({
    import cetz.draw: *
    node(3,r,(0,0),name: "a0")
    on-layer(-1, {
      line("a0",(-1,0))
      line("a0",(1,0))
    })
    }),  
    text( $<=>$ ),
    split-h-after1(r,text_size: small_phase_size),  
    text( $<=>$ ),

    split-h-after2(r,text_size: small_phase_size)
    )])
]

#pagebreak()
#figure-frame[
  #circuit-like-counterexamples(r: r)
]


#pagebreak()
// readout from circuit-like to quantum circuit
#figure-frame[
  #figure(align(center+horizon)[
    #stack(
    dir: ltr,
    spacing: 0.3cm,

    read-before(r),
    text( $<=>$ ),
    read-alter(scale)

    )])
]


#pagebreak()
#let tint(c) = (stroke: c, fill: rgb(..c.components().slice(0,3), 5%), inset: 8pt)
#figure-frame()[
#f-diagram(
  node-stroke: 1pt,
  
  f-node((0.2,-1),align(center)[Initial \ circuit], shape: rect),
  f-edge("d,r","-|>", [Translate], label-pos: 0.15, label-side: left),

  f-node((1,0), figure(typical-graph()), shape: rect),
  f-node((2,-1), figure(neural_network_opt()), shape: rect, name: "action"),
  f-edge((2,-1),(1,-1),(1,0),"-|>", [Transform], label-pos: 0.2, label-side: right),
  f-node((2,1), figure(neural_network_ext()), shape: rect, name: "extract"),
  f-edge((2,1),(1,1),(1,0),"-|>", [Transform], label-pos: 0.2, label-side: right),
  f-edge( (2,1),(2.6,1),(2.6,0),"-|>", [Read],label-pos: 0.85,label-side: left),
  f-node((2.6,0), align(center)[Final \ circuit],  shape: rect),

  f-edge((1,0),(1.9,0),(1.99,-0.1),"-",[Observe],label-pos: 0.2),
  f-edge((2,-0.1),(2,-1),"O-|>",label-pos: 0.25, label-side: right),
  f-edge((2,0.1),(2,1),"O-|>",label-pos: 0.25, label-side: right),
)
]

#pagebreak()
#figure-frame[
#align(center)[
    #model-architecture()
  ]
]

#pagebreak()
// node actions
#figure-frame[
#figure(align(center)[
  #set math.mat(delim: "[")
  #show table.cell.where(y: 0): strong
  #table(
    columns: (auto, auto, auto),
    align: center + horizon,
    inset: (x: 0.8em, y: 0.35em),
    stroke: none,
    table.hline(y: 0, stroke: 1.2pt),
    table.hline(y: 1, stroke: 0.6pt),
    
    [Action name], [Original], [Transformed],

    `select_node`, node-two-arity(r), node-two-arity(r,selected: true),
    table.cell(rowspan: 2)[`remove_node`], node-two-arity(r), edge(), node-two-arity(r,edge_type: "sh"), edge(type: "h"),
    table.cell(rowspan: 2)[`remove_hadamard`], node-two-arity(r,node_type: 3), edge(type:"h"),node-two-arity(r,node_type: 3, edge_type: "sh"), edge(type:"s"),
    `color_change`, change-color-before(r, text_size: phase_size), color-change-after(r, text_size: phase_size),
    `pi_commute`, pi-commute-before(r, text_size: phase_size), pi-commute-after(r, text_size: phase_size),
    `copy`, copy-before(r, text_size: phase_size), copy-after(r, text_size: phase_size),
    table.cell(rowspan: 2)[`split_hadamard`], table.cell(rowspan: 2)[#node-two-arity(r,node_type: 3)], split-h-after1(r, text_size: small_phase_size),split-h-after2(r, text_size: small_phase_size),
    `unfuse`, unfuse-before(r, text_size: phase_size), unfuse-after(r, text_size: phase_size),
    `fuse_to_hadamard`, fuse-to-hadamard-before(r, text_size: small_phase_size), fuse_to_hadamard-after(r, text_size: small_phase_size),
    `change_s_color`, change_s_color_before(r, text_size: small_phase_size), change_s_color_after(r, text_size: small_phase_size),

  )
])
]

#pagebreak()
#figure-frame[
#figure(align(center)[
  #set math.mat(delim: "[")
  #show table.cell.where(y: 0): strong
  #table(
    columns: (auto, auto, auto),
    align: center + horizon,
    inset: (x: 0.8em, y: 0.35em),
    stroke: none,
    table.hline(y: 0, stroke: 1.2pt),
    table.hline(y: 1, stroke: 0.6pt),
    
    [Action name], [Original], [Transformed],

    `fuse_nodes`, fuse-before(r,text_size: phase_size), fuse-after(r,text_size: phase_size),
    `convert_edge_H2simp`, edge(type: "h"), node-two-arity(r, node_type: 3),
    `add_node`, edge(), node-two-arity(r),
    `bialgebra`,biag-before(r), biag-after(r),
    `lcomp`, lcomp-before(r,text_size: phase_size), lcomp-after(r,text_size: phase_size)


  )
])
]

#pagebreak()
#figure-frame[
#pivot(r)
]
#pagebreak()
#figure-frame[
#figure-frame[
#lcomp3(r)
]
]

#pagebreak()
#figure-frame[
#figure-frame[
#pivot-legs(r)
]
]


// #pagebreak()
#figure-frame[
#figure-frame[
#pivot-final(r)
]
]

