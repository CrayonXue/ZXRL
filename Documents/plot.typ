#import "@preview/cetz:0.4.2"
#import "@preview/cetz:0.4.2": canvas, decorations, draw
#import "@preview/quill:0.7.2": *
#import "@preview/quill:0.7.2" as quill: tequila as tq
#import "@preview/physica:0.9.7": ket, bra
#import "@preview/fletcher:0.5.8" as fletcher: diagram as f-diagram, node as f-node, edge as f-edge
#import fletcher.shapes: diamond, rect,house, hexagon

#let my_add((x1,y1),(x2,y2))={
  (x1+x2, y1+y2)
}
#let node(type,r,loc,name:none,phase:none, text_size:12pt)={
  import cetz.draw: *
      let w = r/10
      let color1 = rgb(204,255,204)
      let color2 = rgb(255,136,136)
      let color3 = rgb(255,255,0)
      let color0 = rgb("#7e7f81")

      if phase == none { r = r*2/3}
      if type == 0 {circle(loc,radius: r, fill: color0, stroke: black, name: name)}
      if type == 1 {circle(loc,radius: r, fill: color1, stroke: black, name: name)}
      if type == 2 {circle(loc,radius: r, fill: color2, stroke: black, name: name)}
      if type == 3 {
        let loc = my_add(loc, (-r,-r))
        rect(loc, my_add(loc,(2*r, 2*r)), fill: color3, stroke: black, name: name)} 
      
      if phase != none {
        content(loc, text(text_size)[$phase$])
      } 
}

#let typical-circuit() = {
  quantum-circuit(
      ..tq.build(
      tq.h(0),
      tq.z(1),
      tq.x(2),
      tq.t(3),
      tq.cx(0, 1),
      tq.cz(3, 2),
      tq.cx(0, 2),
      tq.h(3),
      tq.cz(1, 3),
      tq.h(0),
    )
  )
}
#typical-circuit()

#let typical-circuit-hard() = {
  quantum-circuit(
      ..tq.build(
      tq.h(0),
      tq.z(1),
      tq.x(2),
      tq.t(3),
      tq.cx(0, 1),
      tq.h(1),
      tq.cz(0,1),
      tq.cz(3, 2),
      tq.h(0),
      tq.cx(0, 2),
      tq.h(3),
      tq.h(3),
      tq.t(3),
      tq.cz(1, 3),
    )
  )
}


#let typical-circuit-simp() = {
  quantum-circuit(
      ..tq.build(
      tq.z(1),
      tq.x(2),
      tq.h(1),
      tq.cz(3, 2),
      tq.cx(0, 2),
      tq.cz(1, 3),
    )
  )
}
#typical-circuit-hard()
#typical-circuit-simp()

#let gate-rx(scale)={
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.rx($alpha$,0),
    )
  )
}
#let scale = 100%
#gate-rx(scale)

#let gate-rz(scale)={
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.rz($alpha$,0),
    )
  )
}

#let gate-z(scale)={
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.z(0),
    )
  )
}
#let gate-s(scale)={
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.s(0),
    )
  )
}

#let gate-t(scale)= {
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.t(0),
    )
  )
}

#let gate-h(scale)= {
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.h(0),
    )
  )
}

#let gate-cx(scale)= {
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.cx(0,1),
    )
  )
}

#let gate-cz(scale)= {
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.cz(0,1),
    )
  )
}

#gate-rx(scale)
#gate-rz(scale)
#gate-z(scale)
#gate-s(scale)
#gate-t(scale)
#gate-h(scale)
#gate-cx(scale)
#gate-cz(scale)

#let uncover(r) = {
let h = -3*r
align(center)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a")
    node(1,r,(1.5,0),name: "b")
    node(1,r,(0,h),name: "c")
    node(1,r,(1.5,h),name: "d")
    node(1,r,(2,0.5*h),name: "e")

    on-layer(-1, {
    // line((-1,0),"a",mark:(end:">"))
    line((-1,0),"a")
    line("a","b", stroke: (paint: blue, dash: "dashed"))
    line("b",(2.5,0))
    line("c",(-1,h))
    line("c","d", stroke: (paint: blue, dash: "dashed"))
    line("d",(2.5,h))
    line("e","d", stroke: (paint: blue, dash: "dashed"))
    line("b","c", stroke: (paint: blue, dash: "dashed"))
    })
  })
 )]
}



#let acycle(r, show_arrow:false) = {
let h = -3*r
align(center)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a")
    node(1,r,(1.5,0),name: "b")
    node(1,r,(0,h),name: "c")
    node(1,r,(1.5,h),name: "d")

    if show_arrow {
      mark((-0.5, 0), 0deg, symbol: "straight",length: 0.3em)
      mark((0.75, 0), 0deg, symbol: "straight",length: 0.3em, stroke: blue)
      mark((2, 0), 0deg, symbol: "straight",length: 0.3em)

      mark((-0.5, h), 0deg, symbol: "straight",length: 0.3em)
      mark((0.75, h), 0deg, symbol: "straight",length: 0.3em, stroke: blue)
      mark((2, h), 0deg, symbol: "straight",length: 0.3em)
    }


    on-layer(-1, {
    // line((-1,0),"a",mark:(end:">"))
    line((-1,0),"a")
    line("a","b", stroke: (paint: blue, dash: "dashed"))
    line("b",(2.5,0))
    line("c",(-1,h))
    line("c","d", stroke: (paint: blue, dash: "dashed"))
    line("d",(2.5,h))
    line("a","d", stroke: (paint: blue, dash: "dashed"))
    line("b","c", stroke: (paint: blue, dash: "dashed"))
    })
  })
 )]
}
#let r = 0.4
#uncover(r)
#acycle(r, show_arrow: true)

#let read-before(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      node(1,r,(-r,-2*r),name:"b")
      node(1,r,(r,-2*r),name:"c")

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
        line("b",(-3*r,-2*r))
        line("c",(3*r,-2*r))
        line("a","b", stroke: (paint: blue, dash: "dashed"))
        line("a","c", stroke: (paint: blue, dash: "dashed"))
        line("b","c", stroke: (paint: blue, dash: "dashed"))
      })
    })
}

#let read-alter(scale)= {
  quantum-circuit(
    scale: scale,
      ..tq.build(
      tq.cz(0,1),
      tq.h(1),
      tq.cz(0,1),
    )
  )
}
#read-before(r)  
#read-alter(scale)

#let tint(c) = (stroke: c, fill: rgb(..c.components().slice(0,3), 5%), inset: 8pt)
#let blob(pos, label, tint: white, ..args) = f-node(
	pos, align(center, label),
	fill: tint.lighten(60%),
	stroke: 1pt + tint.darken(20%),
	corner-radius: 5pt,
	..args,
)
#let model-architecture() = {
  f-diagram(
    spacing: 8pt,
    cell-size: (8mm, 5mm),
    edge-stroke: 1pt,
    edge-corner-radius: 5pt,
    mark-scale: 70%,
    // blob((0,5), [Observation $x$], shape: house.with(angle: 30deg),width: auto, tint: red),
    f-edge((0,5),(0,2.5),"-|>", [Observation $x$], label-pos: -0.2, label-side:center, label-fill: none),
    blob((0,2.5), [Graph Encoder \ (GINE)], tint: blue),
    f-edge((0,2.5), "l,uuuu,r", "-|>"),
    blob((0,0.2), [Transformer], tint: orange),
    f-edge((0,2.2), "uu", "-|>"),
    f-edge((0,0.2), (0,-1.5), "-|>"),
    blob((0,-1.5), [Weighted Sum], tint: yellow, shape: hexagon),
    f-edge((0,-1.5), "r,ddddd,r,u", "-|>"),
    blob((2,2.5), [Global Pool], tint: gray),
    f-edge("-|>"),
    blob((2,0.5), [GRU / Transformer], tint: purple),
    f-edge((2.5,0.5), "d,r,u,l", "--|>", label: [$h_(t-1)$], label-side: left,label-pos: 0.16),
    f-edge("-|>"),
    blob((2,-1), [Softmax], tint: gray),
    f-edge((2,-1), (2,-2.55)),
    f-edge((2,-2.55), (1.55,-2.55), (1.55,-3.0), "-|>"),
    f-edge((2,-2.55), (2.45,-2.55), (2.45,-3.0), "-|>"),
    f-node((1.55,-3.55), [Policy $pi_theta (x)$], stroke: none, fill: none, inset: 0pt),
    f-node((2.45,-3.55), [Value $V_theta (x)$], stroke: none, fill: none, inset: 0pt),
    f-node((-1.15,-3), [Agent], stroke: none, fill: none, inset: 0pt),
    f-node(enclose: ((-1.5,-2), (3.5,4)),  ..tint(green),snap: false)
  )
}

#model-architecture()

typical-graph()
#let typical-graph(r:0.3,h:0.7) = {
  cetz.canvas({
      import cetz.draw: *
      node(3,r,(0,0),name: "a1")
      node(1,r,(h,0), name: "a2")
      node(1,r,(2*h,0), name: "a3")
      node(3,r,(3*h,0), name: "a4")

      node(1,r,(0,-h), name: "b1", phase: $pi$)
      node(2,r,(h, -h), name: "b2")
      node(1,r,(3*h, -h), name: "b3")

      node(2,r,(0,-2*h), name: "c1", phase: $pi$)
      node(1,r,(h, -2*h), name: "c2")
      node(2,r,(2*h, -2*h), name: "c3")

      node(1,r,(0,-3*h), name: "d1", phase: $pi/4$)
      node(1,r,(h, -3*h), name: "d2")
      node(3,r,(2*h, -3*h), name: "d3")
      node(1,r,(3*h, -3*h), name: "d4")

      on-layer(-1, {
        line((-h,0),"a1")
        line("a1","a2")
        line("a2","a3")
        line("a3","a4")
        line("a4",(4*h,0))

        line((-h,-h),"b1")
        line("b1","b2")
        line("b2","b3")
        line("b3",(4*h,-h))

        line((-h,-2*h),"c1")
        line("c1","c2")
        line("c2","c3")
        line("c3",(4*h,-2*h))

        line((-h,-3*h),"d1")
        line("d1","d2")
        line("d2","d3")
        line("d3","d4")
        line("d4",(4*h,-3*h))

        line("a2", "b2")
        line("a3", "c3")
        line("c2","d2", stroke: (paint: blue, dash: "dashed"))
        line("b3","d4", stroke: (paint: blue, dash: "dashed"))
      })

    })
}
#typical-graph()

#let graph-rx(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(2,r,(0,0),name:"a",phase:$alpha$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
      })
    })
}
#let graph-rz(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$alpha$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
      })
    })
}
#let graph-0(r) = {
    cetz.canvas({
      import cetz.draw: *
      node(2,r,(0,0),name:"a")
      on-layer(-1, {
        line((3*r,0),"a")
      })
    })
}

#let graph-p(r)={
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      on-layer(-1, {
        line((3*r,0),"a")
      })
    })
}

#let graph-ghz(r)={
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      on-layer(-1, {
        line((3*r,0),"a")
        bezier("a",(3*r,2*r),(0,2*r))
        bezier("a",(3*r,-2*r),(0,-2*r))
      })
    })
}
#let graph-z(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$pi$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
      })
    })
}

#let graph-s(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$pi/2$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
      })
    })
}

#let graph-t(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$pi/4$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
      })
    })
}

#let graph-s2(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(2,r,(0,0),name:"a",phase:$pi/2$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a", stroke: (paint: blue, dash: "dashed"))
        line((3*r,0),"a", stroke: (paint: blue, dash: "dashed"))
      })
    })
}

#let graph-h(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(3,r,(0,0),name:"a")
      content((-3.5*r,-r),text(text_size)[(])
      content((3.5*r,-r),text(text_size)[)])
      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
        line((-3*r,-1*r),(3*r,-1*r),stroke: (paint: blue, dash: "dashed"))
      })
    })
}

#let graph-cx(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      node(2,r,(0,-3*r),name:"b")

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
        line("a","b")
        line((-3*r,-3*r),"b")
        line((3*r,-3*r),"b")
      })
    })
}

#let graph-cz(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      node(1,r,(0,-3*r),name:"b")

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
        line("a","b", stroke: (paint: blue, dash: "dashed"))
        line((-3*r,-3*r),"b")
        line((3*r,-3*r),"b")
      })
    })
}

#let graph-hcxh(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a")
      node(2,r,(0,-3*r),name:"b")

      on-layer(-1, {
        line((-3*r,0),"a")
        line((3*r,0),"a")
        line("a","b")
        line((-3*r,-3*r),"b", stroke: (paint: blue, dash: "dashed"))
        line((3*r,-3*r),"b", stroke: (paint: blue, dash: "dashed"))
      })
    })
}

#let graph-hxch(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(2,r,(0,0),name:"a")
      node(1,r,(0,-3*r),name:"b")

      on-layer(-1, {
        line((-3*r,0),"a", stroke: (paint: blue, dash: "dashed"))
        line((3*r,0),"a", stroke: (paint: blue, dash: "dashed"))
        line("a","b")
        line((-3*r,-3*r),"b")
        line((3*r,-3*r),"b")
      })
    })
}

#let graph-tt(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$pi/4$, text_size: text_size)
      node(1,r,(3*r,0),name:"b",phase:$pi/4$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line("a","b")
        line((6*r,0),"b")
      })
    })
}
#let graph-tt2(r,text_size: 18pt) = {
    cetz.canvas({
      import cetz.draw: *
      node(1,r,(0,0),name:"a",phase:$pi/4$, text_size: text_size)
      node(2,r,(3*r,0),name:"b",phase:$pi/4$, text_size: text_size)

      on-layer(-1, {
        line((-3*r,0),"a")
        line("a","b", stroke: (paint: blue, dash: "dashed"))
        line((6*r,0),"b", stroke: (paint: blue, dash: "dashed"))
      })
    })
}
#graph-rx(r)  
#graph-rz(r)
#graph-0(r)
#graph-p(r)
#graph-ghz(r)
#graph-z(r)
#graph-s(r)
#graph-t(r)
#graph-h(r)
#graph-cx(r)
#graph-cz(r)
#graph-hcxh(r)
#graph-hxch(r)
#graph-tt(r)
#let neural_network_opt()={
  let r = 0.3
  let h = 0.7
  cetz.canvas({
      import cetz.draw: *
      node(0,r,(0,0),name: "a1")
      node(0,r,(0,-h), name: "a2")
      node(0,r,(0,-2*h), name: "a3")

      node(0,r,(h,0.2*h),name: "b1")
      node(0,r,(h,-h), name: "b2")
      node(0,r,(h,-2.2*h), name: "b3")

      node(0,r,(2*h,0),name: "c1")
      node(0,r,(2*h,-h), name: "c2")
      node(0,r,(2*h,-2*h), name: "c3")

      content((0, h), $"Agent" dot "Optimizer"$)
      on-layer(-1, {
        line((-h,0),"a1")
        line((-h,-h),"a2")
        line((-h,-2*h),"a3")
        line("c1",(3*h,0))
        line("c2",(3*h,-h))
        line("c3",(3*h,-2*h))
        line("a1", "b1")
        line("a1", "b2")
        line("a1", "b3")
        line("a2", "b1")
        line("a2", "b2")
        line("a2", "b3")
        line("a3", "b1")
        line("a3", "b2")
        line("a3", "b3")
        line("b1", "c1")
        line("b1", "c2")
        line("b1", "c3")
        line("b2", "c1")
        line("b2", "c2")
        line("b2", "c3")
        line("b3", "c1")
        line("b3", "c2")
        line("b3", "c3")

      })

  })
}
#let neural_network_ext()={
  let r = 0.3
  let h = 0.7
  cetz.canvas({
      import cetz.draw: *
      node(0,r,(0,0),name: "a1")
      node(0,r,(0,-h), name: "a2")
      node(0,r,(0,-2*h), name: "a3")

      node(0,r,(h,0.2*h),name: "b1")
      node(0,r,(h,-h), name: "b2")
      node(0,r,(h,-2.2*h), name: "b3")

      node(0,r,(2*h,0),name: "c1")
      node(0,r,(2*h,-h), name: "c2")
      node(0,r,(2*h,-2*h), name: "c3")

      content((0, 1*h), $"Agent" dot "Extractor"$)
      on-layer(-1, {
        line((-h,0),"a1")
        line((-h,-h),"a2")
        line((-h,-2*h),"a3")
        line("c1",(3*h,0))
        line("c2",(3*h,-h))
        line("c3",(3*h,-2*h))
        line("a1", "b1")
        line("a1", "b2")
        line("a1", "b3")
        line("a2", "b1")
        line("a2", "b2")
        line("a2", "b3")
        line("a3", "b1")
        line("a3", "b2")
        line("a3", "b3")
        line("b1", "c1")
        line("b1", "c2")
        line("b1", "c3")
        line("b2", "c1")
        line("b2", "c2")
        line("b2", "c3")
        line("b3", "c1")
        line("b3", "c2")
        line("b3", "c3")

      })

  })
}
#neural_network_opt()

#let z-spider(r,h, phase:none,text_size:18pt, show-label: false) = {
  let r = r
  let h = h
  let end_h = 1.5*h
  let brace_h = 1.6*h
    cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a",phase:phase, text_size: text_size)
    content((-h, 0), $dots.v $)
    content((h, 0), $dots.v$)

    on-layer(-1, {
    bezier((-end_h,h),"a",(-h,h),(0,0.8*h))
    bezier((-end_h,0.5*h),"a",(0,0.5*h))
    bezier((-end_h,-h),"a",(-h,-h),(0,-0.8*h))
    bezier((end_h,h),"a",(h,h),(0,0.8*h))
    bezier((end_h,0.5*h),"a",(0,0.5*h))
    bezier((end_h,-h),"a",(h,-h),(0,-0.8*h))
    })
    if show-label {
      decorations.flat-brace((-brace_h,-h),(-brace_h,h))
      decorations.flat-brace((brace_h,h),(brace_h,-h))
      content((-brace_h - 0.5*h,0), text(text_size)[m])
      content((brace_h + 0.5*h,0), text(text_size)[n])
      content((0,-1.5*h), 
      $underbrace(ket(00 dots.c 0), n) underbrace(bra(00 dots.c 0),m)
      +"e"^("i"alpha) underbrace(ket(11 dots.c 1), n) underbrace(bra(11 dots.c 1),m)$)
      content((0,-2.2*h),text(text_size)[Z-spider])
    }
  })
}

#let x-spider(r,h, phase:none,text_size:18pt, show-label: false) = {
  let r = r
  let h = h
  let end_h = 1.5*h
  let brace_h = 1.6*h
    cetz.canvas({
    import cetz.draw: *
    node(2,r,(0,0),name: "a",phase:phase, text_size: text_size)
    content((-h, 0), $dots.v$)
    content((h, 0), $dots.v$)
    decorations.flat-brace((-brace_h,-h),(-brace_h,h))
    decorations.flat-brace((brace_h,h),(brace_h,-h))
    content((-brace_h - 0.5*h,0), text(text_size)[m])
    content((brace_h + 0.5*h,0), text(text_size)[n])
    on-layer(-1, {
    bezier((-1.5*h,h),"a",(-h,h),(0,0.8*h))
    bezier((-1.5*h,0.5*h),"a",(0,0.5*h))
    bezier((-1.5*h,-h),"a",(-h,-h),(0,-0.8*h))
    bezier((1.5*h,h),"a",(h,h),(0,0.8*h))
    bezier((1.5*h,0.5*h),"a",(0,0.5*h))
    bezier((1.5*h,-h),"a",(h,-h),(0,-0.8*h))
    })
    if show-label {
    content((0,-1.5*h), 
      $underbrace(ket(+ dots.c +), n) underbrace(bra(+ dots.c +),m)
      +"e"^("i"alpha) underbrace(ket(- dots.c -), n) underbrace(bra(- dots.c -),m)$) 
      content((0,-2.2*h),text(text_size)[X-spider])
      }
  })
}
#let h=0.9
#z-spider(r,h)
#x-spider(r,h)

#let edge(type:"s") = {
    cetz.canvas({
    import cetz.draw: *
    if type == "s" {
      line((-1,0),(1,0))
    } else if type == "h" {
      line((-1,0),(1,0), stroke: (paint: blue, dash: "dashed"))
    } 
    })
}


#let node-two-arity(r,node_type:1, edge_type:"ss",selected: false) = {
  cetz.canvas({
    import cetz.draw: *
    if selected {
      circle((0,0),radius: r/2, fill: rgb(204,255,204), stroke: (paint: black, dash: "densely-dashed"), name: "a")
    } else {
      node(node_type,r,(0,0),name: "a")
    }
    

    on-layer(-1, {
      if edge_type == "ss" {
        line("a",(-1,0))
        line("a",(1,0))
      } else if edge_type == "sh" {
        line("a",(-1,0))
        line("a",(1,0), stroke: (paint: blue, dash: "dashed"))
      } else if edge_type == "hs" {
        line("a",(-1,0), stroke: (paint: blue, dash: "dashed"))
        line("a",(1,0)) 
      } else if edge_type == "hh" {
        line("a",(-1,0), stroke: (paint: blue, dash: "dashed"))
        line("a",(1,0), stroke: (paint: blue, dash: "dashed"))
      }

    })
  })
}
#edge()
#node-two-arity(r)
#let fuse-before(r,text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a",phase:$alpha$, text_size: text_size)
    node(1,r,(1.2*h,-1*h),name: "b",phase:$beta$, text_size: text_size)
    content((-0.6*h, 0), $dots.v$)
    content((0.6*h, 0.5*h), $dots.v$)
    content((0.7*h, -1.3*h), $dots.v$)
    content((2*h, -1*h), $dots.v$)
    on-layer(-1, {
    bezier((-1.2*h,h),"a",(-0.6*h,h),(0,0.8*h))
    bezier((-1.2*h,0.5*h),"a",(0,0.5*h))
    bezier((-1.2*h,-h),"a",(-h,-h),(0,-0.8*h))
    bezier((1.2*h,h),"a",(h,h),(0,0.8*h))
    bezier((1.2*h,0.5*h),"a",(h,0))

    bezier("b", (0,-2*h), (0.6*h,-2*h))
    bezier("b", (0,-1.5*h), (0.6*h,-0.8*h))
    bezier("b",(2.4*h,0),(1.8*h,0))
    bezier("b",(2.4*h,-0.5*h),(1.8*h,-0.5*h))
    bezier("b",(2.4*h,-2*h),(1.8*h,-2*h))

    line("a","b",stroke: (thickness: 2pt))
    })
    })
}

#let fuse-after(r,text_size: 18pt) = {
    let h = 3*r
    z-spider(r,h, phase:$alpha+beta$, text_size: text_size)
}
#fuse-before(r)
#fuse-after(r)

#let copy-before(r, text_size: 18pt) = {
  let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$alpha$, text_size: text_size)
      node(2,r,(-1.2*h,0),name: "b",phase:$k pi$, text_size: text_size)

      content((1, 0), $dots.v$)
      on-layer(-1, {
        line("a","b")
        bezier((1.5*h,1*h),"a",(1*h,1*h),(0,0.8*h))
        bezier((1.5*h,0.5*h),"a",(0,0.5*h),stroke: (paint: blue, dash: "dashed"))
        bezier((1.5*h,-1*h),"a",(1*h,-1*h),(0,-0.8*h),stroke: (paint: blue, dash: "dashed"))
        })
      })
}

#let copy-after(r, text_size: 18pt) = {
  let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(2,r,(0,1.2*h),name: "a",phase:$k pi$, text_size: text_size)
      node(2,r,(0,0.5*h),name: "b",phase:$k pi$, text_size: text_size)
      node(2,r,(0,-1*h),name: "c",phase:$k pi$, text_size: text_size)

      content((1, 0), $dots.v$)
      on-layer(-1, {
        line("a",(1.5*h,1.2*h))
        line("b",(1.5*h,0.5*h), stroke: (paint: blue, dash: "dashed"))
        line("c",(1.5*h,-1*h), stroke: (paint: blue, dash: "dashed"))
        })
      })
}
#copy-before(r)
#copy-after(r)

#let change-color-before(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$alpha$,text_size: text_size)
      content((-h, 0), $dots.v$)
      content((h, 0), $dots.v$)
      on-layer(-1, {
      bezier((-1.5*h,1*h),"a",(-1*h,1*h),(0,0.8*h))
      bezier((-1.5*h,0.5*h),"a",(0,0.5*h))
      bezier((-1.5*h,-1*h),"a",(-1*h,-1*h),(0,-0.8*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,1*h),"a",(1*h,1*h),(0,0.8*h))
      bezier((1.5*h,0.5*h),"a",(0,0.5*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,-1*h),"a",(1*h,-1*h),(0,-0.8*h),stroke: (paint: blue, dash: "dashed"))
      })
      })
}

#let color-change-after(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(2,r,(0,0),name: "a",phase:$alpha$,text_size: text_size)
      content((-h, 0), $dots.v$)
      content((h, 0), $dots.v$)
      on-layer(-1, {
      bezier((-1.5*h,1*h),"a",(-1*h,1*h),(0,0.8*h),stroke: (paint: blue, dash: "dashed"))
      bezier((-1.5*h,0.5*h),"a",(0,0.5*h),stroke: (paint: blue, dash: "dashed"))
      bezier((-1.5*h,-1*h),"a",(-1*h,-1*h),(0,-0.8*h))
      bezier((1.5*h,1*h),"a",(1*h,1*h),(0,0.8*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,0.5*h),"a",(0,0.5*h))
      bezier((1.5*h,-1*h),"a",(1*h,-1*h),(0,-0.8*h))
      })
      })
}
#change-color-before(r) 
#color-change-after(r)

#let pi-commute-before(r, text_size: 18pt) = {
  cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$alpha$,text_size: text_size)
      node(2,r,(-1.5,1),name: "b1",phase:$beta_1$,text_size: text_size)
      node(2,r,(-1.5,-1),name: "b2",phase:$beta_n$,text_size: text_size)
      node(1,r,(1.5,1),name: "c1",phase:$gamma_1$,text_size: text_size)
      node(1,r,(1.5,-1),name: "c2",phase:$gamma_m$,text_size: text_size)
      content((-1, 0), $dots.v$)
      content((1, 0), $dots.v$)
      on-layer(-1, {
        line("b1",(-2.5,1))
        line("b2",(-2.5,-1))
        line("c1",(2.5,1))
        line("c2",(2.5,-1))
        bezier("b1","a",(-1,1),(0,0.8))
        bezier("b2","a",(-1,-1),(0,-0.8),stroke: (paint: blue, dash: "dashed"))
        bezier("c1","a",(1,1),(0,0.8))
        bezier("c2","a",(1,-1),(0,-0.8),stroke: (paint: blue, dash: "dashed"))
        })
      })
}

#let pi-commute-after(r, text_size: 18pt) = {
  cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$hyph.minus alpha$,text_size: text_size)
      node(2,r,(-1.5,1),name: "b1",text_size: text_size)
      node(2,r,(-1,-1),name: "b2",phase:$pi$,text_size: text_size)
      node(2,r,(1,1),name: "c1",phase:$pi$,text_size: text_size)
      node(1,r,(1.5,-1),name: "c2",text_size: text_size)
      node(1,r,(2,1),name: "d1",phase:$gamma_1$,text_size: text_size)
      node(1,r,(-2,-1),name: "d2",phase:$beta_1$,text_size: text_size)


      content("b1.south", text(size: text_size)[$beta_1 + pi$], anchor: "north", padding: 0.1)
      content("c2.north", text(size: text_size)[$gamma_m + pi$], anchor: "south", padding: 0.1)
      content((-1, 0), $dots.v$)
      content((1, 0), $dots.v$)
      on-layer(-1, {
        line("b1",(-2.5,1))
        line("d2",(-2.5,-1))
        line("d1",(2.5,1))
        line("c2",(2.5,-1))
        bezier("b1","a",(-1,1),(0,0.8))
        bezier("b2","a",(-1,-1),(0,-0.8))
        bezier("c1","a",(1,1),(0,0.8))
        bezier("c2","a",(1,-1),(0,-0.8),stroke: (paint: blue, dash: "dashed"))
        line("b2","d2",stroke: (paint: blue, dash: "dashed"))
        line("c1","d1")
        })
      })
}
#pi-commute-before(r)  
#pi-commute-after(r)  

#let split-h-after1(r,text_size: 18pt) = {
cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a0",phase:$plus.minus pi/2$, text_size: text_size)
  node(2,r,(1,0),name: "a1", phase:$plus.minus pi/2$, text_size: text_size)
  node(1,r,(2,0),name: "a2",phase:$plus.minus pi/2$, text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a0","a1")
    line("a1","a2")
    line("a2",(3,0))
  })
  })
}
#let split-h-after2(r,text_size: 18pt) = {
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(0,0),name: "a0",phase:$plus.minus pi/2$, text_size: text_size)
  node(1,r,(1,0),name: "a1", phase:$plus.minus pi/2$, text_size: text_size)
  node(2,r,(2,0),name: "a2",phase:$plus.minus pi/2$, text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a0","a1")
    line("a1","a2")
    line("a2",(3,0))
  })
  })
}
#let text_size = 18pt
#split-h-after1(r,text_size: text_size)
#split-h-after2(r,text_size: text_size)

#let biag-before(r) = {
  let h = 3*r
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(0,0),name: "a")
  node(1,r,(1*h,0),name: "b")
  on-layer(-1, {
    line("a","b",stroke: (thickness: 2pt))
    bezier("a",(-h,0.8*h),(0,0.7*h))
    bezier("a",(-h,-0.8*h),(0,-0.7*h))
    bezier("b",(2*h,0.8*h),(h,0.8*h))
    bezier("b",(2*h,-0.8*h),(h,-0.8*h))
  })

  })
}

#let biag-after(r) = {
  let h = 3*r
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0.5*h),name: "a1")
  node(1,r,(0,-0.5*h),name: "a2")
  node(2,r,(1.5*h,0.5*h),name: "b1")
  node(2,r,(1.5*h,-0.5*h),name: "b2")
  on-layer(-1, {
    line("a1",(-h,0.5*h))
    line("a2",(-h,-0.5*h))
    line("b1",(2.5*h,0.5*h))
    line("b2",(2.5*h,-0.5*h))
    line("a1","b1")
    line("a2","b2")
    line("a1","b2")
    line("a2","b1")
  })

  })
}
#biag-before(r)  
#biag-after(r)

#let lcomp-before(r, text_size: 18pt) = {
    let h = 2.5*r
    cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a1")
    node(1,r,(2*h,0),name: "a2")
    node(1,r,(1*h,-h),name: "b1")
    node(1,r,(3*h,-h),name: "b2")
    on-layer(-1, {
      line("a1",(-h,0),stroke: (thickness: 2pt))
      line("a2",(3*h,0))
      line("b1",(-h,-h))
      line("b2",(4*h,-h))  
      line("a1","a2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b1",stroke: (paint: blue, dash: "dashed"))
      line("b1","b2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b2",stroke: (paint: blue, dash: "dashed"))
      line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    })
    content((0,1.6*r), text(text_size)[$u$])
    })
}

#let lcomp-after(r, text_size: 18pt) = {
    let h = 2.5*r
    cetz.canvas({
    import cetz.draw: *
    node(2,r,(-h,0),name: "a0",phase:$pi/2$,text_size: text_size)
    node(1,r,(0,0),name: "a1",text_size: text_size)
    node(1,r,(2*h,0),name: "a2",phase:$ hyph.minus pi/2$,text_size: text_size)
    node(1,r,(1*h,-h),name: "b1",phase:$ hyph.minus pi/2$,text_size: text_size)
    node(1,r,(3*h,-h),name: "b2",phase:$ hyph.minus pi/2$,text_size: text_size)
    on-layer(-1, {
      line("a0",(-2*h,0))
      line("a1","a0")
      line("a2",(3*h,0))
      line("b1",(-1*h,-h))
      line("b2",(4*h,-h))  
      line("a1","a2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b1",stroke: (paint: blue, dash: "dashed"))
      line("a1","b2",stroke: (paint: blue, dash: "dashed"))
      line("b2","a2",stroke: (paint: blue, dash: "dashed"))
    })
    content((0,1.6*r), text(text_size)[$u$])
    }) 
}
#lcomp-before(r)
#lcomp-after(r)

#let hopf-before(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a")
      node(2,r,(h,0),name: "b")
      on-layer(-1, {
      line((-1*h,0),"a")
      line((2*h,0),"b")
      bezier("a","b",(0.5*h, 0.5*h))
      bezier("a","b",(0.5*h, -0.5*h))
      })
      })
}

#let hopf-after(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a")
      node(2,r,(h,0),name: "b")
      on-layer(-1, {
      line((-1*h,0),"a")
      line((2*h,0),"b")
      })
      })
}
#hopf-before(r)
#hopf-after(r)

#let unfuse-before(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$alpha$, text_size: text_size)
      circle((h,0.5*h),radius: r/2, fill: rgb(204,255,204), stroke: (paint: black, dash: "densely-dashed"), name: "b1")
      circle((h,-0.95*h),radius: r/2, fill: rgb(204,255,204), stroke: (paint: black, dash: "densely-dashed"), name: "b2")

      content((-h, 0), $dots.v$)
      content((h, 0), $dots.v$)
      on-layer(-1, {
      bezier((-1.5*h,1*h),"a",(-h,1*h),(0,0.8*h))
      bezier((-1.5*h,0.5*h),"a",(0,0.5*h))
      bezier((-1.5*h,-1*h),"a",(-h,-1*h),(0,-0.8*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,1*h),"a",(h,1*h),(0,0.8*h))
      bezier((1.5*h,0.5*h),"a",(0,0.5*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,-1*h),"a",(h,-1*h),(0,-0.8*h))
      })
      })
}
#unfuse-before(r)
#let unfuse-after(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$alpha$, text_size: text_size)
      node(1,r,(h,-h),name: "b",text_size: text_size)

      circle((2*h,-0.5*h),radius: r/2, fill: rgb(204,255,204), stroke: (paint: black, dash: "densely-dashed"), name: "b1")
      circle((2*h,-1.95*h),radius: r/2, fill: rgb(204,255,204), stroke: (paint: black, dash: "densely-dashed"), name: "b2")

      line("a","b")
      content((-h, 0), $dots.v$)
      content((2*h, -h), $dots.v$)
      on-layer(-1, {
      bezier((-1.5*h,1*h),"a",(-h,1*h),(0,0.8*h))
      bezier((-1.5*h,0.5*h),"a",(0,0.5*h))
      bezier((-1.5*h,-1*h),"a",(-h,-1*h),(0,-0.8*h),stroke: (paint: blue, dash: "dashed"))
      bezier((1.5*h,1*h),"a",(h,1*h),(0,0.8*h))
      bezier((2.5*h,-0.5*h),"b",(h,-0.5*h),stroke: (paint: blue, dash: "dashed"))
      bezier((2.5*h,-2*h),"b",(2*h,-2*h),(h,-1.8*h))
      })
      })
}
#unfuse-after(r)

#let fuse-to-hadamard-before(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$plus.minus pi/2$, text_size: text_size)
      on-layer(-1, {
        line((-h,0),(h,0))
      })
      })
}
#let fuse_to_hadamard-after(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(2,r,(0,0),name: "a",phase:$minus.plus pi/2$, text_size: text_size)
      node(2,r,(1.5*h,0),name: "b",phase:$minus.plus pi/2$,text_size: text_size)
      on-layer(-1, {
        line((-h,0),"a")
        line((2.5*h,0),"b")
        line("a","b", stroke: (paint: blue, dash: "dashed"))
      })
      })
}
#fuse-to-hadamard-before(r)
#fuse_to_hadamard-after(r)

#let change_s_color_before(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(1,r,(0,0),name: "a",phase:$plus.minus pi/2$,text_size: text_size)
      on-layer(-1, {
        line("a",(h,0))
      })
      })
}

#let change_s_color_after(r, text_size: 18pt) = {
    let h = 3*r
    cetz.canvas({
    import cetz.draw: *
      node(2,r,(0,0),name: "a",phase:$minus.plus pi/2$,text_size: text_size)
      on-layer(-1, {
        line("a",(h,0))
      })
    })
}
#change_s_color_before(r, text_size: 18pt)
#change_s_color_after(r, text_size: 18pt)








#let hier-decision() = {
  cetz.canvas({
    import cetz.draw: *

    // L0: State Observation
    content((0, 0), block(fill: blue.lighten(80%), stroke: 1pt, inset: 8pt, radius: 2pt, width: 12em, align(center)[*State Observation*]), name: "state")

    // L1: Categories
    content((-9, -2.5), [*Categories:*])
    content((-5, -2.5), block(fill: orange.lighten(70%), stroke: 1pt, inset: 6pt, radius: 2pt, width: 6em, align(center)[Node]), name: "cat_node")
    content((0, -2.5), block(fill: orange.lighten(70%), stroke: 1pt, inset: 6pt, radius: 2pt, width: 6em, align(center)[Edge]), name: "cat_edge")
    content((5, -2.5), block(fill: orange.lighten(70%), stroke: 1pt, inset: 6pt, radius: 2pt, width: 6em, align(center)[Global]), name: "cat_global")

    // Edges L0 -> L1
    line("state.south", "cat_node.north", mark: (end: ">"))
    line("state.south", "cat_edge.north", mark: (end: ">"))
    line("state.south", "cat_global.north", mark: (end: ">"))

    // L2: Locations
    content((-9, -5), [*Locations:*])
    let lc_node = table(columns: 6, align: center, stroke: 1pt, inset: 6pt, [$v_1$], [$v_2$], [$v_3$], [$dots$], [$dots$], [$v_N$])
    content((-5, -5), block(fill: green.lighten(80%), lc_node), name: "loc_node")

    let lc_edge = table(columns: 6, align: center, stroke: 1pt, inset: 6pt, [$e_1$], [$e_2$], [$dots$], [$dots$], [$dots$], [$e_M$])
    content((0, -5), block(fill: green.lighten(80%), lc_edge), name: "loc_edge")

    content((5, -7.5), block(fill: red.lighten(80%), stroke: 1pt, inset: 6pt, radius: 2pt, width: 6em, align(center)[stop_action]), name: "act_global")

    // Edges L1 -> L2
    line("cat_node.south", "loc_node.north", mark: (end: ">"))
    line("cat_edge.south", "loc_edge.north", mark: (end: ">"))
    line("cat_global.south", "act_global.north", mark: (end: ">"))

    // L3: Actions
    content((-9, -7.5), [*Actions:*])
    let ac_node = table(columns: 6, align: center, stroke: 1pt, inset: 4pt, [1], [2], [3], [$dots$], [$dots$], [13])
    content((-5, -7.5), block(fill: red.lighten(80%), ac_node), name: "act_node")

    let ac_edge = table(columns: 6, align: center, stroke: 1pt, inset: 4pt, [1], [2], [3], [$dots$], [$dots$],[8])
    content((0, -7.5), block(fill: red.lighten(80%), ac_edge), name: "act_edge")

    // Edges L2 -> L3
    line("loc_node.south", "act_node.north", mark: (end: ">"))
    line("loc_edge.south", "act_edge.north", mark: (end: ">"))
  })
}
#hier-decision() 

#let ppo() = {
  f-diagram(
  spacing: (1.5cm, 1.2cm), node-stroke: 1pt, edge-stroke: 1pt,
  f-node((0,0.5), [State], name: <s1>),
  f-node((1,1), [Actor $pi_theta$], shape: rect, name: <a1>),
  f-node((1,0), [Critic $V_phi$], shape: rect, name: <c1>),
  f-node((2,1), [Reward $R$], shape: rect, name: <r1>),
  f-node((2,0), [Adv $= R-V$], name: <adv1>),
  f-edge(<s1>, <a1>, "-|>"),
  f-edge(<s1>, <c1>, "-|>"),
  f-edge(<a1>, <r1>, [Act], "-|>", right),
  f-edge(<r1>, <adv1>, "-|>"),
  f-edge(<c1>, <adv1>, "-|>"),
  f-edge(<adv1>, <a1>, [Update], "-|>", center)
)
}
#ppo()

#let grpo() = {
  f-diagram(
  spacing: (1.5cm, 1.2cm), node-stroke: 1pt, edge-stroke: 1pt,
  f-node((0,0), [State], name: <s2>),
  f-node((1,0), [Policy $pi_theta$], shape: rect, name: <p2>),
  f-node((2,0), [Sample G \ Actions], name: <act2>),
  f-node((2,1), [Rewards \ $R_1..R_G$], shape: rect, name: <r2>),
  f-node((1,1), [Adv $A_i$], name: <adv2>),
  f-edge(<s2>, <p2>, "-|>"),
  f-edge(<p2>, <act2>, "-|>"),
  f-edge(<act2>, <r2>, [Eval], "-|>"),
  f-edge(<r2>, <adv2>, "-|>"),
  f-edge(<adv2>, <p2>, [Update], "-|>")
)
}

#grpo()

#let extract_example(r)={
  figure(align(center+bottom)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  let h = -5*r,
  
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  
  on-layer(-1, {
    line("a1",(-1,0))
    line("a2",(3,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("b1","b2",stroke: (paint: blue, dash: "dashed"))
    line("c1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b2",stroke: (paint: blue, dash: "dashed"))
    line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","c2",stroke: (paint: blue, dash: "dashed"))
    line("c1","a2",stroke: (paint: blue, dash: "dashed"))
  })

  mark((0,-r/2), 90deg, symbol: ">", fill: black)
  mark((2, -r/2), 90deg, symbol: "<>", fill: black)
  }) 
,

  cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a1")
    node(1,r,(2,0),name: "a2")
    node(1,r,(0,h),name: "b1")
    node(1,r,(2,h),name: "b2")
    node(1,r,(0,2*h),name: "c1")
    node(1,r,(2,2*h),name: "c2")
    
    on-layer(-1, {
      bezier((-1,0),"a2",(0,0),(0,1.5),stroke: (paint: blue, dash: "dashed"))
      bezier((3,0),"a1",(2,0),(2,1.5),stroke: (paint: blue, dash: "dashed"))


      line("b1",(-1,h))
      line("b2",(3,h))  
      line("c1",(-1,2*h))
      line("c2",(3,2*h))
      line("a1","a2",stroke: (paint: blue, dash: "dashed"))
      line("b1","c2",stroke: (paint: blue, dash: "dashed"))
      line("c1","b2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b2",stroke: (paint: blue, dash: "dashed"))
      line("b1","a2",stroke: (paint: blue, dash: "dashed"))
      line("a1","c2",stroke: (paint: blue, dash: "dashed"))
      line("c1","a2",stroke: (paint: blue, dash: "dashed"))
      })

      mark((0,-r/2), 90deg, symbol: ">", fill: black)
      mark((2,-r/2), 90deg, symbol: "<>", fill: black)
      }),

  
    cetz.canvas({
    import cetz.draw: *
    node(1,r,(2,0),name: "a1")
    node(1,r,(0,0),name: "a2")
    node(1,r,(0,h),name: "b1")
    node(1,r,(2,h),name: "b2")
    node(1,r,(0,2*h),name: "c1")
    node(1,r,(2,2*h),name: "c2")
    
    on-layer(-1, {
      line("b1",(-1,h))
      line("b2",(3,h))  
      line("c1",(-1,2*h))
      line("c2",(3,2*h))
      line("a1",(3,0),stroke: (paint: blue, dash: "dashed"))
      line("a2",(-1,0),stroke: (paint: blue, dash: "dashed"))
      line("a1","a2",stroke: (paint: blue, dash: "dashed"))
      line("b1","c2",stroke: (paint: blue, dash: "dashed"))
      line("c1","b2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b2",stroke: (paint: blue, dash: "dashed"))
      line("b1","a2",stroke: (paint: blue, dash: "dashed"))
      bezier("c1","a2",(-1,h),stroke: (paint: blue, dash: "dashed"))
      bezier("c2","a1",(3,h),stroke: (paint: blue, dash: "dashed"))
      })

    mark((2,-r/2), 90deg, symbol: ">", fill: black)
    mark((0,-r/2), 90deg, symbol: "<>", fill: black)
    }) 
)]
)
}
#let extract_example2(r) = {
  figure(align(center+bottom)[
  #stack(
      dir: ltr,
  spacing: 1cm,
  let h = -5*r,

  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  node(1,r,(3,0),name: "a3")
  node(1,r,(3,h),name: "b3")
  node(1,r,(4,0),name: "a4")
  node(1,r,(4,2*h),name: "c3")
  
  on-layer(-1, {
    line("a1",(-1,0),stroke: (paint: blue, dash: "dashed"))
    line("a1","a2", stroke: (paint: blue, dash: "dashed"))
    line("a2","a3")
    line("a3","a4")
    line("a4",(5,0),stroke: (paint: blue, dash: "dashed"))

    line("b1",(-1,h))
    line("b2","b3")
    line("b3",(5,h))

    line("c1",(-1,2*h))
    line("c2","c3")
    line("c3",(5,2*h))

    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a3","b3",stroke: (paint: blue, dash: "dashed"))
    line("b2","c1",stroke: (paint: blue, dash: "dashed"))
    line("a4","c3",stroke: (paint: blue, dash: "dashed"))
    bezier("c1","a1",(-1,h),stroke: (paint: blue, dash: "dashed"))

    })
  }),
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,0),name: "a1")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  node(1,r,(3,0),name: "a3")
  node(1,r,(3,h),name: "b3")
  node(1,r,(4,0),name: "a4")
  node(1,r,(4,2*h),name: "c3")
  node(3,r,(1,0),name:"h1")
  node(3,r,(1.3,1.35*h),name:"h2")
  node(3,r,(0.7,1.35*h),name:"h3")


  on-layer(-1, {
    line("a1",(-1,0),stroke: (paint: blue, dash: "dashed"))
    line("a1","h1")
    line("h1","a2")
    line("a2","a3")
    line("a3","a4")
    line("a4",(5,0),stroke: (paint: blue, dash: "dashed"))

    line("b1",(-1,h))
    line("b2","b3")
    line("b3",(5,h))

    line("c1",(-1,2*h))
    line("c2","c3")
    line("c3",(5,2*h))

    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    line("a3","b3",stroke: (paint: blue, dash: "dashed"))
    line("a4","c3",stroke: (paint: blue, dash: "dashed"))
    line("h2","b2")
    line("h2","c1")
    line("b1","h3")
    line("h3","c2")

    bezier("c1","a1",(-1,h),stroke: (paint: blue, dash: "dashed"))

    })
  })
  )
])
}
#extract_example(0.3)
#extract_example2(0.3)

#let pivot(r) = {
figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  let h = -3*r,
  
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  
  on-layer(-1, {
    line("a1",(-1,0))
    line("a2",(3,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("b1","b2",stroke: (paint: blue, dash: "dashed"))
    line("c1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b2",stroke: (paint: blue, dash: "dashed"))
    line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","c2",stroke: (paint: blue, dash: "dashed"))
    line("c1","a2",stroke: (paint: blue, dash: "dashed"))
  })

  mark((0,-r/1.5), 90deg, symbol: ">", fill: black)
  mark((2, -r/1.5), 90deg, symbol: "<>", fill: black)
  content((0,1.5*r), $u$)
  content((2,1.5*r), $v$)
  }),

  text( $=>$ ),

  cetz.canvas({
    import cetz.draw: *
    node(1,r,(0,0),name: "a1")
    node(1,r,(2,0),name: "a2")
    node(1,r,(0,h),name: "b1")
    node(1,r,(2,h),name: "b2")
    node(1,r,(0,2*h),name: "c1")
    node(1,r,(2,2*h),name: "c2")
    
    on-layer(-1, {
      bezier((-1,0),"a2",(0,0),(0,1.5),stroke: (paint: blue, dash: "dashed"))
      bezier((3,0),"a1",(2,0),(2,1.5),stroke: (paint: blue, dash: "dashed"))


      line("b1",(-1,h))
      line("b2",(3,h))  
      line("c1",(-1,2*h))
      line("c2",(3,2*h))
      line("a1","a2",stroke: (paint: blue, dash: "dashed"))
      line("b1","c2",stroke: (paint: blue, dash: "dashed"))
      line("c1","b2",stroke: (paint: blue, dash: "dashed"))
      line("a1","b2",stroke: (paint: blue, dash: "dashed"))
      line("b1","a2",stroke: (paint: blue, dash: "dashed"))
      line("a1","c2",stroke: (paint: blue, dash: "dashed"))
      line("c1","a2",stroke: (paint: blue, dash: "dashed"))
      
      })

      mark((0,-r/1.5), 90deg, symbol: ">", fill: black)
      mark((2,-r/1.5), 90deg, symbol: "<>", fill: black)
      }), 

  )])
}
#pivot(0.3)

#let lcomp3(r,text_size: text_size) = {
  let h = -3*r
  figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  
  on-layer(-1, {
    line("a1",(-1,0))
    line("a2",(3,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("b1","b2",stroke: (paint: blue, dash: "dashed"))
    line("c1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b2",stroke: (paint: blue, dash: "dashed"))
    line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","c2",stroke: (paint: blue, dash: "dashed"))
    line("c1","a2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,1.5*r), $u$)
  content((2,1.5*r), $v$)
  }),
  text( $  =>^(G star u)$ ),
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(-1,0),name: "a0",phase:$pi/2$,text_size: text_size)
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2", phase:$ hyph.minus pi/2$,text_size: text_size)
  
  on-layer(-1, {
    line("a0",(-2,0))
    line("a1","a0")
    line("a2",(3,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("b1","b2",stroke: (paint: blue, dash: "dashed"))
    line("c1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b2",stroke: (paint: blue, dash: "dashed"))
    line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","c2",stroke: (paint: blue, dash: "dashed"))
    line("c1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    line("b2","c2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))
  })

  content((0,1.5*r), $u$)
  content((2,2*r), $v$)
  }),
  )])

figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  text( $  =>^(G star v)$ ),
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(-1,0),name: "a0",phase:$pi/2$,text_size: text_size)
  node(1,r,(0,0),name: "a1", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(2,0),name: "a2", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(2,r,(3,0),name:"a3",phase:$pi/2$,text_size: text_size)
  node(1,r,(4,0),name: "a4", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(0,h),name: "b1", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(2,h),name: "b2", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(0,2*h),name: "c1", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(2,2*h),name: "c2", phase:$ hyph.minus pi$,text_size: text_size)

  on-layer(-1, {
    line("a0",(-2,0))
    line("a1","a0")
    line("a2","a3")
    line("a3","a4")
    line("a4",(5,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    bezier("a1","c1",(-1,h),stroke: (paint: blue, dash: "dashed"))
    line("b1","c1",stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    
    
    line("b1","a2",stroke: (paint: blue, dash: "dashed"))
    line("c1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))

    line("c1","b2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,2*r), $u$)
  content((2,2*r), $v$)
  }),
  )])

figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  text( $  =>^(G star u)$ ,size: text_size),
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(-3,0),name:"a-2",phase:$pi/2$,text_size: text_size)
  node(1,r,(-2,0),name: "a-1", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(2,r,(-1,0),name: "a0",phase:$pi/2$,text_size: text_size)
  node(1,r,(0,0),name: "a1", text_size: text_size)
  node(1,r,(2,0),name: "a2", text_size: text_size)
  node(1,r,(3,0),name:"a3",phase:$hyph.minus pi/2$,text_size: text_size)
  node(2,r,(4,0),name: "a4", phase:$  pi/2$,text_size: text_size)
  node(1,r,(5,0),name: "a5", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(1,r,(0,h),name: "b1", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(2,h),name: "b2", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(0,2*h),name: "c1", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(2,2*h),name: "c2", phase:$ hyph.minus pi$,text_size: text_size)

  on-layer(-1, {
    line("a-2",(-4,0))
    line("a-1","a-2")
    line("a0","a-1")
    line("a1","a0")
    line("a2","a3")
    line("a3","a4")
    line("a4","a5")
    line("a5",(6,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    bezier("a1","c1",(-1,h),stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))

    line("c1","b2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,1.5*r), $u$)
  content((2,1.5*r), $v$)
  }),
  )])
}

#let pivot-legs(r,text_size: text_size) = {
  figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,

  cetz.canvas({
  import cetz.draw: *
  node(2,r,(0,0),name:"a0",phase:$pi/2$,text_size: text_size)
  node(1,r,(1,0),name: "a1", phase:$ hyph.minus pi/2$,text_size: text_size)
  node(2,r,(2,0),name: "a2",phase:$pi/2$,text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a1","a0")
    line("a2","a1")
    line("a2",(3,0))

  })
  }),
  text( $=>$),
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(0,0),name:"a0",phase:$pi$,text_size: text_size)
  node(3,r,(1,0),name: "a1", text_size: text_size)
  node(2,r,(2,0),name: "a2",phase:$pi$,text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a1","a0")
    line("a2","a1")
    line("a2",(3,0))

  })
  }),
  )])

figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,

  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name:"a0",phase:$ hyph.minus pi/2$,text_size: text_size)
  node(2,r,(1,0),name: "a1", phase:$ pi/2$,text_size: text_size)
  node(1,r,(2,0),name: "a2",phase:$ hyph.minus pi/2$,text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a1","a0")
    line("a2","a1")
    line("a2",(3,0))

  })
  }),
  text( $=>$),
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name:"a0",phase:$pi$,text_size: text_size)
  node(3,r,(1,0),name: "a1",text_size: text_size)
  node(1,r,(2,0),name: "a2",phase:$pi$,text_size: text_size)

  on-layer(-1, {
    line("a0",(-1,0))
    line("a1","a0")
    line("a2","a1")
    line("a2",(3,0))

  })
  }),
  )])
}

#let pivot-had(r,text_size: text_size) = {
  figure(align(center+horizon)[
  #stack(
  dir: ttb,
  spacing: 1cm,
  let h = -3*r,
  cetz.canvas({
  import cetz.draw: *
  node(2,r,(-3,0),name:"a-2", phase:$ pi$,text_size: text_size)
  node(2,r,(-1,0),name: "a0",phase:$pi$,text_size: text_size)
  node(1,r,(0,0),name: "a1",text_size: text_size)
  node(1,r,(2,0),name: "a2",phase:$pi$,text_size: text_size)
  node(1,r,(4,0),name: "a5", phase:$pi$,text_size: text_size)
  node(1,r,(0,h),name: "b1", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(2,h),name: "b2", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(0,2*h),name: "c1", phase:$ hyph.minus pi$,text_size: text_size)
  node(1,r,(2,2*h),name: "c2", phase:$ hyph.minus pi$,text_size: text_size)

  on-layer(-1, {
    line("a-2",(-4,0))
    line("a0","a-2",stroke: (paint: blue, dash: "dashed"))
    line("a1","a0")
    line("a2","a5",stroke: (paint: blue, dash: "dashed"))
    line("a5",(5,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    bezier("a1","c1",(-1,h),stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))

    line("c1","b2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,1.5*r), $u$)
  content((2,2*r), $v$)
  })
  )])
}

#let pivot-final(r,text_size: text_size) = {
  figure(align(center+horizon)[
  #stack(
  dir: ltr,
  spacing: 1cm,
  let h = -3*r,
  text( $ arrow.double $ ),
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1", phase:$ pi$,text_size: text_size)
  node(1,r,(2,0),name: "a2",text_size: text_size)
  node(1,r,(4,0),name: "a3", phase:$ pi$,text_size: text_size)
  node(1,r,(0,h),name: "b1",text_size: text_size)
  node(1,r,(2,h),name: "b2", phase:$ pi$,text_size: text_size)
  node(1,r,(0,2*h),name: "c1",text_size: text_size)
  node(1,r,(2,2*h),name: "c2", phase:$ pi$,text_size: text_size)

  on-layer(-1, {
    line((-2,0),"a1",stroke: (paint: blue, dash: "dashed"))
    line("a2","a3",stroke: (paint: blue, dash: "dashed"))
    line("a3",(5,0))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    bezier("a1","c1",(-1,h),stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))

    line("c1","b2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,2*r), $u$)
  content((2,1.5*r), $v$)
  }),
  text( $ arrow.double $ ),
  cetz.canvas({
  import cetz.draw: *
  node(1,r,(0,0),name: "a1")
  node(1,r,(2,0),name: "a2")
  node(1,r,(0,h),name: "b1")
  node(1,r,(2,h),name: "b2")
  node(1,r,(0,2*h),name: "c1")
  node(1,r,(2,2*h),name: "c2")
  
  on-layer(-1, {
    line("a1",(-1,0),stroke: (paint: blue, dash: "dashed"))
    line("a2",(3,0),stroke: (paint: blue, dash: "dashed"))
    line("a1","a2",stroke: (paint: blue, dash: "dashed"))
    line("b1",(-1,h))
    line("b2",(3,h))  
    line("c1",(-1,2*h))
    line("c2",(3,2*h))
    line("a1","b1",stroke: (paint: blue, dash: "dashed"))
    bezier("a1","c1",(-1,h),stroke: (paint: blue, dash: "dashed"))
    line("b1","c2",stroke: (paint: blue, dash: "dashed"))
    line("a2","b2",stroke: (paint: blue, dash: "dashed"))
    bezier("a2","c2",(3,h),stroke: (paint: blue, dash: "dashed"))

    line("c1","b2",stroke: (paint: blue, dash: "dashed"))
  })

  content((0,1.5*r), $u$)
  content((2,1.5*r), $v$)
  }),
  )])
}
#lcomp3(0.3)
#pivot-legs(0.3)
#pivot-had(0.3)
#pivot-final(0.3)

#let incompatible-simple(r: 0.4, show-arrow: true) = cetz.canvas({
  import cetz.draw: *
  let h = -3*r
  let x-left = -1
  let x-spider = 0.75
  let x-right = 2.5

  // Match the phase-free pale-green spiders in uncover() and acycle().
  node(1, r, (x-spider, 0), name: "z1")
  node(1, r, (x-spider, h), name: "z2")

  // Open wire endpoints match the boundary convention of Fig. 3.
  on-layer(-1, {
    line((x-left, 0), "z1")
    line("z1", (x-right, 0))
    line((x-left, h), "z2")
    line("z2", (x-right, h))

    // A plain black solid edge: no Hadamard marker or dashed blue line.
    line("z1", "z2")
  })

  // Input-to-output direction is left-to-right on BOTH paths.
  // The cross-path edge is undirected and receives no arrow.
  if show-arrow {
    for y in (0, h) {
      mark((-0.5, y), 0deg, symbol: "straight", length: 0.3em)
      mark((2, y), 0deg, symbol: "straight", length: 0.3em)
    }
  }
})

#let circuit-like-counterexamples(r: 0.4) = grid(
  columns: 3,
  row-gutter: 1em,
  column-gutter: 1em,
  uncover(r),
  acycle(r, show_arrow: true),
  incompatible-simple(r: r),
)