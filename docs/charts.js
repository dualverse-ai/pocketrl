// PocketRL project page: hand-drawn SVG charts from the paper's data (data.json, inlined at build time).
(() => {
  const D = JSON.parse(document.getElementById("pocketrl-data").textContent);
  const NS = "http://www.w3.org/2000/svg";
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const C = {blue: "var(--accent)", orange: "var(--orange)", grey: "var(--grey)", purple: "var(--purple)", ink: "var(--ink)", slate: "var(--ink-2)", muted: "var(--muted)", bad: "var(--bad)", good: "var(--good)"};
  const ease = t => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

  function el(tag, attrs = {}, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === "text") node.textContent = v; else if (k === "style") node.setAttribute("style", v); else node.setAttribute(k, v);
    }
    if (parent) parent.appendChild(node);
    return node;
  }
  const linear = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
  const logScale = (d0, d1, r0, r1) => v => r0 + (Math.log(v) - Math.log(d0)) / (Math.log(d1) - Math.log(d0)) * (r1 - r0);

  function animate(duration, frame, done) {
    if (motion.matches) { frame(1); if (done) done(); return () => {}; }
    let start = null, id = 0;
    const tick = now => {
      if (start === null) start = now;
      const t = Math.min(1, (now - start) / duration);
      frame(t);
      if (t < 1) id = requestAnimationFrame(tick); else if (done) done();
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }

  // Render on resize; play the entrance animation the first time the chart scrolls into view.
  function mount(box, render) {
    let played = false, current = null, width = 0, cancel = () => {};
    const draw = progress => { box.querySelectorAll("svg, .ptkey").forEach(s => s.remove()); current = render(box, box.clientWidth); current.play(progress); };
    const play = () => { cancel(); draw(0); cancel = animate(current.duration || 1400, t => current.play(ease(t))); };
    new ResizeObserver(() => { if (box.clientWidth && Math.abs(box.clientWidth - width) > 4) { width = box.clientWidth; draw(played ? 1 : 0); } }).observe(box);
    new IntersectionObserver((entries, obs) => {
      if (entries.some(e => e.isIntersecting && e.intersectionRatio >= 0.25) && !played) { played = true; play(); obs.disconnect(); }
    }, {threshold: [0, 0.25]}).observe(box);
    return {replay: () => { played = true; play(); }};
  }

  function tooltip(box) {
    let tip = box.querySelector(".tip");
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; box.appendChild(tip); }
    return {
      show(x, y, html) {
        tip.innerHTML = html;
        const pad = Math.min(105, Math.max(64, (tip.offsetWidth || 150) / 2 + 6));
        tip.style.left = Math.max(pad, Math.min(box.clientWidth - pad, x)) + "px";
        tip.style.top = Math.max(36, y) + "px";
        tip.classList.add("on");
      },
      hide() { tip.classList.remove("on"); },
    };
  }

  function frame(svg, o) {
    const {x, y, m, w, h, xTicks, yTicks, xFmt = String, yFmt = String, xlabel, ylabel} = o;
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const g = el("g", {class: "axis"}, svg);
    el("rect", {x: m.l, y: m.t, width: pw, height: ph, style: "fill:var(--surface-2);opacity:.38;stroke:none"}, g);
    xTicks.forEach(t => {
      const px = x(t);
      el("line", {class: "gridl", x1: px, x2: px, y1: m.t, y2: h - m.b}, g);
      el("line", {x1: px, x2: px, y1: h - m.b, y2: h - m.b + 4, style: "stroke:var(--line-strong)"}, g);
      el("text", {x: px, y: h - m.b + 17, "text-anchor": "middle", text: xFmt(t)}, g);
    });
    yTicks.forEach(t => {
      const py = y(t);
      el("line", {class: "gridl", x1: m.l, x2: w - m.r, y1: py, y2: py}, g);
      el("line", {x1: m.l - 4, x2: m.l, y1: py, y2: py, style: "stroke:var(--line-strong)"}, g);
      el("text", {x: m.l - 7, y: py + 3.5, "text-anchor": "end", text: yFmt(t)}, g);
    });
    el("rect", {class: "frame-box", x: m.l, y: m.t, width: pw, height: ph, style: "fill:none;stroke:var(--line-strong);stroke-width:1"}, g);
    if (xlabel) el("text", {class: "lab", x: m.l + pw / 2, y: h - 4, "text-anchor": "middle", text: xlabel}, g);
    if (ylabel) el("text", {class: "ylab", transform: `translate(12 ${m.t + ph / 2}) rotate(-90)`, "text-anchor": "middle", text: ylabel}, g);
  }

  const pathOf = pts => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");

  function hover(root, svg, o) {
    const tip = tooltip(root);
    const guideX = el("line", {y1: o.m.t, y2: o.h - o.m.b, style: "stroke:var(--accent);stroke-width:1;stroke-dasharray:3 3;opacity:0"}, svg);
    const guideY = el("line", {x1: o.m.l, x2: o.w - o.m.r, style: "stroke:var(--accent);stroke-width:1;stroke-dasharray:2 4;opacity:0"}, svg);
    const pick = ev => {
      const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal, px = (ev.clientX - r.left) * vb.width / r.width;
      let best = 0;
      o.xs.forEach((v, i) => { if (Math.abs(o.x(v) - px) < Math.abs(o.x(o.xs[best]) - px)) best = i; });
      const gx = o.x(o.xs[best]), gy = o.y(o.series[0].data[best]);
      guideX.setAttribute("x1", gx); guideX.setAttribute("x2", gx); guideX.style.opacity = 0.75;
      guideY.setAttribute("y1", gy); guideY.setAttribute("y2", gy); guideY.style.opacity = 0.45;
      const rows = o.series.map(s => `<span style="color:${s.color}">■</span> ${s.name}: <b>${s.data[best].toFixed(1)}${o.unit}</b>${s.se && s.se[best] ? ` ± ${s.se[best].toFixed(1)}` : ""}`);
      const top = Math.min(...o.series.map(s => o.y(s.data[best])));
      tip.show(gx * r.width / vb.width, top * r.height / vb.height, `<b>${o.fmtX(o.xs[best])}</b><br>${rows.join("<br>")}`);
    };
    svg.addEventListener("pointermove", pick);
    svg.addEventListener("pointerdown", pick);
    svg.addEventListener("pointerleave", () => { tip.hide(); guideX.style.opacity = 0; guideY.style.opacity = 0; });
  }

  // Line chart with optional SE bands; lines grow left to right, markers appear as the line reaches them.
  function lineChart(box, spec) {
    return mount(box, (root, width) => {
      const w = Math.max(width, 260), h = spec.height || Math.round(Math.min(330, Math.max(225, w * 0.62)));
      const m = {l: 48, r: 14, t: 12, b: 44};
      const svg = el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": spec.label});
      root.prepend(svg);
      const [x0, x1] = spec.xDomain, [y0, y1] = spec.yDomain;
      const x = (spec.xLog ? logScale : linear)(x0, x1, m.l, w - m.r), y = linear(y0, y1, h - m.b, m.t);
      frame(svg, {x, y, m, w, h, xTicks: spec.xTicks, yTicks: spec.yTicks, xlabel: spec.xlabel, ylabel: spec.ylabel, yFmt: spec.yFmt});
      const id = "c" + Math.random().toString(36).slice(2);
      // Clip to the plot area, so points below the paper's y range (the base model) are cut at the axis, as in the paper.
      const clip = el("rect", {x: m.l - 6, y: m.t, width: 0, height: h - m.t - m.b}, el("clipPath", {id}, el("defs", {}, svg)));
      const plot = el("g", {"clip-path": `url(#${id})`}, svg);
      const marks = [];
      spec.series.forEach(s => {
        const pts = spec.xs.map((xv, i) => [x(xv), y(s.data[i])]);
        if (s.se) {
          const up = spec.xs.map((xv, i) => [x(xv), y(s.data[i] + s.se[i])]);
          const lo = spec.xs.map((xv, i) => [x(xv), y(s.data[i] - s.se[i])]).reverse();
          el("path", {d: pathOf(up) + "L" + pathOf(lo).slice(1) + "Z", style: `fill:${s.color};opacity:.14`}, plot);
        }
        el("path", {d: pathOf(pts), style: `fill:none;stroke:${s.color};stroke-width:${s.width || 2.1};stroke-linejoin:round;stroke-linecap:round${s.dash ? ";stroke-dasharray:" + s.dash : ""}`}, plot);
        pts.forEach(p => {
          const node = s.sq
            ? el("rect", {x: p[0] - 2.7, y: p[1] - 2.7, width: 5.4, height: 5.4, style: `fill:${s.color};stroke:var(--surface);stroke-width:1.3;opacity:0`}, svg)
            : el("circle", {cx: p[0], cy: p[1], r: s.dash ? 2.2 : 3.1, style: `fill:var(--surface);stroke:${s.color};stroke-width:1.7;opacity:0`}, svg);
          if (p[1] >= m.t - 0.5 && p[1] <= h - m.b + 0.5) marks.push([p[0], node]); else node.remove();
        });
      });
      if (spec.extra) spec.extra(svg, {x, y, m, w, h});
      hover(root, svg, {xs: spec.xs, x, y, m, w, h, series: spec.series, fmtX: spec.fmtX || (v => `Update ${v}`), unit: spec.unit || "%"});
      return {duration: spec.duration || 1500, play(p) {
        const edge = m.l - 6 + p * (w - m.r - m.l + 12);
        clip.setAttribute("width", Math.max(0, edge - (m.l - 6)));
        marks.forEach(([px, c]) => c.style.opacity = px <= edge + 0.5 ? 1 : 0);
      }};
    });
  }

  // Figure 1: MATH-500 accuracy against whole-run training cost, log cost axis.
  function costAccuracy(box) {
    const pts = D.figure1.points, base = D.figure1.base_greedy;
    return mount(box, (root, width) => {
      const w = Math.max(width, 260), narrow = w < 580, h = narrow ? 400 : 420;
      const m = {l: 50, r: narrow ? 16 : 32, t: 22, b: 48};
      const svg = el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "MATH-500 accuracy against estimated training cost"});
      root.prepend(svg);
      const ticks = narrow ? [5, 30, 100, 1000] : [5, 10, 30, 100, 300, 1000];
      const x = logScale(3.6, 1450, m.l, w - m.r), y = linear(45, 90, h - m.b, m.t);
      frame(svg, {x, y, m, w, h, xTicks: ticks, yTicks: [45, 55, 65, 75, 85], xFmt: v => "$" + v.toLocaleString(),
                  xlabel: "Estimated training cost (USD)", ylabel: "MATH-500 accuracy (%)"});
      el("line", {x1: m.l, x2: w - m.r, y1: y(base), y2: y(base), style: "stroke:var(--muted);stroke-width:1.1;stroke-dasharray:5 3;opacity:.85"}, svg);
      el("text", {class: "lab", x: m.l + 8, y: y(base) - 7, text: "Base 7B model before RL (50.0%)"}, svg);
      const tip = tooltip(root), nodes = [], keyed = [];
      pts.slice().sort((a, b) => a.cost - b.cost).forEach(p => {
        const cx = x(p.cost), cy = y(p.math500), g = el("g", {style: "opacity:0"}, svg);
        if (p.ours) {
          el("circle", {cx, cy, r: 13, style: "fill:var(--accent);opacity:.12"}, g);
          el("circle", {cx, cy, r: 8.5, style: "fill:none;stroke:var(--accent);stroke-width:1.5"}, g);
          el("path", {d: `M${(cx - 12.5).toFixed(1)} ${cy.toFixed(1)}H${(cx - 6).toFixed(1)}M${(cx + 6).toFixed(1)} ${cy.toFixed(1)}H${(cx + 12.5).toFixed(1)}M${cx.toFixed(1)} ${(cy - 12.5).toFixed(1)}V${(cy - 6).toFixed(1)}M${cx.toFixed(1)} ${(cy + 6).toFixed(1)}V${(cy + 12.5).toFixed(1)}`, style: "stroke:var(--accent);stroke-width:1.4"}, g);
          el("path", {d: `M${cx.toFixed(1)} ${(cy - 4.4).toFixed(1)}L${(cx + 4.4).toFixed(1)} ${cy.toFixed(1)}L${cx.toFixed(1)} ${(cy + 4.4).toFixed(1)}L${(cx - 4.4).toFixed(1)} ${cy.toFixed(1)}Z`, style: `fill:${C.blue}`}, g);
        } else {
          el("circle", {cx, cy, r: 4.5, style: "fill:var(--surface);stroke:var(--ink-2);stroke-width:1.9"}, g);
          el("circle", {cx, cy, r: 1.5, style: "fill:var(--ink-2)"}, g);
        }
        // Fixed placements keep the crowded upper-right labels apart: [side, vertical offset].
        const PLACE = {"ExGRPO": ["left", -30], "PRIME-Zero": ["right", 4], "SimpleRL-Zoo": ["left", -14], "GPG-Zero": ["left", 12]};
        const [side, dy0] = PLACE[p.name] || [cx < w * 0.62 ? "right" : "left", -8];
        if (narrow && !p.ours) {
          // Phones: number the released models; their names and costs go in a key under the chart.
          el("text", {class: "ptnum", x: cx, y: cy - 9, "text-anchor": "middle", text: String(keyed.length + 1)}, g);
          keyed.push(p);
          const hit = el("circle", {class: "hit", cx, cy, r: 16}, g);
          const show = () => tip.show(cx / w * root.clientWidth, cy / h * (root.clientHeight || h),
            `<b>${p.name}</b><br>MATH-500 <b>${p.math500.toFixed(1)}%</b><br>${p.gpus} · <b>$${Math.round(p.cost).toLocaleString()}</b>`);
          hit.addEventListener("pointerenter", show);
          hit.addEventListener("pointerdown", show);
          hit.addEventListener("pointerleave", () => tip.hide());
          nodes.push([g, x(p.cost)]);
          return;
        }
        const right = side === "right" && cx < w - 96, anchor = right ? "start" : "end", dx = right ? 15 : -13;
        const label = el("text", {class: "ptlab" + (p.ours ? " ours" : ""), x: cx + dx, y: cy + dy0, "text-anchor": anchor}, g);
        [p.name, p.gpus.replace("×", "×"), "$" + (p.cost < 10 ? p.cost.toFixed(2) : Math.round(p.cost).toLocaleString())]
          .forEach((line, i) => el("tspan", {x: cx + dx, dy: i ? "1.28em" : 0, text: line,
            style: i ? "fill:var(--muted);font-size:10.5px;font-weight:500" + (p.ours ? ";fill:var(--accent)" : "") : ""}, label));
        const hit = el("circle", {class: "hit", cx, cy, r: 16}, g);
        const show = () => tip.show(cx / w * root.clientWidth, cy / h * (root.clientHeight || h),
          `<b>${p.name}</b><br>MATH-500 <b>${p.math500.toFixed(1)}%</b><br>${p.gpus} · <b>$${p.cost < 10 ? p.cost.toFixed(2) : Math.round(p.cost).toLocaleString()}</b>`);
        hit.addEventListener("pointerenter", show);
        hit.addEventListener("pointerdown", show);
        hit.addEventListener("pointerleave", () => tip.hide());
        nodes.push([g, x(p.cost)]);
      });
      if (keyed.length) {
        const key = document.createElement("ol");
        key.className = "ptkey";
        keyed.forEach(p => {
          const li = document.createElement("li");
          li.innerHTML = `<b>${p.name}</b> ${p.gpus} · $${Math.round(p.cost).toLocaleString()} · ${p.math500.toFixed(1)}%`;
          key.append(li);
        });
        svg.after(key);
      }
      const order = nodes.slice().sort((a, b) => a[1] - b[1]);
      return {duration: 1350, play(p) {
        order.forEach(([g], i) => {
          const start = i / order.length * 0.65;
          g.style.opacity = Math.max(0, Math.min(1, (p - start) / 0.35));
        });
      }};
    });
  }

  // Cost of 100 RL steps per code base, colour by GPU type, with visible OOM fault lanes.
  function costBars(box, size) {
    const rows = D.codebases[size];
    return mount(box, (root, width) => {
      const w = Math.max(width, 260), narrow = w < 520, rowH = 54, m = {l: narrow ? 76 : 94, r: 16, t: 10, b: 46};
      const h = m.t + m.b + rows.length * rowH;
      const svg = el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": `Cost of 100 RL steps at ${size}`});
      root.prepend(svg);
      const hid = "h" + Math.random().toString(36).slice(2);
      const defs = el("defs", {}, svg);
      const pat = el("pattern", {id: hid, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, defs);
      el("line", {x1: 0, y1: 0, x2: 0, y2: 6, style: "stroke:var(--bad);stroke-width:1.2;opacity:.22"}, pat);
      const values = rows.flatMap(r => ["RTX 5090", "H100"].map(g => r[g].usd).filter(Boolean));
      const max = Math.max(...values) * (narrow ? 1.54 : 1.34);
      const x = linear(0, max, m.l, w - m.r);
      const step = max > 200 ? 150 : max > 20 ? 10 : 1;
      const ticks = []; for (let v = 0; v <= max; v += step) ticks.push(v);
      const ax = el("g", {class: "axis"}, svg);
      el("rect", {x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, style: "fill:var(--surface-2);opacity:.3;stroke:var(--line-strong);stroke-width:1"}, ax);
      ticks.forEach(t => {
        el("line", {class: "gridl", x1: x(t), x2: x(t), y1: m.t, y2: h - m.b}, ax);
        el("line", {x1: x(t), x2: x(t), y1: h - m.b, y2: h - m.b + 4, style: "stroke:var(--line-strong)"}, ax);
        el("text", {x: x(t), y: h - m.b + 17, "text-anchor": "middle", text: "$" + t.toLocaleString()}, ax);
      });
      el("text", {class: "lab", x: (m.l + w - m.r) / 2, y: h - 5, "text-anchor": "middle", text: "Cost of 100 RL steps (USD)"}, svg);
      const tip = tooltip(root), bars = [], ooms = [];
      rows.forEach((r, i) => {
        const top = m.t + i * rowH;
        if (i > 0) el("line", {x1: m.l, x2: w - m.r, y1: top, y2: top, style: "stroke:var(--line);stroke-width:1"}, svg);
        el("text", {x: m.l - 9, y: top + rowH / 2 + 4, "text-anchor": "end",
                    style: `font-size:${narrow ? 12 : 13}px;fill:${r.name === "PocketRL" ? "var(--accent)" : "var(--ink)"};font-weight:${r.name === "PocketRL" ? 700 : 500}`, text: r.name}, svg);
        ["RTX 5090", "H100"].forEach((gpu, k) => {
          const cell = r[gpu], y0 = top + 8 + k * 19, color = gpu === "RTX 5090" ? C.blue : C.orange;
          if (cell.oom) {
            el("rect", {x: m.l + 1, y: y0, width: w - m.r - m.l - 2, height: 13, style: `fill:url(#${hid});stroke:var(--bad);stroke-width:.6;stroke-dasharray:3 2;opacity:.7`}, svg);
            // Keep the slot free of bars and render OOM labels on top of the entire chart below.
            ooms.push({x: m.l + 7, y: y0 + 10, text: `${gpu}: OOM on 8 GPUs`});
            return;
          }
          el("rect", {x: m.l + 1, y: y0, width: w - m.r - m.l - 2, height: 13, style: "fill:var(--surface-2);opacity:.65"}, svg);
          const bar = el("rect", {x: m.l, y: y0, width: 0, height: 13, rx: 1, style: `fill:${color}`}, svg);
          const label = el("text", {class: "val" + (r.name === "PocketRL" ? " ours" : ""), x: m.l, y: y0 + 10.2, style: "opacity:0",
                                    text: `$${cell.usd.toFixed(2)}  ${cell.gpus}×${cell.offload ? " †" : ""}`}, svg);
          const hit = el("rect", {class: "hit", x: m.l, y: y0 - 2, width: w - m.r - m.l, height: 17}, svg);
          const show = () => tip.show(x(cell.usd) / w * root.clientWidth, y0 / h * (root.clientHeight || h),
            `<b>${r.name}</b> · ${gpu}<br>${cell.gpus} GPU${cell.gpus > 1 ? "s" : ""} · <b>$${cell.usd.toFixed(2)}</b> · ${cell.hours.toFixed(1)} h<br>${cell.peak} GiB per GPU${cell.offload ? " · CPU offload" : ""}`);
          hit.addEventListener("pointerenter", show);
          hit.addEventListener("pointerdown", show);
          hit.addEventListener("pointerleave", () => tip.hide());
          bars.push({bar, label, value: cell.usd, delay: (i * 2 + k) / (rows.length * 2) * 0.5});
        });
      });
      ooms.forEach(o => el("text", {class: "oom", x: o.x, y: o.y, text: o.text}, svg));
      return {duration: 1300, play(p) {
        bars.forEach(b => {
          const t = Math.max(0, Math.min(1, (p - b.delay) / 0.5));
          const width = x(b.value * t) - m.l;
          b.bar.setAttribute("width", Math.max(0, width));
          b.label.setAttribute("x", m.l + width + 7);
          b.label.style.opacity = t > 0.9 ? 1 : 0;
        });
      }};
    });
  }

  // Accuracy bars: one row per model or method at one size, for one metric (math500 or avg).
  // rows: [{name, value, ours, muted, tipHtml}], ref: optional {value, label} dashed reference line.
  const METRICS = {avg: "Six-set average", math500: "MATH-500", aime24: "AIME 2024", aime25: "AIME 2025",
                   amc23: "AMC 2023", minerva: "Minerva Math", olympiad: "OlympiadBench"};
  function accBars(box, getRows, label) {
    return mount(box, (root, width) => {
      const {rows, ref, metric} = getRows();
      const w = Math.max(width, 260), narrow = w < 520, rowH = 34;
      const hasCost = rows.some(r => r.cost);
      const m = {l: narrow ? 104 : 150, r: hasCost ? (narrow ? 58 : 84) : (narrow ? 40 : 50), t: 10, b: 46};
      const h = m.t + m.b + rows.length * rowH;
      const svg = el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label()});
      root.prepend(svg);
      const x = linear(0, 100, m.l, w - m.r);
      const ticks = narrow ? [0, 25, 50, 75, 100] : [0, 20, 40, 60, 80, 100];
      const ax = el("g", {class: "axis"}, svg);
      el("rect", {x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, style: "fill:var(--surface-2);opacity:.3;stroke:var(--line-strong);stroke-width:1"}, ax);
      ticks.forEach(t => {
        el("line", {class: "gridl", x1: x(t), x2: x(t), y1: m.t, y2: h - m.b}, ax);
        el("line", {x1: x(t), x2: x(t), y1: h - m.b, y2: h - m.b + 4, style: "stroke:var(--line-strong)"}, ax);
        el("text", {x: x(t), y: h - m.b + 17, "text-anchor": "middle", text: t + "%"}, ax);
      });
      el("text", {class: "lab", x: (m.l + w - m.r) / 2, y: h - 5, "text-anchor": "middle",
                  text: `${METRICS[metric] || metric} avg@8 (%)`}, svg);
      if (hasCost) el("text", {class: "lab", x: w - 4, y: m.t - 1 + 0, "text-anchor": "end", style: "font-size:10.5px", text: "Train cost"}, svg);
      let refEls = [];
      if (ref) {
        const rx = x(ref.value);
        const line = el("line", {x1: rx, x2: rx, y1: m.t, y2: h - m.b, style: "stroke:var(--orange);stroke-width:1.4;stroke-dasharray:5 3;opacity:0"}, svg);
        const txt = el("text", {class: "lab", x: Math.min(rx + 5, w - m.r - 4), y: m.t + 12, "text-anchor": rx + 5 > w - m.r - 90 ? "end" : "start",
                                style: "fill:var(--orange);opacity:0", text: `${ref.label} ${ref.value.toFixed(1)}`}, svg);
        refEls = [line, txt];
      }
      const tip = tooltip(root), bars = [];
      rows.forEach((r, i) => {
        const top = m.t + i * rowH, y0 = top + 9, bh = rowH - 18;
        if (i > 0) el("line", {x1: m.l, x2: w - m.r, y1: top, y2: top, style: "stroke:var(--line);stroke-width:1"}, svg);
        el("text", {x: m.l - 9, y: top + rowH / 2 + 4, "text-anchor": "end",
                    style: `font-size:${narrow ? 11.5 : 13}px;fill:${r.ours ? "var(--accent)" : "var(--ink)"};font-weight:${r.ours ? 700 : 500}`, text: r.name}, svg);
        const color = r.ours ? C.blue : r.muted ? "var(--line-strong)" : C.slate;
        const bar = el("rect", {x: m.l, y: y0, width: 0, height: bh, rx: 1, style: `fill:${color}${r.ours ? "" : ";opacity:.78"}`}, svg);
        const val = el("text", {class: "val" + (r.ours ? " ours" : ""), x: m.l, y: y0 + bh - 3, style: "opacity:0;paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round", text: r.value.toFixed(1)}, svg);
        if (r.cost) el("text", {x: w - 4, y: top + rowH / 2 + 4, "text-anchor": "end",
                    style: `font:${r.ours ? 700 : 500} ${narrow ? 11 : 12.5}px var(--mono);fill:${r.ours ? "var(--accent)" : "var(--muted)"}`, text: r.cost}, svg);
        const hit = el("rect", {class: "hit", x: m.l, y: top + 2, width: w - m.r - m.l, height: rowH - 4}, svg);
        const show = () => tip.show(x(r.value) / w * root.clientWidth, y0 / h * (root.clientHeight || h), r.tipHtml);
        hit.addEventListener("pointerenter", show);
        hit.addEventListener("pointerdown", show);
        hit.addEventListener("pointerleave", () => tip.hide());
        bars.push({bar, val, value: r.value, delay: i / rows.length * 0.45});
      });
      return {duration: 1200, play(p) {
        bars.forEach(b => {
          const t = Math.max(0, Math.min(1, (p - b.delay) / 0.55));
          const width = x(b.value * t) - m.l;
          b.bar.setAttribute("width", Math.max(0, width));
          b.val.setAttribute("x", m.l + width + 6);
          b.val.style.opacity = t > 0.9 ? 1 : 0;
        });
        refEls.forEach(e => e.style.opacity = p > 0.85 ? 1 : 0);
      }};
    });
  }

  function releasedRows(size, metric) {
    const list = D.released[size];
    const pct = v => v.toFixed(1) + "%";
    const rows = list.filter(r => r.kind !== "mean").map(r => ({
      name: r.name, value: r[metric], ours: r.kind === "ours", muted: r.kind === "base",
      cost: r.kind === "base" ? "" : r.cost,
      tipHtml: `<b>${r.name}</b>${r.gpus ? " · " + r.gpus : ""}<br>${METRICS[metric]} <b>${pct(r[metric])}</b>` +
               (metric === "avg" ? "" : ` · Average <b>${pct(r.avg)}</b>`) + (r.kind === "base" ? "" : `<br>Training cost <b>${r.cost}</b>`),
    }));
    const mean = list.find(r => r.kind === "mean");
    return {rows, metric, ref: mean ? {value: mean[metric], label: "Released mean"} : null};
  }

  function methodRows(size, metric) {
    const pct = v => v.toFixed(1) + "%";
    const rows = D.methodTable[size].map(r => ({
      name: r.name, value: r[metric], ours: r.ours, muted: r.name === "Base model",
      tipHtml: r.name === "Base model"
        ? `<b>Base model</b><br>${METRICS[metric]} <b>${pct(r[metric])}</b>` + (metric === "avg" ? "" : ` · Average <b>${pct(r.avg)}</b>`)
        : `<b>${r.name}</b> · ${r.gpus}<br>${METRICS[metric]} <b>${pct(r[metric])}</b>` + (metric === "avg" ? "" : ` · Average <b>${pct(r.avg)}</b>`) +
          `<br>${r.time} · ${r.cost} · ${r.peak} GiB peak`,
    }));
    return {rows, metric, ref: null};
  }

  // Wire a size tab group and a metric toggle to one accBars chart.
  function wireAcc(boxId, sizeTabsId, metricTabsId, rowFn, defaultSize, what) {
    const box = document.getElementById(boxId);
    if (!box) return;
    const state = {size: defaultSize, metric: "avg"};
    const make = () => accBars(box, () => rowFn(state.size, state.metric),
      () => `${what} at ${state.size}, ${METRICS[state.metric] || state.metric}`);
    // Mount once; the render callback reads `state`, so a toggle only needs a replay.
    // (Re-mounting stacked a new observer per click and left the box empty.)
    const chart = make();
    const rerun = () => chart.replay();
    const hook = (id, key) => document.querySelectorAll(`#${id} button`).forEach(button => button.addEventListener("click", () => {
      document.querySelectorAll(`#${id} button`).forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      state[key] = button.dataset[key];
      rerun();
    }));
    hook(sizeTabsId, "size");
    hook(metricTabsId, "metric");
  }

  // Fit-o-meter: does 7B RLVR training fit in one 32 GB RTX 5090? Numbers from the paper's memory budget.
  const CARD = 32, PARTS = [
    {key: "inference", name: "Inference weights (16-bit)", std: 14.19, on: 0, color: C.grey, note: "shared with training"},
    {key: "weights", name: "Training weights (16-bit)", std: 14.19, on: 14.19, color: C.blue, note: "always needed"},
    {key: "master", name: "Master weights (32-bit)", std: 28.37, on: 0, color: C.purple, note: "replaced by the remainder"},
    {key: "remainder", name: "Rounding remainder", std: 0, on: 3.04, color: C.orange, note: "4-bit per weight"},
    {key: "optimizer", name: "Optimizer state", std: 56.74, on: 0.61, color: C.bad, note: "Adam in the small basis"},
  ];

  function fitMeter(box) {
    const state = {actgra: false, shared: false};
    const sizeOf = part => {
      if (part.key === "optimizer") return state.actgra ? part.on : part.std;
      if (part.key === "remainder") return state.shared ? part.on : 0;
      if (part.key === "master" || part.key === "inference") return state.shared ? 0 : part.std;
      return part.std;
    };
    const total = () => PARTS.reduce((sum, p) => sum + sizeOf(p), 0);

    const chart = box.querySelector(".meter .chart");
    const totalOut = box.querySelector(".fit-total .num");
    const verdict = box.querySelector(".fit-verdict");
    let render = () => {};

    mount(chart, (root, width) => {
      const w = Math.max(width, 260), h = 144, m = {l: 8, r: 8, t: 34, b: 36};
      const svg = el("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Persistent training memory for a 7B model against one 32 GB RTX 5090"});
      root.prepend(svg);
      const max = 118, x = linear(0, max, m.l, w - m.r), barY = m.t, barH = 42;
      const cardW = x(CARD) - m.l;
      el("rect", {x: m.l, y: barY, width: w - m.l - m.r, height: barH, style: "fill:var(--surface-2);stroke:var(--line);stroke-width:1"}, svg);
      // On narrow screens 96 and 113 collide; keep only the labels that fit.
      (w < 420 ? [0, 32, 64, 113] : [0, 32, 64, 96, 113]).forEach(v => {
        const px = x(v);
        el("line", {x1: px, x2: px, y1: barY + barH, y2: barY + barH + 5, style: "stroke:var(--line-strong)"}, svg);
        el("text", {class: "lab", x: px, y: barY + barH + 17, "text-anchor": v === 0 ? "start" : v === 113 ? "end" : "middle", text: v + (v === 113 ? " GiB" : "")}, svg);
      });
      const segs = PARTS.map(p => ({part: p, rect: el("rect", {class: "seg", x: m.l, y: barY, width: 0, height: barH, rx: 1, style: `fill:${p.color}`}, svg)}));
      el("rect", {x: m.l, y: barY - 6, width: cardW, height: barH + 12, rx: 2,
                  style: "fill:none;stroke:var(--ink);stroke-width:1.8;stroke-dasharray:5 3"}, svg);
      el("text", {class: "lab", x: Math.max(m.l + cardW / 2, m.l + 74), y: barY - 12, "text-anchor": "middle",
                  style: "fill:var(--ink);font-weight:700", text: "One RTX 5090 · 32 GB"}, svg);
      const tip = tooltip(root);
      segs.forEach(s => {
        s.rect.addEventListener("pointerenter", () => {
          const size = sizeOf(s.part);
          if (size > 0) tip.show((x(s.offset + size / 2)) / w * root.clientWidth, barY / h * (root.clientHeight || h),
            `<b>${s.part.name}</b><br><b>${size.toFixed(2)} GiB</b> · ${s.part.note}`);
        });
        s.rect.addEventListener("pointerleave", () => tip.hide());
      });
      const over = el("text", {x: w - m.r, y: barY - 12, class: "lab", "text-anchor": "end", style: "font-weight:700"}, svg);
      render = () => {
        let offset = 0;
        segs.forEach(s => {
          const size = sizeOf(s.part);
          s.offset = offset;
          s.rect.setAttribute("x", x(offset));
          s.rect.setAttribute("width", Math.max(0, x(size) - m.l));
          s.rect.style.opacity = size > 0 ? 1 : 0;
          offset += size;
        });
        const value = offset;
        over.style.fill = value > CARD ? C.bad : C.good;
        over.textContent = value > CARD ? `+${(value - CARD).toFixed(0)} GiB over card` : `${(CARD - value).toFixed(0)} GiB headroom`;
      };
      render();
      return {duration: 850, play(p) { root.style.opacity = Math.max(0.001, p); }};
    });

    const update = () => {
      const value = total();
      totalOut.textContent = Math.round(value);
      verdict.className = "fit-verdict " + (value > CARD ? "no" : "yes");
      verdict.textContent = value > CARD ? `Does not fit on one RTX 5090` : `Fits on one RTX 5090`;
      render();
    };
    box.querySelectorAll(".toggle").forEach(button => {
      button.addEventListener("click", () => {
        const key = button.dataset.key;
        state[key] = !state[key];
        button.setAttribute("aria-pressed", String(state[key]));
        update();
      });
    });
    update();
  }

  // Rank slider: ActGRA's fitted basis against LoGRA's random projection, from the gradient-retention probe.
  function rankSlider(box) {
    const {ranks, series} = D.analysis.retention;
    const input = box.querySelector("input[type=range]");
    const out = box.querySelector("output");
    const rows = [...box.querySelectorAll(".big")];
    const say = box.querySelector(".say");
    const paint = () => {
      const i = Number(input.value), rank = ranks[i];
      out.textContent = rank;
      rows.forEach(row => {
        const value = series[row.dataset.series][i];
        row.querySelector(".pct").textContent = value.toFixed(1) + "%";
        row.querySelector(".bar i").style.width = Math.min(100, value) + "%";
      });
      const ratio = series.ActGRA[i] / series.LoGRA[i];
      say.innerHTML = `At rank ${rank}, ActGRA keeps <b>${ratio.toFixed(1)}×</b> as much of the gradient as LoGRA's random projection.`;
    };
    input.addEventListener("input", paint);
    paint();
  }

  const STYLE = {
    ActGRA: {color: C.blue, width: 2.5, sq: true}, LoGRA: {color: C.orange, width: 2.1}, Dense: {color: C.grey, width: 1.9},
    "ActGRA with random basis": {color: C.purple, width: 2.0},
    "Gradient SVD (upper bound)": {color: C.grey, dash: "2 3", width: 1.5},
    "Activation SVD (reference)": {color: C.purple, dash: "5 3", width: 1.6},
    "BF16 + 4-bit remainder": {color: C.blue, width: 2.5, sq: true}, "BF16 + 8-bit remainder": {color: C.orange, width: 2.0},
    "FP32 master weights": {color: C.purple, dash: "5 3", width: 1.8}, BF16: {color: C.grey, width: 1.9},
  };
  const series = (names, lookup, se) => names.map(name => Object.assign({name, data: lookup(name), se: se && se(name)}, STYLE[name]));
  // Each entry is a series name, or [name, display label] to relabel without changing its colour.
  const legendOf = names => names.map(entry => {
    const [name, text] = Array.isArray(entry) ? entry : [entry, entry];
    const s = STYLE[name];
    return `<span><i class="${s.dash ? "dash" : ""}" style="${s.dash ? "color:" + s.color : "background:" + s.color}"></i>${text}</span>`;
  }).join("");

  // Round tick values (step 5, 10 or 20) spanning [min, max].
  function niceTicks(min, max) {
    const step = [5, 10, 20].find(st => (max - min) / st <= 6) || 20, out = [];
    for (let v = Math.ceil(min / step) * step; v <= max; v += step) out.push(v);
    return out;
  }
  function ticksFor(min, max, count = 5) {
    const step = (max - min) / (count - 1), out = [];
    for (let i = 0; i < count; i++) out.push(Math.round(min + i * step));
    return out;
  }

  function curves(box) {
    const metric = box.dataset.metric, size = box.dataset.size;
    const data = D.curves[size], names = ["ActGRA", "LoGRA", "Dense"];
    // Same y ranges as the paper's learning-curve figure (paper_figures.py, draw_learning_curves).
    const PAPER_YLIM = {math500: {"1.5B": [40, 75], "7B": [60, 85]}, avg: {"1.5B": [15, 36], "7B": [25, 47]}};
    const [lo, hi] = PAPER_YLIM[metric === "math500" ? "math500" : "avg"][size];
    const horizon = data.steps[data.steps.length - 1];
    return lineChart(box, {
      xs: data.steps, xDomain: [0, horizon], yDomain: [lo, hi],
      xTicks: data.steps.filter(s => s % (horizon > 600 ? 100 : 100) === 0),
      yTicks: niceTicks(lo, hi),
      xlabel: "Update step", ylabel: metric === "math500" ? "MATH-500 avg@8 (%)" : "Six-set mean avg@8 (%)",
      label: `${metric === "math500" ? "MATH-500" : "Six-set mean"} accuracy during training at ${size}`,
      series: series(names, n => data.methods[n][metric].mean, n => data.methods[n][metric].se),
    });
  }

  function init() {
    const made = new Map();
    const fig1 = document.getElementById("chart-figure1");
    if (fig1) costAccuracy(fig1);

    document.querySelectorAll("[data-curve]").forEach(box => made.set(box, curves(box)));
    const sizeTabs = document.querySelectorAll("#curve-tabs button");
    sizeTabs.forEach(button => button.addEventListener("click", () => {
      sizeTabs.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      document.querySelectorAll("[data-curve]").forEach(box => {
        box.dataset.size = button.dataset.size;
        made.set(box, curves(box));
        made.get(box).replay();
      });
      document.getElementById("curve-note").textContent = button.dataset.note;
    }));

    wireAcc("chart-released", "released-tabs", "released-metric", releasedRows, "7B", "PocketRL against released models");
    wireAcc("chart-methods", "methods-tabs", "methods-metric", methodRows, "7B", "Gradient methods in PocketRL");

    let costBox = document.getElementById("chart-cost");
    if (costBox) {
      let chart = costBars(costBox, "7B");
      document.querySelectorAll("#cost-tabs button").forEach(button => button.addEventListener("click", () => {
        document.querySelectorAll("#cost-tabs button").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
        costBox.querySelectorAll("svg,.tip").forEach(n => n.remove());
        chart = costBars(costBox, button.dataset.size);
        chart.replay();
      }));
    }

    const basis = document.getElementById("chart-basis");
    if (basis) {
      const b = D.analysis.basis, names = ["ActGRA", "LoGRA", "ActGRA with random basis"];
      lineChart(basis, {xs: b.steps, xDomain: [b.steps[0], b.steps.at(-1)], yDomain: [25, 75],
        xTicks: [100, 200, 300, 400, 500], yTicks: [25, 35, 45, 55, 65, 75],
        xlabel: "Update step", ylabel: "MATH-500 avg@8 (%)", label: "Training with each projection basis",
        series: series(names, n => b.series[n])});
    }
    const fmt = document.getElementById("chart-format");
    if (fmt) {
      const f = D.analysis.format, names = ["BF16 + 4-bit remainder", "BF16 + 8-bit remainder", "FP32 master weights", "BF16"];
      lineChart(fmt, {xs: f.steps, xDomain: [f.steps[0], f.steps.at(-1)], yDomain: [45, 75],
        xTicks: [100, 200, 300, 400, 500], yTicks: [45, 55, 65, 75],
        xlabel: "Update step", ylabel: "MATH-500 avg@8 (%)", label: "Training with each weight format",
        series: series(names, n => f.series[n])});
    }
    const ret = document.getElementById("chart-retention");
    if (ret) {
      const r = D.analysis.retention, names = ["Gradient SVD (upper bound)", "Activation SVD (reference)", "ActGRA", "LoGRA"];
      lineChart(ret, {xs: r.ranks, xDomain: [16, 512], yDomain: [0, 100], xLog: true,
        xTicks: r.ranks, yTicks: [0, 25, 50, 75, 100], xlabel: "Rank r", ylabel: "Gradient retention (%)",
        label: "Gradient retention against rank", fmtX: v => `Rank ${v}`,
        series: series(names, n => r.series[n])});
    }
    document.querySelectorAll("[data-legend]").forEach(node => { node.innerHTML = legendOf(JSON.parse(node.dataset.legend)); });

    const fit = document.getElementById("fit");
    if (fit) fitMeter(fit);
    const slider = document.getElementById("rank-slider");
    if (slider) rankSlider(slider);

    // Section reveals and hero counters.
    const io = new IntersectionObserver(entries => entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), {threshold: 0.12});
    document.querySelectorAll("[data-in]").forEach(n => io.observe(n));

    document.querySelectorAll("[data-count]").forEach(node => {
      const target = Number(node.dataset.count), prefix = node.dataset.prefix || "", suffix = node.dataset.suffix || "";
      const digits = node.dataset.digits ? Number(node.dataset.digits) : 0;
      const final = prefix + target.toFixed(digits) + suffix;
      if (motion.matches) { node.textContent = final; return; }
      animate(1100, t => { node.textContent = t >= 1 ? final : prefix + (target * ease(t)).toFixed(digits) + suffix; });
    });

    // Active section in the nav.
    const links = [...document.querySelectorAll(".links a")];
    const spy = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
    }), {rootMargin: "-20% 0px -70% 0px"});
    document.querySelectorAll("section.block").forEach(s => spy.observe(s));
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
