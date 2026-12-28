"use strict";
/* Small charts without any library. Every text goes in as text, never as HTML. Each chart can also be read as a table and with the
   arrow keys. */
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const W = 960;

  function el(tag, attrs = {}, ...kids) {
    const x = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on")) x.addEventListener(k.slice(2), v);
      else if (k === "style") for (const [p, q] of Object.entries(v)) x.style.setProperty(p, q);
      else x.setAttribute(k, v === true ? "" : v);
    }
    x.append(...kids.flat(9).filter((c) => c !== null && c !== undefined && c !== false).map((c) => (c instanceof Node ? c : String(c))));
    return x;
  }

  function svg(tag, attrs = {}, ...kids) {
    const x = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) x.setAttribute(k, v);
    x.append(...kids.flat(9).filter((c) => c !== null && c !== undefined));
    return x;
  }

  /** Round steps for an axis that covers low to high. */
  function ticks(low, high, about = 5) {
    if (!(high > low)) return [low];
    const raw = (high - low) / about, power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * power).find((s) => s >= raw * 0.999);
    const out = [];
    for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }

  function tip(box) {
    const t = el("div", { class: "tip", hidden: true, role: "status" });
    box.append(t);
    return {
      show(x, y, head, rows) {
        t.replaceChildren(el("div", { class: "head" }, head), ...rows.map((r) => el("div", { style: { "--c": r.color || "transparent" } }, el("b", {}, r.value), " ", r.name)));
        t.hidden = false;
        const w = box.clientWidth, half = t.offsetWidth;
        const left = (x / W) * w + 14;
        t.style.left = `${left + half > w ? Math.max(0, (x / W) * w - half - 14) : left}px`;
        t.style.top = `${Math.max(0, y)}px`;
      },
      hide() { t.hidden = true; },
    };
  }

  function legend(series, kind) {
    return series.length < 2 ? null : el("p", { class: "small" }, series.map((s) => el("span", { class: `key ${kind}`, style: { "--c": s.color } }, s.name)));
  }

  function figure(title, about, body, table) {
    return el("figure", {}, el("figcaption", {}, el("b", {}, title), about ? [el("br"), el("span", { class: "quiet" }, about)] : null), body,
      table ? el("details", { class: "small" }, el("summary", {}, "Show as a table"), el("div", { class: "wide" }, table)) : null);
  }

  function grid(head, rows) {
    return el("table", {}, el("thead", {}, el("tr", {}, head.map((h, k) => el("th", { class: k ? "n" : null, scope: "col" }, h)))),
      el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, k) => el(k ? "td" : "th", { class: k ? "n" : null, scope: k ? null : "row" }, c))))));
  }

  /** Lines over trading days. `series`: [{name, color, values}], one value for each day. `limit`: {value, name}. */
  function lines({ title, about, days, series, format, short = format, height = 300, area = false, limit = null }) {
    const L = 78, R = 26, T = 14, B = 30, n = days.length;
    const all = series.flatMap((s) => s.values).concat(0, limit ? [limit.value] : []);
    let low = Math.min(...all), high = Math.max(...all);
    if (low === high) { low -= 1; high += 1; }
    const pad = (high - low) * 0.05;
    low -= low < 0 ? pad : 0; high += high > 0 ? pad : 0;
    const X = (i) => L + (n > 1 ? i / (n - 1) : 0.5) * (W - L - R), Y = (v) => T + (1 - (v - low) / (high - low)) * (height - T - B);
    const g = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img", tabindex: "0", "aria-label": `${title}. ${series.map((s) => `${s.name}: ${format(s.values[n - 1])} at the end`).join(", ")}. Use the arrow keys to read values.` });
    for (const v of ticks(low, high)) g.append(svg("line", { class: v === 0 ? "zero" : "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v) }), label(short(v), L - 10, Y(v) + 4, "end"));
    let last = -99;
    for (let i = 0; i < n; i++) {
      if (days[i].slice(0, 4) === (days[i - 1] || "").slice(0, 4) || X(i) - last < 60) continue;
      last = X(i);
      g.append(svg("line", { class: "grid", x1: X(i), x2: X(i), y1: height - B, y2: height - B + 5 }), label(days[i].slice(0, 4), X(i) + 2, height - 8, "start"));
    }
    for (const s of series) {
      const d = s.values.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
      if (area) g.append(svg("path", { d: `${d}L${X(n - 1).toFixed(1)} ${Y(0)}L${X(0).toFixed(1)} ${Y(0)}Z`, fill: s.color, opacity: 0.1 }));
      g.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
    }
    if (limit) g.append(svg("line", { class: "limit", x1: L, x2: W - R, y1: Y(limit.value), y2: Y(limit.value) }), label(`${limit.name} ${format(limit.value)}`, W - R, Y(limit.value) - 6, "end"));
    const hair = svg("line", { class: "hair", y1: T, y2: height - B, visibility: "hidden" });
    const dots = series.map((s) => svg("circle", { r: 4.5, fill: s.color, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }));
    g.append(hair, ...dots);
    const box = el("div", { class: "chart" }, g), t = tip(box);
    let at = n - 1;
    function go(i) {
      at = Math.min(Math.max(i, 0), n - 1);
      const x = X(at);
      hair.setAttribute("x1", x); hair.setAttribute("x2", x); hair.setAttribute("visibility", "visible");
      dots.forEach((c, k) => { c.setAttribute("cx", x); c.setAttribute("cy", Y(series[k].values[at])); c.setAttribute("visibility", "visible"); });
      t.show(x, 8, date(days[at]), series.map((s) => ({ name: s.name, value: format(s.values[at]), color: s.color })));
    }
    function out() { for (const c of [hair, ...dots]) c.setAttribute("visibility", "hidden"); t.hide(); }
    g.addEventListener("pointermove", (e) => { const r = g.getBoundingClientRect(); go(Math.round((((e.clientX - r.left) / r.width) * W - L) / (W - L - R) * (n - 1))); });
    g.addEventListener("pointerleave", out);
    g.addEventListener("blur", out);
    g.addEventListener("focus", () => go(at));
    g.addEventListener("keydown", (e) => {
      const by = { ArrowLeft: -1, ArrowRight: 1, PageUp: -21, PageDown: 21 }[e.key];
      if (by) { go(at + by); e.preventDefault(); }
    });
    const months = days.map((d, i) => i).filter((i) => i === n - 1 || days[i].slice(0, 7) !== days[i + 1].slice(0, 7));
    return figure(title, about, [legend(series, "line"), box], grid(["Last day of the month", ...series.map((s) => s.name)], months.map((i) => [date(days[i]), ...series.map((s) => format(s.values[i]))])));
  }

  function label(text, x, y, anchor) {
    const t = svg("text", { x, y, "text-anchor": anchor });
    t.textContent = text;
    return t;
  }

  /** One day of one share. `bars`: [[bar, open, high, low, close]], bar 0 to 74. `marks`: [{bar, price, buy, text}].
      `levels`: [{value, name}]. A rising bar is hollow and a falling one is full, so that the colour is not needed. */
  function candles({ title, about, bars, marks, levels, format, clock, table, height = 380 }) {
    const L = 78, R = 92, T = 14, B = 30, N = 75, by = new Map(bars.map((b) => [b[0], b]));
    const all = [...bars.flatMap((b) => [b[2], b[3]]), ...marks.map((m) => m.price), ...levels.map((v) => v.value)];
    let low = Math.min(...all), high = Math.max(...all);
    const pad = (high - low || high * 0.002) * 0.06;
    low -= pad; high += pad;
    const slot = (W - L - R) / N, X = (k) => L + slot * (k + 0.5), Y = (v) => T + (1 - (v - low) / (high - low)) * (height - T - B), w = slot * 0.64, end = bars[bars.length - 1];
    const g = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img", tabindex: "0", "aria-label": `${title}. Last price ${format(end[4])}, ${marks.length} trades marked. Use the arrow keys to read bars.` });
    for (const v of ticks(low, high, 6)) g.append(svg("line", { class: "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v) }), label(format(v), L - 10, Y(v) + 4, "end"));
    for (let k = 9; k < N; k += 12) g.append(svg("line", { class: "grid", x1: X(k) - slot / 2, x2: X(k) - slot / 2, y1: T, y2: height - B }), label(clock(k), X(k) - slot / 2, height - 8, "middle"));
    for (const [k, o, h, l, c] of bars) {
      const up = c >= o, color = up ? "var(--blue)" : "var(--red)", top = Y(Math.max(o, c)), tall = Math.max(Math.abs(Y(o) - Y(c)), 1);
      g.append(svg("line", { x1: X(k), x2: X(k), y1: Y(h), y2: Y(l), stroke: color, "stroke-width": 1.2 }), svg("rect", { x: X(k) - w / 2, y: top, width: w, height: tall, fill: up ? "var(--paper)" : color, stroke: color, "stroke-width": 1.2 }));
    }
    for (const v of levels) g.append(svg("line", { class: "limit", x1: L, x2: W - R, y1: Y(v.value), y2: Y(v.value) }), label(`${v.name} ${format(v.value)}`, L + 6, Y(v.value) - 5, "start"));
    g.append(svg("line", { class: "now", x1: X(end[0]), x2: W - R, y1: Y(end[4]), y2: Y(end[4]) }), svg("rect", { x: W - R + 3, y: Y(end[4]) - 11, width: R - 5, height: 22, rx: 3, fill: "var(--ink)" }));
    const price = label(format(end[4]), W - R / 2 + 1, Y(end[4]) + 5, "middle");
    price.setAttribute("class", "price");
    g.append(price);
    for (const m of marks) {
      const x = X(m.bar), y = Y(m.price), s = m.buy ? 1 : -1;
      g.append(svg("path", { d: `M${x} ${y}L${x - 7} ${y + 13 * s}H${x + 7}Z`, fill: m.buy ? "var(--green)" : "var(--s2)", stroke: "var(--paper)", "stroke-width": 1.5 }));
    }
    const hair = svg("line", { class: "hair", y1: T, y2: height - B, visibility: "hidden" });
    g.append(hair);
    const box = el("div", { class: "chart" }, g), t = tip(box);
    let at = end[0];
    function go(k) {
      at = Math.min(Math.max(k, 0), N - 1);
      const b = by.get(at);
      if (!b) return out();
      hair.setAttribute("x1", X(at)); hair.setAttribute("x2", X(at)); hair.setAttribute("visibility", "visible");
      t.show(X(at), 8, clock(at), [...["Open", "High", "Low", "Close"].map((name, i) => ({ name, value: format(b[i + 1]) })), ...marks.filter((m) => m.bar === at).map((m) => ({ name: m.text, value: format(m.price), color: m.buy ? "var(--green)" : "var(--s2)" }))]);
    }
    function out() { hair.setAttribute("visibility", "hidden"); t.hide(); }
    g.addEventListener("pointermove", (e) => { const r = g.getBoundingClientRect(); go(Math.floor((((e.clientX - r.left) / r.width) * W - L) / slot)); });
    g.addEventListener("pointerleave", out);
    g.addEventListener("blur", out);
    g.addEventListener("focus", () => go(at));
    g.addEventListener("keydown", (e) => { const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (by) { go(at + by); e.preventDefault(); } });
    const keys = el("p", { class: "small quiet" }, el("span", { class: "tri buy" }, "Bot buys"), el("span", { class: "tri sell" }, "Bot sells"), "Hollow bar: price went up. Full bar: price went down.");
    return figure(title, about, [box, keys], table);
  }

  /** Upright bars from zero. `bars`: [{label, value, name}]. Blue above zero, red below, and the sign in every label. */
  function columns({ title, about, bars, format, short = format, height = 230, every = 1, count = false, unit = "" }) {
    const L = 78, R = 10, T = 14, B = 30, n = Math.max(bars.length, 1);
    let low = Math.min(0, ...bars.map((b) => b.value)), high = Math.max(0, ...bars.map((b) => b.value));
    if (low === high) high = 1;
    const Y = (v) => T + (1 - (v - low) / (high - low)) * (height - T - B), slot = (W - L - R) / n, w = Math.min(24, Math.max(slot - 2, 1));
    const g = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "group", "aria-label": title });
    for (const v of ticks(low, high, 4)) g.append(svg("line", { class: v === 0 ? "zero" : "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v) }), label(short(v), L - 10, Y(v) + 4, "end"));
    const box = el("div", { class: "chart" }), t = tip(box);
    bars.forEach((b, k) => {
      const x = L + slot * (k + 0.5) - w / 2, y0 = Y(0), y1 = Y(b.value), h = Math.abs(y1 - y0), r = Math.min(4, w / 2, h);
      const up = b.value >= 0, d = up ? `M${x} ${y0}V${y1 + r}Q${x} ${y1} ${x + r} ${y1}H${x + w - r}Q${x + w} ${y1} ${x + w} ${y1 + r}V${y0}Z` : `M${x} ${y0}V${y1 - r}Q${x} ${y1} ${x + r} ${y1}H${x + w - r}Q${x + w} ${y1} ${x + w} ${y1 - r}V${y0}Z`;
      const show = () => t.show(x + w / 2, Math.min(y0, y1) / height * box.clientHeight - 10, b.name || b.label, [{ name: unit, value: format(b.value), color: b.color || (up ? "var(--blue)" : "var(--red)") }]);
      const mark = svg("g", { class: "bar", tabindex: n > 80 ? null : "0", role: "img", "aria-label": `${b.name || b.label}: ${format(b.value)}` },
        svg("rect", { x: L + slot * k, y: T, width: slot, height: height - T - B, fill: "transparent" }), svg("path", { d, fill: b.color || (count || up ? "var(--blue)" : "var(--red)") }));
      mark.addEventListener("pointerenter", show); mark.addEventListener("focus", show);
      mark.addEventListener("pointerleave", t.hide); mark.addEventListener("blur", t.hide);
      g.append(mark);
      if (k % every === 0) g.append(label(b.label, L + slot * (k + 0.5), height - 8, "middle"));
    });
    box.prepend(g);
    return figure(title, about, box, grid(["", unit || "Value"], bars.map((b) => [b.name || b.label, format(b.value)])));
  }

  /** One lying bar for each name, from a common zero, with its number beside it. Reads as a table by itself. */
  function rows({ title, about, rows: list, format, note = "" }) {
    const low = Math.min(0, ...list.map((r) => r.value)), high = Math.max(0, ...list.map((r) => r.value)), all = high - low || 1, zero = (-low / all) * 100;
    const line = (r) => el("tr", {}, el("th", { scope: "row" }, r.name), el("td", { "aria-hidden": "true" }, el("i", {}, el("b", { class: r.value < 0 ? "back" : null, style: r.value < 0 ? { right: `${100 - zero}%`, width: `${(-r.value / all) * 100}%` } : { left: `${zero}%`, width: `${(r.value / all) * 100}%` } }))), el("td", { class: "n" }, format(r.value)), note ? el("td", { class: "n quiet" }, r.note) : null);
    const table = (x) => el("table", { class: "rows" }, el("tbody", {}, x.map(line)));
    return el("figure", {}, el("figcaption", {}, el("b", {}, title), about ? [el("br"), el("span", { class: "quiet" }, about)] : null), table(list.length > 26 ? [...list.slice(0, 8), ...list.slice(-8)] : list),
      list.length > 26 ? el("details", { class: "small" }, el("summary", {}, `Show all ${list.length}`), table(list)) : null);
  }

  function date(iso) {
    const [y, m, d] = iso.split("-").map(Number);
    return `${d} ${["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1]} ${y}`;
  }

  return { el, lines, candles, columns, rows, figure, grid, date, ticks };
})();
