"use strict";
/* How results of tests are shown, on the pages and in the report that can be saved as one file. */
const Show = (() => {
  const { el, lines, columns, rows: across, date } = Charts;
  const ORDER = 50000; // every order is about this large; results per trade are told in rupees of such an order
  const plain = (x, d = 0) => new Intl.NumberFormat("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d }).format(Math.abs(x));
  const none = (x) => x === null || x === undefined;
  const sign = (x, d, plus) => { const t = plain(x, d); return Number(t.replace(/[^\d.]/g, "")) === 0 ? "" : x < 0 ? "−" : plus ? "+" : ""; };
  const num = (x, d = 0) => (none(x) ? "–" : sign(x, d, false) + plain(x, d));
  const rs = (x, d = 0, plus = false) => (none(x) ? "–" : `${sign(x, d, plus)}Rs ${plain(x, d)}`);
  const pct = (x, d = 1, plus = true) => (none(x) ? "–" : `${sign(100 * x, d, plus)}${plain(100 * x, d)}%`);
  const each = (bps) => (none(bps) ? null : (bps * ORDER) / 1e4);
  const words = (v) => Object.entries(v || {}).map(([k, x]) => `${k} ${num(x, x % 1 ? 2 : 0)}`).join(", ") || "no settings";
  const when = (iso) => { const t = new Date(iso); return `${date(new Date(t.getTime() + 330 * 60000).toISOString().slice(0, 10))}, ${new Date(t.getTime() + 330 * 60000).toISOString().slice(11, 16)}`; };
  const NAMES = { REJECTED: ["rejected", "Rejected"], INCONCLUSIVE: ["unclear", "Not proven"], "WORTH PAPER TRADING": ["worth", "Worth paper trading"] };
  const SIGNS = { rejected: "M2 2l8 8M10 2l-8 8", unclear: "M1.5 6h9", worth: "M1.5 6.5l3 3 6-7" };

  function mark(kind) {
    const NS = "http://www.w3.org/2000/svg", s = document.createElementNS(NS, "svg"), p = document.createElementNS(NS, "path");
    s.setAttribute("viewBox", "0 0 12 12"); s.setAttribute("aria-hidden", "true");
    for (const [k, v] of Object.entries({ d: SIGNS[kind], fill: "none", stroke: "currentColor", "stroke-width": 2.2, "stroke-linecap": "round" })) p.setAttribute(k, v);
    s.append(p);
    return s;
  }
  function verdict(v, extra = "") {
    const [cls, name] = NAMES[v] || ["unclear", v];
    return el("span", { class: `verdict ${cls} ${extra}` }, mark(cls), name);
  }
  const yes = (ok) => el("span", { class: `verdict ${ok ? "worth" : "rejected"}` }, mark(ok ? "worth" : "rejected"), ok ? "Yes" : "No");
  const loss = (x) => (!none(x) && x < 0 ? "loss" : null);
  const lossOf = (rupees, d = 0) => (none(rupees) || Math.round(rupees * 10 ** d) >= 0 ? null : "loss"); // no red ink for "Rs 0"
  const td = (x, cls = null) => el("td", { class: ["n", cls].filter(Boolean).join(" ") }, x);
  const p = (...x) => el("p", {}, ...x);

  function table(head, rows, { cls = null, words: left = 1 } = {}) {
    return el("div", { class: "wide" }, el("table", { class: cls }, el("thead", {}, el("tr", {}, head.map((h, k) => el("th", { scope: "col", class: (Array.isArray(left) ? !left.includes(k) : k >= left) ? "n" : null }, h)))), el("tbody", {}, rows)));
  }
  function facts(rows) {
    return el("div", { class: "wide" }, el("table", { class: "facts" }, el("tbody", {}, rows.filter(Boolean).map(([k, v]) => el("tr", {}, el("th", { scope: "row" }, k), el("td", {}, v))))));
  }
  function figures(rows) {
    return el("ul", { class: "figures" }, rows.map(([value, name]) => el("li", {}, el("b", { class: String(value).startsWith("−") ? "loss" : null }, value), el("span", {}, name))));
  }

  /** What one order of Rs 50,000 earned, what it cost and what was left, written like a sum. */
  function sum(t) {
    const rows = [["Earned before costs", t.before_costs_bps], ["Slippage: a worse price than the one seen", -t.slippage_bps], ["Brokerage, taxes and fees", -t.charges_bps], [t.expectancy_bps < 0 ? "Lost per trade" : "Left per trade", t.expectancy_bps]];
    return el("table", { class: "sum" }, el("caption", { class: "small quiet", style: { "text-align": "left" } }, `Average of ${num(t.trades)} trades, for an order of Rs ${plain(ORDER)}`),
      el("tbody", {}, rows.map(([k, v]) => el("tr", {}, el("th", { scope: "row" }, k), td(rs(each(v), 2, true), loss(v))))));
  }

  const add = (xs) => { let s = 0; return xs.map((x) => (s += x)); };
  const fall = (xs) => { let top = 0; return xs.map((x) => { top = Math.max(top, x); return x - top; }); };

  function results(d) {
    const r = d.result, days = d.days, t = d.trades, hind = r.in_hindsight, traded = r.measures.trades.trades > 0;
    const out = [el("h2", { id: "results" }, "Results")];
    out.push(traded
      ? p("The honest account changes its setting every quarter, using only what was known before that quarter. The setting that looks best in hindsight is shown beside it. It was chosen after the fact, so it flatters.")
      : p("At the start of every quarter the program looked for a setting that had earned money until then. There was never one, so the honest account did not trade at all. What follows is the setting that looks best in hindsight, which is the kindest possible view."));
    const m = traded ? r.measures : hind, first = days.length - r.walk_series.length;
    out.push(figures([[pct(m.days.a_year), "a year, of the capital"], [num(m.trades.trades), "trades"], [pct(m.trades.win_rate, 0, false), "of trades with a profit"], [none(m.days.sharpe) ? "–" : num(m.days.sharpe, 2), "Sharpe ratio"], [pct(-m.days.largest_fall), "largest fall"]]));
    const cap = t.capital, zero = days.map(() => 0), gross = [...zero], net = [...zero], at = new Map(days.map((x, i) => [x, i]));
    for (const [k, [a, b]] of Object.entries(t.by_day)) if (at.has(k)) { gross[at.get(k)] = a; net[at.get(k)] = b; }
    const series = [{ name: "Before costs", color: "var(--s1)", values: add(gross) }, { name: "After costs", color: "var(--s4)", values: add(net) }];
    const about = traded ? "The honest account, setting chosen again each quarter" : `Setting that looks best in hindsight: ${words(r.final.values)}`;
    out.push(lines({ title: `Profit or loss since the first day`, about: `${about}. The account has Rs ${plain(cap)} every morning, whatever happened the day before, so losses can add up to more than that.`, days, series, format: (v) => rs(v, 0, true), short: (v) => num(v) }));
    if (traded) {
      const walk = days.map((_, i) => (i < first ? 0 : r.walk_series[i - first] * 1e-7 * cap)), best = d.final_series.map((x) => x * 1e-7 * cap);
      out.push(lines({ title: "Honest choice against hindsight", about: "After costs. The distance between the lines is what choosing settings afterwards pretends.", days, series: [{ name: "Chosen beforehand", color: "var(--s1)", values: add(walk) }, { name: "Best in hindsight", color: "var(--s2)", values: add(best) }], format: (v) => rs(v, 0, true), short: (v) => num(v) }));
    }
    const line = traded ? days.map((_, i) => (i < first ? 0 : r.walk_series[i - first] * 1e-7)) : d.final_series.map((x) => x * 1e-7);
    out.push(lines({ title: "How far below its best day the account was", about: "After costs, as a part of the capital.", days, series: [{ name: "Fall", color: "var(--s4)", values: fall(add(line)) }], format: (v) => pct(v), short: (v) => pct(v, 0), height: 190, area: true }));
    const months = {};
    days.forEach((x, i) => { months[x.slice(0, 7)] = (months[x.slice(0, 7)] || 0) + line[i]; });
    out.push(columns({ title: "Month by month", about: "After costs, as a part of the capital.", bars: Object.entries(months).map(([k, v]) => ({ label: k.slice(5) === "01" || k === days[0].slice(0, 7) ? k.slice(0, 4) : "", name: date(`${k}-01`).slice(2), value: v })), format: (v) => pct(v, 2), short: (v) => pct(v, 1), unit: "in the month" }));
    out.push(...spread(t));
    const stocks = {};
    const s = t.columns.indexOf("stock"), w = t.columns.indexOf("net");
    for (const x of t.rows) { const q = (stocks[x[s]] = stocks[x[s]] || [0, 0]); q[0]++; q[1] += Number(x[w]); }
    const by = Object.entries(stocks).sort((a, b) => b[1][1] - a[1][1]);
    out.push(across({ title: "By share", about: "Sum of all trades after costs, best to worst, and the number of trades.", rows: by.map(([k, v]) => ({ name: k, value: v[1], note: `${num(v[0])} trades` })), format: (v) => rs(v, 0, true), note: true }));
    out.push(el("h3", {}, "Where the costs come from"), costs(m), el("h3", {}, "Every setting that was tried"), settings(d));
    return out;
  }

  function spread(t) {
    const k = t.columns.indexOf("net bps of value"), step = 25, most = 250, bins = {};
    for (const x of t.rows) { const v = Math.max(-most, Math.min(most - 1e-6, Number(x[k]))); const b = Math.floor(v / step) * step; bins[b] = (bins[b] || 0) + 1; }
    const bars = [];
    for (let b = -most; b < most; b += step) bars.push({ label: b % 100 === 0 ? rs(each(b)) : "", name: b === -most ? `lost more than ${rs(each(most - step))}` : b === most - step ? `won more than ${rs(each(most - step))}` : `${rs(each(b), 0, true)} to ${rs(each(b + step), 0, true)}`, value: bins[b] || 0, color: b < 0 ? "var(--red)" : "var(--blue)" });
    return [columns({ title: "How single trades ended", about: `Number of trades by result after costs, for an order of Rs ${plain(ORDER)}. ${Object.entries(t.reasons).slice(0, 4).map(([r, n]) => `${num((100 * n) / t.rows.length)}% ended by ${r}`).join(", ")}.`, bars, format: (v) => num(v), count: true, unit: "trades" })];
  }

  const RATES = { stt_sell: "securities transaction tax", txn_nse: "exchange charges", sebi: "SEBI fee", stamp_buy: "stamp duty", gst: "GST", gst_on_sebi_fee: "whether GST is due on the SEBI fee" };
  const FEES = { brokerage: "Brokerage", stt: "Securities transaction tax", exchange: "Exchange charges", sebi: "SEBI fee", stamp: "Stamp duty", gst: "GST" };
  function costs(m) {
    const t = m.trades, size = t.slippage ? (each(t.slippage_bps) * t.trades) / t.slippage : 1; // orders are a little smaller than Rs 50,000
    const all = { "Slippage": t.slippage, ...Object.fromEntries(Object.entries(m.charges).map(([k, v]) => [FEES[k] || k, v])) }, total = Object.values(all).reduce((a, b) => a + b, 0);
    return table(["", "All trades", `Order of Rs ${plain(ORDER)}`, "Part of the costs"], [...Object.entries(all).map(([k, v]) => el("tr", {}, el("th", { scope: "row" }, k), td(rs(v)), td(rs((v / t.trades) * size, 2)), td(pct(v / total, 0, false)))),
      el("tr", {}, el("th", { scope: "row" }, "Together"), td(rs(total)), td(rs((total / t.trades) * size, 2)), td("100%"))]);
  }

  function settings(d) {
    const r = d.result;
    const left = r.settings.map((s) => s.expectancy_bps).filter((x) => !none(x)), won = left.filter((x) => x > 0).length;
    return [p(`${r.settings.length === 1 ? "One setting was" : `${r.settings.length} settings were`} tried. All of them are shown, and all count when luck is worked out.${left.length > 1 ? ` ${won} of ${left.length} had a profit after costs. From worst to best they ${Math.max(...left) < 0 ? "lost" : "made"} between ${rs(each(Math.min(...left)), 0, true)} and ${rs(each(Math.max(...left)), 0, true)} per trade. A good rule does not depend on one exact setting.` : ""}`),
      table(["Setting", "Trades", "Before costs", "After costs", "A year", "Sharpe", "Largest fall"], r.settings.map((s) => el("tr", { class: s.id === r.final.id ? "chosen" : null }, el("th", { scope: "row" }, words(s.values), s.id === r.final.id ? el("span", { class: "quiet" }, " (best in hindsight)") : null),
        td(num(s.trades)), td(rs(each(s.before_costs_bps), 2, true), loss(s.before_costs_bps)), td(rs(each(s.expectancy_bps), 2, true), loss(s.expectancy_bps)), td(pct(s.a_year), loss(s.a_year)), td(num(s.sharpe, 2)), td(pct(-s.largest_fall)))))];
  }

  function evidence(d) {
    const r = d.result, n = d.now, luck = d.luck_now, tried = luck.compared + luck.clear_losers + luck.by_number, o = r.for_information.overfitting;
    const out = [el("h2", { id: "evidence" }, "Checks"), p(`${n.checks.filter((c) => c.passed).length} of ${n.checks.length} checks passed. All of them have to be passed before days nobody has seen are used.`)];
    out.push(table(["Check", "Passed", "Found", "Needed", "Why it matters"], n.checks.map((c) => el("tr", {}, el("th", { scope: "row" }, c.title), el("td", {}, yes(c.passed)), el("td", {}, c.found), el("td", {}, c.needed), el("td", { class: "quiet" }, c.why))), { words: 9 }));
    out.push(el("h3", {}, "How luck is taken into account"),
      p(`Over all tests on record until today ${num(tried)} settings have been tried on these days. With so many tries the best one looks good by chance alone. Taken by itself, a worthless rule would reach a result like this in ${pct(luck.alone, 1, false)} of cases. Allowing for all tries it is ${pct(luck.corrected, 1, false)}. At most 5% is accepted.`));
    const part = (w) => { const i = d.days.indexOf(w.from), j = d.days.indexOf(w.to), first = d.days.length - r.walk_series.length; return r.walk_series.slice(i - first, j - first + 1).reduce((a, b) => a + b, 0) * 1e-7; };
    out.push(el("h3", {}, "Quarter by quarter"), r.walk.some((w) => w.id)
      ? [p("Only what was known before each quarter decided which setting traded in it. “None” means that no setting had earned money until then."), table(["Quarter", "Setting chosen beforehand", "Result"], r.walk.map((w) => el("tr", {}, el("th", { scope: "row" }, w.quarter), el("td", {}, w.id ? words(w.values) : "None"), td(w.id ? pct(part(w), 2) : "–", w.id ? loss(part(w)) : null))), { words: 2 })]
      : p(`Before each of the ${r.walk.length} quarters from ${r.walk[0].quarter} to ${r.walk[r.walk.length - 1].quarter} the program looked for a setting that had earned money until then. There was none, so nothing was traded.`));
    out.push(el("h3", {}, "Two more figures, only for information"), facts([
      ["Chance that the best setting of the past is below average later", o ? pct(o.probability, 0, false) : "needs at least two settings that trade"],
      ["Chance that the true Sharpe ratio is above zero, allowing for all tries", pct(r.for_information.deflated_sharpe, 1, false)],
    ]));
    if (d.unseen) out.push(el("h3", {}, d.unseen.where === "holdout result" ? "The locked year" : "The forward test"), p(d.unseen.judgement.summary), facts([["Days", `${date(d.unseen.sessions[0])} to ${date(d.unseen.sessions[1])}, ${d.unseen.sessions[2]} sessions`], ["Chance of this result by luck", pct(d.unseen.luck, 1, false)], ["A year", pct(d.unseen.days.a_year)], ...(d.unseen.taken_out.length ? [["Changed in the calendar since the plan", `${d.unseen.taken_out.map((x) => date(x)).join(", ")} no longer count as sessions`]] : [])]));
    else out.push(el("h3", {}, "Days nobody has looked at"), facts([["The locked year", d.locked_year.may ? "may be used for this strategy" : `Not for this strategy: ${d.locked_year.why}`], ["A test on future days", d.future_days.may ? "may be planned for this strategy" : `Not for this strategy: ${d.future_days.why}`]]));
    return out;
  }

  function risk(d) {
    const r = d.result, y = r.years, q = ["0.05", "0.25", "0.5", "0.75", "0.95"];
    const out = [el("h2", { id: "risk" }, "What if things were worse?"), p("The setting that looks best in hindsight, on the same days, with one thing changed at a time. None of this is a forecast.")];
    out.push(table(["", "A year", "Each trade", "Trades"], r.what_if.map((w) => el("tr", {}, el("th", { scope: "row" }, w.name, el("div", { class: "quiet small" }, w.shows)), td(pct(w.a_year), loss(w.a_year)), td(rs(each(w.bps), 2, true), loss(w.bps)), td(num(w.trades))))));
    out.push(el("h3", {}, "Possible years"), p(`${y.shows} It does not show: ${y.does_not_show.charAt(0).toLowerCase()}${y.does_not_show.slice(1)}`),
      table(["Out of 100 such years", "5 are below", "25 are below", "the middle one", "25 are above", "5 are above"], [
        el("tr", {}, el("th", { scope: "row" }, "Result of the year"), q.map((k) => td(pct(y.result[k]), loss(y.result[k])))),
        el("tr", {}, el("th", { scope: "row" }, "Largest fall within the year"), q.map((k) => td(pct(y.largest_fall[k], 1, false)))),
        el("tr", {}, el("th", { scope: "row" }, "Losing days in a row"), q.map((k) => td(num(y.losing_days_in_a_row[k])))),
      ]), p(`${num(100 * y.loses)} of 100 such years end with a loss.`));
    out.push(el("h3", {}, "By kind of day"));
    if (d.kinds) {
      out.push(p("Every kind was known before the first trade of the day. A rule kept only for its good kinds of days would be a new rule, so each line counts as one more try."),
        table(["", "Kind of day", "Sessions", "Each trade", "Different from other days?"], d.kinds.map((k, i) => el("tr", {}, el("th", { scope: "row" }, i && d.kinds[i - 1].question === k.question ? "" : cap(k.question)), el("td", {}, k.kind), td(num(k.sessions)), td(rs(each(k.bps), 2, true), loss(k.bps)), td(none(k.differs) ? "too few days" : k.differs <= 0.05 ? `yes (${pct(k.differs, 1, false)} by chance)` : "not more than by chance"))), { words: 2 }));
    } else out.push(el("div", { id: "kinds" }, p("Not looked at yet.")));
    return out;
  }
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  function trades(d, link) {
    const t = d.trades, out = [el("h2", { id: "trades" }, "Every trade")];
    if (t.closed) return [...out, p("The program shows every single trade with its prices. They are left out of the demo, because the prices may not be passed on.")];
    const size = 40, find = el("input", { type: "text", "aria-label": "Show only trades that contain", placeholder: "share, date or reason" }), body = el("tbody"), info = el("span", { class: "quiet" });
    let page = 0, by = 0, up = true, rows = t.rows;
    const numeric = t.columns.map((c) => /price|shares|costs|slippage|net/.test(c));
    const head = el("tr", {}, t.columns.map((c, k) => el("th", { scope: "col", class: numeric[k] ? "n" : null }, el("button", { type: "button", onclick: () => { up = by === k ? !up : true; by = k; page = 0; draw(); } }, cap(c)))));
    const older = el("button", { class: "do second", type: "button", onclick: () => { page--; draw(); } }, "Previous"), newer = el("button", { class: "do second", type: "button", onclick: () => { page++; draw(); } }, "Next");
    function draw() {
      const word = find.value.trim().toLowerCase();
      rows = word ? t.rows.filter((x) => x.join(" ").toLowerCase().includes(word)) : [...t.rows];
      rows.sort((a, b) => (numeric[by] ? a[by] - b[by] : String(a[by]).localeCompare(b[by])) * (up ? 1 : -1));
      const pages = Math.max(1, Math.ceil(rows.length / size));
      page = Math.min(Math.max(page, 0), pages - 1);
      body.replaceChildren(...rows.slice(page * size, (page + 1) * size).map((x) => el("tr", {}, x.map((c, k) => (numeric[k] ? td(num(Number(c), c.includes(".") ? (c.split(".")[1] || "").length : 0), /net/.test(t.columns[k]) ? loss(Number(c)) : null) : el("td", {}, k ? c : date(c)))))));
      info.replaceChildren(`${num(rows.length)} trades, page ${page + 1} of ${pages}`);
      older.disabled = page === 0; newer.disabled = page === pages - 1;
    }
    find.addEventListener("input", () => { page = 0; draw(); });
    draw();
    out.push(p(d.traded ? "Trades of the honest account." : "Trades of the setting that looks best in hindsight.", " Prices are the simulated ones, with slippage. Click on a heading to sort."), el("div", { class: "row" }, find, older, newer, info), el("div", { class: "wide small" }, el("table", {}, el("thead", {}, head), body)));
    if (link) out.push(el("div", { class: "row" }, Object.keys(d.result.files).map((f) => el("a", { class: "do second", href: `/files/${d.id}/${f}` }, f.includes("walk") ? "Save the honest account's trades (.csv)" : "Save the trades of the best setting (.csv)"))));
    return out;
  }

  function rule(d) {
    const s = d.plan.strategy;
    return [el("h2", { id: "rule" }, "The rule"), d.about ? p(d.about) : null, el("ul", { class: "plain" }, d.words.map((w) => el("li", {}, w))), el("details", {}, el("summary", {}, "The strategy file, word for word"), el("pre", {}, s.text))];
  }

  function basis(d) {
    const r = d.result, m = d.file || {}, a = d.plan, out = [el("h2", { id: "basis" }, "What this rests on")];
    const open = d.now.open_points, second = r.second_hand_rates;
    out.push(el("h3", {}, "Not confirmed yet"), open.length ? el("ul", { class: "plain" }, open.map((x) => el("li", {}, cap(x)))) : p("Nothing is open."), second.length ? p(`Not read at the exchange or the regulator, but in second-hand sources: ${second.map((x) => RATES[x] || x).join(", ")}.`) : null);
    out.push(el("h3", {}, "Assumptions"), el("ul", { class: "plain" }, [
      `The account has Rs ${plain(d.trades.capital)} every morning, holds nothing overnight and never borrows.`,
      "A signal is known when its five-minute bar has ended. The order is filled at the next price, never at the one that gave the signal.",
      "Slippage is measured from each share's own prices of the last 60 sessions, by time of day, and grows after lively bars.",
      "How far the price moves in the minute between signal and order is estimated, unless one-minute prices are used.",
      "An order takes at most 1% of what is usually traded in five minutes, so it does not move the price by much.",
      "If stop and target lie in the same bar, the stop counts.",
      "Shares that left the index and are missing in the data make every result look better than it was.",
    ].map((x) => el("li", {}, x))));
    out.push(el("h3", {}, "Data and repeatability"), facts([
      ["Prices", `${a.dataset}: ${m.stocks ? m.stocks.length : "?"} shares, five-minute bars`], ["Tested days", `${date(a.sessions[0])} to ${date(a.sessions[1])}, ${a.sessions[2]} sessions`],
      ["Part of the index in the data", pct(r.coverage, 0, false)], ["Charges of", `${a.charged_as || a.broker}${a.broker === "unknown" ? ", the cheapest plan, because no broker was named" : ""}`], ["Planned", when(a.at)], ["Finished", when(r.at)],
      ["Look-ahead check", `${num(r.look_ahead.decisions_compared)} decisions were the same without the days after them`],
      ["Program", `${r.software.program}, code ${r.software.code}, Python ${r.software.python}`], ["Random numbers start at", String(a.seed)], ["Row on record", el("span", { class: "hash" }, `${r.row}: ${r.hash}`)],
      ["Second copy of the record", d.restarted.length ? `started again on ${d.restarted.map((x) => date(x.slice(0, 10))).join(" and ")}; rows removed before that could not have been noticed` : "never interrupted"],
      ["Repeated", d.repeated.length ? d.repeated.map((x) => `${when(x.at)}: ${x.same ? "the same numbers" : "other numbers"}`).join("; ") : "not yet"],
    ]), m.stocks ? el("details", {}, el("summary", {}, "Which shares"), p(m.stocks.join(", ")), Object.keys(m.left_out || {}).length ? p(`Left out: ${Object.entries(m.left_out).map(([k, v]) => `${k} (${v})`).join("; ")}`) : null) : null);
    return out;
  }

  /** The whole page of one test. `d.trades`: columns of the honest account, or of the best setting if that never traded. */
  function test(d, link) {
    const s = d.plan.strategy, n = d.unseen ? d.unseen.judgement : d.now, hind = d.result.in_hindsight.trades;
    d.traded = d.result.measures.trades.trades > 0;
    const t = d.traded ? d.result.measures.trades : hind;
    return [el("h1", {}, s.title), el("p", {}, verdict(n.verdict, "big")), el("p", { class: "lead" }, n.summary),
      d.short.other_prices && !link ? el("div", { class: "note" }, p("There are newer prices than those of this test.")) : null,
      d.again ? el("div", { class: "note" }, p("Program or rules have changed since this test, so this verdict may not hold any more. Run the test again.")) : null,
      none(t.expectancy_bps) ? null : sum(t), d.traded || none(t.expectancy_bps) ? null : el("p", { class: "quiet small" }, "This is the setting that looks best in hindsight. The honest account never found a reason to trade."),
      el("h3", {}, "What to do now"), el("ul", { class: "plain" }, n.next.map((x) => el("li", {}, x))),
      el("p", { class: "small" }, [["results", "Results"], ["evidence", "Checks"], ["risk", "What if"], ["trades", "Trades"], ["rule", "Rule"], ["basis", "What this rests on"]].map(([k, v]) => [el("a", { href: `#${k}`, "data-jump": k }, v), "\u2003"])),
      results(d), evidence(d), risk(d), trades(d, link), rule(d), basis(d)];
  }

  document.addEventListener("click", (e) => {
    const a = e.target.closest("[data-jump]");
    if (a) { e.preventDefault(); const x = document.getElementById(a.dataset.jump); x.scrollIntoView(); x.setAttribute("tabindex", "-1"); x.focus({ preventScroll: true }); }
  });
  return { FEES, ORDER, add, cap, each, facts, figures, loss, lossOf, none, num, p, pct, plain, rs, sum, table, td, test, verdict, when, words, yes };
})();
