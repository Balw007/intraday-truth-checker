"use strict";
/* The pages: which one is shown, what is asked from the program, and every page apart from that of a test. */
(() => {
  const { el, lines, candles, grid, date } = Charts;
  const { ORDER, add, cap, each, facts, figures, loss, lossOf, none, num, p, pct, plain, rs, table, td, verdict, when, words, yes } = Show;
  const page = document.getElementById("page"), notice = document.getElementById("notice"), jobBox = document.getElementById("job"), banner = document.getElementById("banner"), nav = document.getElementById("nav");
  const PAGES = [["Today", [["live", "Live"], ["days", "Past days"], ["fills", "Real against tested"]]], ["Tests", [["tests", "All strategies"], ["new", "New test"], ["compare", "Compare"], ["log", "Every test"], ["costs", "What a trade costs"]]], ["Records", [["data", "Prices"], ["records", "Audit trail"], ["check", "Self-check"], ["settings", "Settings"], ["help", "Help"]]]];
  let state = null, lost = 0, shown = "", job = 0;

  // --- talking to the program ---------------------------------------------------------------------
  async function ask(url, body) {
    const r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const x = await r.json();
    if (!r.ok) throw new Error(x.error || `error ${r.status}`);
    return x;
  }
  const get = (what) => ask(`/api/${what}`);
  async function act(what, body, after) {
    notice.replaceChildren();
    try { const x = await ask(`/do/${what}`, body); await look(); if (after) after(x); return x; } catch (e) { say(e.message); return null; }
  }
  function say(text, kind = "bad") { notice.replaceChildren(el("div", { class: `note ${kind}` }, p(cap(text)))); notice.scrollIntoView({ block: "nearest" }); }
  const button = (text, onclick, cls = "", more = {}) => el("button", { type: "button", class: `do ${cls}`, onclick, ...more }, text);
  const test = (kind, body) => act(kind, body, () => window.scrollTo(0, 0));
  const busy = () => state && ["running", "cancelling"].includes(state.job.state);

  // --- live ---------------------------------------------------------------------------------------
  const time = (bar) => { const m = 555 + 5 * bar; return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`; };
  const EVENTS = { order: "Order placed", filled: "Bought or sold", closed: "Closed", stopped: "Stopped for the day", missed: "Missed", refused: "Not traded" };
  function strip(steps, last) {
    // no later price proves that the very last bar has ended, and nothing is traded in it
    const by = new Map(steps.map((s) => [s.bar, s.bar === 74 ? { ...s, late: 0 } : s]));
    const cells = [...Array(75).keys()].map((b) => { const s = by.get(b); return el("i", { class: s ? (s.late ? "late" : "ok") : b < last ? "off" : null, title: `${time(b)}: ${s ? (s.late ? `${s.late} shares came too late` : `worked out ${num(s.seconds)} s after the bar`) : b < last ? "the program was not running" : "still to come"}` }); });
    return [el("div", { class: "day-strip", role: "img", "aria-label": `${steps.length} of 75 five-minute bars followed` }, cells), el("p", { class: "small quiet" }, [["var(--blue)", "followed"], ["var(--s2)", "some shares came too late"], ["var(--red)", "program was not running"]].map(([c, t]) => el("span", { class: "key", style: { "--c": c } }, t)))];
  }
  // the chart stays the same piece of the page while everything around it is drawn anew
  const chart = el("section", { "aria-label": "Price chart" });
  let share = "", drawn = "";
  const bar = (hhmm) => { const [h, m] = hhmm.split(":").map(Number); return (h * 60 + m - 555) / 5; };
  function busiest(rows) {
    const held = rows.flatMap((a) => a.held), done = rows.flatMap((a) => a.trades), last = (x, k) => [...x].sort((a, b) => a[k].localeCompare(b[k])).pop();
    return (last(held, "from") || last(done, "to") || {}).stock || "";
  }
  async function draw() {
    const rows = state.today.accounts || [];
    let c;
    try {
      let name = share || busiest(rows);
      if (!name) { const { shares } = await get("chart"); name = shares.includes("RELIANCE") ? "RELIANCE" : shares[0] || ""; }
      if (!name) return chart.replaceChildren();
      c = await get(`chart?stock=${encodeURIComponent(name)}`);
    } catch (e) { return chart.replaceChildren(el("h2", {}, "Price chart"), p(cap(e.message))); }
    const same = c.day === state.today.day, mine = same ? rows.flatMap((a) => a.trades.filter((t) => t.stock === c.stock).map((t) => ({ ...t, a: a.title }))) : [], held = same ? rows.flatMap((a) => a.held.filter((h) => h.stock === c.stock).map((h) => ({ ...h, a: a.title }))) : [];
    const now = JSON.stringify([c, mine, held, share]);
    if (now === drawn) return undefined;
    drawn = now;
    const pick = el("select", { id: "share", onchange: (e) => { share = e.target.value; e.target.blur(); draw(); } }, el("option", { value: "" }, "Where the bot traded last"), c.shares.map((s) => el("option", { value: s }, s)));
    pick.value = share;
    const open = chart.querySelector("details[open]") !== null, head = [el("h2", {}, "Price chart"), el("div", { class: "row" }, el("label", { for: "share" }, "Share"), pick)];
    if (!c.bars.length) return chart.replaceChildren(...head, p(c.problem ? cap(c.problem) : `No prices of ${c.stock} yet today. The first ones come a little after 09:15.`));
    const buys = (x) => x.side === "buy", marks = [...mine.flatMap((t) => [{ bar: bar(t.from), price: t.entry, buy: buys(t), text: `${t.a}: ${buys(t) ? "bought" : "sold short"} ${t.shares}` }, { bar: bar(t.to), price: t.exit, buy: !buys(t), text: `${t.a}: ${buys(t) ? "sold" : "bought back"}, ${t.reason}, ${rs(t.net, 0, true)}` }]), ...held.map((h) => ({ bar: bar(h.from), price: h.entry, buy: buys(h), text: `${h.a}: ${buys(h) ? "bought" : "sold short"} ${h.shares}, still open` }))];
    const levels = held.length === 1 ? [["Stop", held[0].stop], ["Target", held[0].target]].filter(([, v]) => v !== null).map(([name, value]) => ({ name, value })) : [];
    const list = grid(["Strategy", "Side", "From", "Price", "To", "Price", "Result"], [...mine.map((t) => [t.a, cap(t.side), t.from, num(t.entry, 2), t.to, num(t.exit, 2), rs(t.net, 0, true)]), ...held.map((h) => [h.a, cap(h.side), h.from, num(h.entry, 2), "open", num(h.last, 2), rs(h.now, 0, true)])]);
    const trades = mine.length + held.length;
    chart.replaceChildren(...head, candles({ title: `${c.stock}, ${date(c.day)}`, about: `Real prices up to ${c.until}, in bars of five minutes. ${trades ? `The bot traded it ${trades === 1 ? "once" : `${trades} times`}.` : "The bot has not traded it."}`.replace("Real", state.practice && !state.replay ? "Invented" : "Real"), bars: c.bars, marks, levels, format: (v) => num(v, 2), clock: time, table: trades ? list : null }), c.problem ? p(`${cap(c.problem)}. These are the last prices that came.`) : "");
    if (open && chart.querySelector("details")) chart.querySelector("details").open = true;
    return undefined;
  }
  function accounts(rows) {
    return table(["Strategy", "Why it is followed", "Trades closed", "Result so far", "Open now", "In the market"], rows.map((a) => el("tr", {}, el("th", { scope: "row" }, a.title, el("div", { class: "quiet small" }, words(a.values))), el("td", {}, a.status === "observation" ? "Watched only" : "Forward test"), td(num(a.trades.length)), td(rs(a.net, 0, true), loss(a.net)), td(rs(a.open_now, 0, true), loss(a.open_now)), td(num(a.held.length)))), { words: 2 });
  }
  async function live() {
    const t = state.today, rows = t.accounts || [], out = [el("h1", {}, "Live"), el("p", { class: "lead" }, `${cap(t.status)}.`)];
    if (t.problems && t.problems.length) out.push(el("div", { class: "note" }, t.problems.map((x) => p(cap(x)))));
    let d = null;
    try { d = t.day ? await get(`day/${t.day}`) : null; } catch { d = null; }
    if (d) out.push(el("h3", {}, `${date(d.day)}, bar by bar`), strip(d.steps, t.bars || 0));
    out.push(chart);
    draw();
    if (rows.length) {
      const total = rows.reduce((a, x) => a + x.net + x.open_now, 0);
      out.push(p(`Each strategy trades with Rs ${plain(rows[0].capital)} of pretend money of its own. All of them together stand at ${rs(total, 0, true)} today.`), accounts(rows));
      const held = rows.flatMap((a) => a.held.map((h) => ({ ...h, a: a.title })));
      if (held.length) out.push(el("h2", {}, "In the market now"), table(["Share", "Strategy", "Side", "Since", "Shares", "Price paid", "Last price", "Stop", "Target", "Result now"], held.map((h) => el("tr", {}, el("th", { scope: "row" }, h.stock), el("td", {}, h.a), el("td", { class: "tight" }, cap(h.side)), el("td", {}, h.from), td(num(h.shares)), td(num(h.entry, 2)), td(num(h.last, 2)), td(num(h.stop, 2)), td(num(h.target, 2)), td(rs(h.now, 0, true), loss(h.now)))), { words: 4 }));
      if (d) out.push(el("h2", {}, "What happened"), events(d));
    } else if (t.following && t.following.length) out.push(p(`These strategies are followed: ${t.following.map((x) => x.title).join(", ")}. Nothing has been traded in this session yet.`));
    if (!t.following || !t.following.length) out.push(el("a", { class: "do", href: "#settings" }, "Choose strategies to follow"));
    if (t.blocked && Object.keys(t.blocked).length) out.push(el("details", {}, el("summary", {}, `${Object.keys(t.blocked).length} shares are left out today`), facts(Object.entries(t.blocked))));
    out.push(p({ toString: () => "" }), el("p", { class: "quiet small" }, "Pretend money only. This program has no connection to any broker and cannot place a real order."));
    return out;
  }
  function events(d) {
    const titles = Object.fromEntries(d.accounts.map((a) => [a.id, a.title]));
    const rows = Object.entries(d.events).flatMap(([k, v]) => v.filter((e) => e.what !== "order").map((e) => ({ ...e, a: titles[k] }))).sort((a, b) => b.bar - a.bar).slice(0, 300);
    if (!rows.length) return p("Nothing yet.");
    return table(["Bar", "Strategy", "", "Share", "Detail"], rows.map((e) => el("tr", {}, el("th", { scope: "row" }, time(e.bar)), el("td", {}, e.a), el("td", {}, EVENTS[e.what] || cap(e.what)), el("td", {}, e.stock), el("td", {}, e.what === "filled" ? `${e.detail}` : cap(e.detail)))), { words: 9 });
  }

  async function days() {
    const j = await get("journal"), closed = j.days.filter((d) => d.closed), out = [el("h1", {}, "Past days"), el("p", { class: "lead" }, "What the pretend accounts did on days this program followed. The record is written while things happen and never changed afterwards.")];
    if (j.forward) out.push(ahead(j.forward));
    if (!closed.length) return [...out, p("No day is finished yet. Leave the program open during a session, from before 09:15 to after 15:30.")];
    const names = {};
    for (const d of closed) for (const [k, a] of Object.entries(d.accounts)) names[k] = a.title;
    const old = [...closed].reverse(), ids = Object.keys(names);
    const rows = ids.map((k) => ({ k, name: names[k], days: old.filter((d) => d.accounts[k]), sum: old.reduce((s, d) => s + (d.accounts[k] ? d.accounts[k].net : 0), 0) })).sort((a, b) => b.sum - a.sum);
    out.push(table(["Strategy", "Days", "Trades", "Best day", "Worst day", "All days together"], rows.map((r) => { const n = r.days.map((d) => d.accounts[r.k].net); return el("tr", {}, el("th", { scope: "row" }, r.name), td(num(n.length)), td(num(r.days.reduce((s, d) => s + d.accounts[r.k].trades, 0))), td(rs(Math.max(...n), 0, true), loss(Math.max(...n))), td(rs(Math.min(...n), 0, true), loss(Math.min(...n))), td(rs(r.sum, 0, true), loss(r.sum))); })));
    if (closed.length >= 5) {
      const total = add(old.map((d) => Object.values(d.accounts).reduce((s, a) => s + a.net, 0)));
      out.push(lines({ title: "All accounts together", about: "Profit or loss since the first followed day, after costs.", days: old.map((d) => d.day), series: [{ name: "All accounts", color: "var(--s1)", values: total }], format: (v) => rs(v, 0, true), height: 230 }));
    } else out.push(p({ toString: () => "" }), el("p", { class: "quiet" }, `${closed.length === 1 ? "One day says" : `${closed.length} days say`} nothing about a strategy. A test on future days needs 250.`));
    out.push(el("h2", {}, "Day by day"), table(["Day", "Bars followed", "Trades", "All accounts", "Worked out again next morning", ""], j.days.map((d) => {
      const a = Object.values(d.accounts), sum = a.reduce((s, x) => s + x.net, 0), c = d.checked, diff = c ? Object.values(c.from_final_prices).reduce((x, y) => x + y, 0) - Object.values(c.as_recorded).reduce((x, y) => x + y, 0) : null;
      return el("tr", {}, el("th", { scope: "row" }, el("a", { href: `#day/${d.day}` }, date(d.day))), td(d.closed ? num(d.bars) : "–"), td(num(a.reduce((s, x) => s + x.trades, 0))), td(d.closed ? rs(sum, 0, true) : "not finished", d.closed ? loss(sum) : "quiet"), td(c ? (Math.abs(diff) < 1 ? "the same" : `${rs(diff, 0, true)} different`) : "not yet"), el("td", { class: "quiet" }, d.note));
    })));
    return out;
  }
  function ahead(f) {
    return el("div", { class: "note" }, p(`The forward test of ${f.rules.map((r) => r.title).join(", ")} runs since ${date(f.planned_on)}. ${f.past} of ${f.sessions} sessions are over, ${f.followed} of them were followed. ${f.missed > f.may_miss ? "Too many were missed, so it will not be valid." : `At most ${f.may_miss} may be missed.`} There is no result before the last day.`), f.ends && f.past >= f.sessions ? button("Work out the result", () => test("end_ahead", {})) : null);
  }
  async function day(name) {
    const d = await get(`day/${name}`), out = [el("p", {}, el("a", { href: "#days" }, "All days")), el("h1", {}, date(d.day))];
    out.push(strip(d.steps, 75));
    if (d.closed) {
      if (d.closed.note) out.push(el("div", { class: "note" }, p(cap(d.closed.note))));
      out.push(accounts(d.closed.accounts));
      const all = d.closed.accounts.flatMap((a) => a.trades.map((t) => ({ ...t, a: a.title })));
      out.push(el("h2", {}, "Trades"), all.length ? table(["Share", "Strategy", "Side", "From", "To", "Ended by", "Shares", "Price in", "Price out", "Before costs", "Costs", "Left"], all.map((t) => { const fees = t.slippage + Object.values(t.charges).reduce((a, b) => a + b, 0); return el("tr", {}, el("th", { scope: "row" }, t.stock), el("td", {}, t.a), el("td", { class: "tight" }, cap(t.side)), el("td", {}, t.from), el("td", {}, t.to), el("td", {}, cap(t.reason)), td(num(t.shares)), td(num(t.entry, 2)), td(num(t.exit, 2)), td(rs(t.before_costs, 0, true), loss(t.before_costs)), td(rs(fees)), td(rs(t.net, 0, true), loss(t.net))); }), { words: 6 }) : p("No trades."));
    } else out.push(p("This day is not finished yet."));
    out.push(el("h2", {}, "As it happened"), events(d));
    return out;
  }
  async function fills() {
    const { quality: q } = await get("journal"), out = [el("h1", {}, "Real against tested"), el("p", { class: "lead" }, "Do followed days go the way the tests assume? This says nothing about whether a strategy earns money. It says whether the tests can be believed.")];
    if (!q) return [...out, p("There is nothing to compare yet. The first followed day will show here.")];
    if (q.days < q.enough) out.push(el("div", { class: "note" }, p(`${q.days} of about ${q.enough} days are there. With so few the figures can still be chance.`)));
    out.push(facts([
      ["Bars followed", `${num(q.bars_followed)} of ${num(q.bars_possible)} (${pct(q.bars_followed / q.bars_possible, 0, false)})`], ["Days that broke off and were finished later", num(q.broke_off)],
      ...Object.entries(q.missed_signals).map(([k, v]) => [`Signals missed because ${k}`, num(v)]), ["Different orders filled", num(q.entries)],
      q.entries ? ["Price moved against an order in the minute before it", `${rs(each(q.delay_bps), 2, true)} for each Rs ${plain(ORDER)}${none(q.delay_error_bps) ? "" : `, give or take ${rs(each(2 * q.delay_error_bps), 2)}`}`] : null,
      q.entries ? ["The tests assume", `${rs(each(q.delay_assumed_bps), 2, true)}`] : null,
    ]));
    if (q.checked.length) out.push(el("h2", {}, "Worked out again from the final prices"), p("The exchange's prices are sometimes corrected overnight. Every followed day is worked out once more the next morning. The record stays as it was."), table(["Day", "As recorded", "From the final prices", "Difference"], [...q.checked].reverse().map((c) => el("tr", {}, el("th", { scope: "row" }, date(c.day)), td(rs(c.as_recorded, 0, true)), td(rs(c.from_final_prices, 0, true)), td(rs(c.from_final_prices - c.as_recorded, 0, true))))));
    return out;
  }

  // --- tests --------------------------------------------------------------------------------------
  async function tests() {
    const o = await get("overview"), done = o.strategies.filter((s) => s.test), out = [el("h1", {}, "All strategies")];
    const count = (v) => done.filter((s) => s.test.verdict === v).length, worth = count("WORTH PAPER TRADING"), no = count("REJECTED");
    out.push(el("p", { class: "lead" }, !done.length ? "Nothing has been tested on this PC yet." : worth ? `${worth} of ${done.length} tested strategies held up on days nobody had seen.` : no === done.length ? `None of the ${done.length} tested strategies earns its costs. Do not trade any of them.` : `None of the ${done.length} tested strategies is worth trading so far. ${no} are rejected, ${done.length - no} not proven.`));
    if (o.forward) out.push(ahead(o.forward));
    if (done.length) {
      const most = Math.max(...done.flatMap((s) => [Math.abs(s.test.before_bps || 0), (s.test.slippage_bps || 0) + (s.test.charges_bps || 0)])), W = 74, zero = 22;
      out.push(p(`What an average order of Rs ${plain(ORDER)} earns before costs, and what the order costs. A strategy needs a blue bar that is longer than the grey one. For each strategy the setting that looks best in hindsight is shown.`), el("p", { class: "small" }, el("span", { class: "key", style: { "--c": "var(--blue)" } }, "Earned before costs"), el("span", { class: "key", style: { "--c": "#a9b3c6" } }, "Costs")));
      out.push(el("div", { class: "overview" }, table(["Strategy", "", "Earned", "Costs", "Left", "Verdict"], o.strategies.map((s) => {
        const t = s.test;
        if (!t || none(t.after_bps)) return el("tr", {}, el("th", { scope: "row" }, t ? el("a", { href: `#test/${t.id}` }, s.title) : s.title, el("div", { class: "quiet small" }, s.own ? "Your own" : cap(s.kind))), el("td", { class: "quiet" }, t ? "It hardly traded" : "Not tested with the present prices and program"), td("–"), td("–"), td("–"), el("td", {}, t ? verdict(t.verdict) : el("a", { href: `#new/${s.id}` }, "Test it")));
        const cost = t.slippage_bps + t.charges_bps, w = (x) => `${(Math.abs(x) / most) * W}%`;
        const bar = (x, cls) => el("i", {}, el("b", { class: `${cls}${x < 0 ? " back" : ""}`, style: x < 0 ? { right: `${100 - zero}%`, width: `min(${w(x)}, ${zero}%)` } : { left: `${zero}%`, width: w(x) } }));
        return el("tr", {}, el("th", { scope: "row" }, el("a", { href: `#test/${t.id}` }, s.title), el("div", { class: "quiet small" }, s.own ? "Your own" : cap(s.kind || "machine learning"))),
          el("td", {}, el("div", { class: "pair", "aria-hidden": "true" }, bar(t.before_bps, "earned"), bar(cost, "cost"))), td(rs(each(t.before_bps), 0, true), lossOf(each(t.before_bps))), td(rs(each(cost))), td(rs(each(t.after_bps), 0, true), lossOf(each(t.after_bps))), el("td", {}, verdict(t.verdict), stale(t) ? el("div", { class: "quiet small" }, `${stale(t)}, test again`) : null));
      }), { words: [0, 1, 5] })));
    } else out.push(p("Prices have to be there first. Then every strategy of the program can be tested in a few minutes."), el("div", { class: "row" }, el("a", { class: "do", href: "#data" }, "Look at the prices"), el("a", { class: "do second", href: "#new" }, "Test a strategy")));
    if (Object.keys(o.broken).length) out.push(el("h3", {}, "Files that cannot be read"), facts(Object.entries(o.broken)));
    out.push(el("h2", {}, "How far things are"), facts([
      ["Prices", o.dataset ? el("a", { href: "#data" }, o.dataset) : "none yet"], ["Broker", o.broker === "unknown" ? ["not named; ", el("a", { href: "#settings" }, "name it"), " so that a good verdict becomes possible"] : o.broker],
      ["Settings tried on these days, all together", `${num(o.tried)}.${o.tried_elsewhere ? ` ${num(o.tried_elsewhere)} of them in other folders of the program on this PC.` : ""} The more are tried, the better the best one has to be.`],
      [`The locked year ${o.locked.year}`, o.locked.opened_on ? `was opened on ${date(o.locked.opened_on)}` : `not opened by this program; it can be opened once${o.locked.seen ? `. The results of ${o.locked.seen} older strategies in it were known before it was locked, so they cannot use it` : ""}`], ["Test on future days", o.forward ? `running, ${o.forward.past} of ${o.forward.sessions} sessions over` : "none running"],
    ]));
    return out;
  }

  /** Why a result is not about the program, prices and charges in use, or nothing. */
  const stale = (t) => [t.other_prices && "older prices", t.other_charges && "other charges", t.again && "older program"].filter(Boolean).map((x, k) => (k ? x : cap(x))).join(", ");

  async function one(id) {
    const d = await get(`experiment/${id}`);
    if (!d.result) return [el("h1", {}, d.plan.strategy.title), p(d.short.state === "failed" ? `This test ended with an error: ${d.short.error}` : "This test never finished. Its settings still count as tried."), button("Run it again", () => test("test", { strategy: d.plan.strategy.id }), "", { disabled: busy() }), el("h2", {}, "The rule"), el("ul", { class: "plain" }, d.words.map((w) => el("li", {}, w)))];
    d.trades = await get(`trades/${id}/${d.result.measures.trades.trades > 0 ? "walk" : "best"}`);
    const out = Show.test(d, true).flat(9);
    const at = out.findIndex((x) => x && x.id === "results");
    out.splice(at, 0, el("div", { class: "row" }, el("a", { class: "do", href: `/report/${id}.html` }, "Save as one file"), button("Run again and compare", () => test("test", { strategy: d.plan.strategy.id, again: true }), "second", { disabled: busy() }), el("button", { type: "button", class: "do second", onclick: () => window.print() }, "Print")));
    if (d.locked_year.may) out.splice(at + 1, 0, once("Open the locked year", `The locked year ${d.plan.sessions[1].slice(0, 4) * 1 + 1} can be opened once. Afterwards it can prove nothing for any other strategy, so name all that should use it now: at most three, and they share the 5% that chance may reach.`, "holdout", id, d.locked_year.together));
    if (d.future_days.may) out.splice(at + 1, 0, once("Start a test on future days", "One such test can start in a calendar year. It takes 250 sessions, cannot be stopped early and uses exactly this setting. At most three strategies can be named together; they share the 5% that chance may reach.", "plan_ahead", id, d.future_days.together));
    const kinds = out.find((x) => x && x.id === "kinds");
    if (kinds) kinds.append(p(`Looking counts as ${Object.keys(d.result.years).length ? "about 17" : "several"} more tries for this strategy and all others.`), button("Show the results by kind of day", () => test("look", { experiment: id }), "second", { disabled: busy() }));
    return out;
  }
  function once(title, about, what, id, others) {
    const more = others.map((e) => el("input", { type: "checkbox", value: e.id }));
    const ok = el("input", { type: "checkbox" }), go = button(title, () => test(what, { experiments: [id, ...more.filter((x) => x.checked).map((x) => x.value)], sure: "yes, once" }), "", { disabled: true });
    const check = () => { go.disabled = !ok.checked || busy() || more.filter((x) => x.checked).length > 2; };
    [ok, ...more].forEach((x) => x.addEventListener("change", check));
    return el("div", { class: "note good" }, p(about), more.length ? p("Together with this one:") : p("No other strategy has got this far, so this one would stand alone."), more.map((x, k) => el("label", { class: "choice" }, x, el("span", {}, others[k].title))),
      el("div", { class: "row" }, el("label", {}, ok, "I understand that this can be done only once"), go));
  }

  async function fresh(name) {
    const [s, o] = await Promise.all([get("strategies"), get("overview")]), out = [el("h1", {}, "New test"), el("p", { class: "lead" }, "Choose a strategy. It is tested with every setting listed in its file, on prices from 2022 to 2025, with the costs of each day.")];
    if (state.practice) return [...out, el("div", { class: "note" }, p("This is a practice day. Tests are done in the real program."))];
    const tested = Object.fromEntries(o.strategies.filter((x) => x.test).map((x) => [x.id, x.test])), all = [...s.strategies, { id: "predictor", title: "Predictor in front of the shipped rules", about: "A model that looks at every signal of the shipped strategies and lets only the promising ones through. It is trained again each quarter, on the past only.", settings: 4, words: [], kind: "machine learning" }, { id: "trained", title: "Model trained on prices alone", about: "Learns from past prices which shares rise or fall until 15:00, and trades only if it expects more than the costs. It is trained again each quarter, on the past only.", settings: 4, words: [], kind: "machine learning" }];
    const info = el("div"), go = button("Start the test", () => { const c = pick(); if (c) act("test", { strategy: c.id, note: note.value }, () => { location.hash = "#tests"; }); }, "", { disabled: busy() || !o.dataset });
    const note = el("input", { type: "text", id: "note", maxlength: 300, size: 48 });
    const pick = () => { const c = page.querySelector("input[name=strategy]:checked"); return c ? all.find((x) => x.id === c.value) : null; };
    function draw() {
      const c = pick();
      if (!c) return;
      const t = tested[c.id];
      info.replaceChildren(el("h2", {}, c.title), p(c.about), c.words.length ? el("ul", { class: "plain" }, c.words.map((w) => el("li", {}, w))) : null || "", c.text ? el("details", {}, el("summary", {}, "The strategy file"), el("pre", {}, c.text)) : "",
        t && stale(t) ? p("It was tested before (", el("a", { href: `#test/${t.id}` }, "see the result"), `), but: ${stale(t).toLowerCase()}. ${t.again && !t.other_prices && !t.other_charges ? "Tested again it keeps its tries." : `A new test adds ${c.settings} ${c.settings === 1 ? "try" : "tries"}.`}`) : t ? p("It was tested already with these prices and charges: ", el("a", { href: `#test/${t.id}` }, "see the result"), ". Testing it again gives the same numbers.") : p(`This adds ${c.settings} ${c.settings === 1 ? "try" : "tries"} to the ${num(o.tried)} on record. Every further try raises the bar for all of them, so test ideas you have a reason for.`));
    }
    out.push(el("div", { role: "radiogroup", "aria-label": "Strategy" }, all.map((x) => el("label", { class: "choice" }, el("input", { type: "radio", name: "strategy", value: x.id, checked: x.id === name, onchange: draw }), el("span", {}, x.title, tested[x.id] ? [" ", verdict(tested[x.id].verdict)] : null, el("small", {}, `${x.own ? "Your own. " : ""}${cap(x.kind)}. ${x.settings} ${x.settings === 1 ? "setting" : "settings"}.`))))), info,
      el("div", { class: "row" }, el("label", { for: "note" }, "Why do you expect this to work? (kept with the test)"), note), el("div", { class: "row" }, go, o.dataset ? null : el("span", {}, "There are no prices yet. ", el("a", { href: "#data" }, "Get them first"))), el("h2", {}, "Write your own"), write(s));
    setTimeout(draw);
    return out;
  }
  const TEMPLATE = `schema: 1
id: my_first_idea
version: 1
title: My first idea
family: my_first_idea
kind: momentum
about: >
  Say here why this should work, before you test it.
params:
  bars: {value: 6, min: 2, max: 20, try: [6, 12], about: "bars of the average"}
  reward: {value: 2, min: 0.5, max: 5, about: "target as a multiple of the risk"}
let:
  risk: 2 * true_range(20)
entry:
  from: "10:00"
  until: "14:00"
  long: close > vwap and close > highest(prev(high, 1), bars)
  short: close < vwap and close < lowest(prev(low, 1), bars)
exit:
  stop_distance: risk
  target_distance: reward * risk
`;
  function write(s) {
    const text = el("textarea", { class: "code", spellcheck: "false", "aria-label": "Strategy file" }), told = el("div", { role: "status" });
    text.value = TEMPLATE;
    async function check(then) {
      told.replaceChildren();
      try {
        const d = await ask("/do/check", { text: text.value });
        told.replaceChildren(el("div", { class: "note good" }, p(`This can be tested. It has ${d.settings} ${d.settings === 1 ? "setting" : "settings"} and looks back ${d.warm_up} sessions. Read whether it says what you mean:`), el("ul", { class: "plain" }, d.words.map((w) => el("li", {}, w)))));
        if (then) await then();
      } catch (e) { told.replaceChildren(el("div", { class: "note bad" }, p(cap(e.message)))); }
    }
    return [p("A strategy is a short text, not a program. It only knows bars that have ended, so it cannot look into the future."), el("details", {}, el("summary", {}, "Open the editor"), text, el("div", { class: "row" }, button("Check the text", () => check(), "second"), button("Save it to my strategies", () => check(async () => { const d = await ask("/do/save", { text: text.value }); say(`${d.title} is saved in the folder my_strategies.`, "good"); location.hash = `#new/${d.id}`; render(true); }))), told),
      el("details", {}, el("summary", {}, "All words a strategy can use"), facts([...Object.entries(s.fields), ...Object.entries(s.functions).map(([k, f]) => [`${k}(${f.takes.map((t) => ({ number: "x", condition: "condition", count: "n" }[t] || t)).join(", ")})`, f.about])].map(([k, v]) => [el("code", {}, k), v])))];
  }

  async function compare(query) {
    const all = (await get("experiments")).filter((e) => e.state === "done"), ids = (query || "").split(",").filter(Boolean), out = [el("h1", {}, "Compare")];
    out.push(el("p", { class: "lead" }, "Two to six tests side by side, each with the setting that looks best in hindsight."));
    if (all.length < 2) return [...out, p("At least two finished tests are needed.")];
    const boxes = all.map((e) => el("label", { class: "choice" }, el("input", { type: "checkbox", value: e.id, checked: ids.includes(e.id) }), el("span", {}, e.title, " ", verdict(e.verdict), el("small", {}, `${e.id}, prices ${e.dataset}, broker ${e.broker === "unknown" ? "not named" : e.broker}`))));
    out.push(el("details", { open: ids.length < 2 }, el("summary", {}, "Choose tests"), boxes, el("div", { class: "row" }, button("Compare them", () => { const c = boxes.map((b) => b.firstChild).filter((x) => x.checked).map((x) => x.value); if (c.length < 2 || c.length > 6) say("Choose two to six tests."); else location.hash = `#compare/${c.join(",")}`; }))));
    if (ids.length < 2) return out;
    const c = await get(`compare?ids=${ids.join(",")}`), color = (k) => `var(--s${k + 1})`;
    out.push(table(["", "Verdict", "Trades", "Before costs", "After costs", "A year", "Sharpe", "Largest fall", "Profitable trades", "Checks passed"], c.tests.map((e) => el("tr", {}, el("th", { scope: "row" }, el("a", { href: `#test/${e.id}` }, e.title)), el("td", {}, verdict(e.verdict)), td(num(e.trades)), td(rs(each(e.before_bps), 2, true), loss(e.before_bps)), td(rs(each(e.after_bps), 2, true), loss(e.after_bps)), td(pct(e.a_year), loss(e.a_year)), td(num(e.sharpe, 2)), td(pct(-e.largest_fall)), td(pct(e.win_rate, 0, false)), td(`${e.passed} of ${e.checks}`))), { words: 2 }));
    if (!c.same_days) out.push(p("These tests are about different days, so their lines cannot be laid over each other."));
    else if (c.days.length) {
      out.push(lines({ title: "Profit or loss since the first day", about: "After costs, as a part of the capital.", days: c.days, series: c.tests.map((e, k) => ({ name: e.title, color: color(k), values: add(c.series[e.id].map((x) => x * 1e-7)) })), format: (v) => pct(v), short: (v) => pct(v, 0), height: 340 }));
      out.push(el("h2", {}, "Do they lose on the same days?"), p("1 means always together, 0 means nothing in common. Strategies that move together do not protect each other."), table(["", ...c.tests.map((e) => e.title)], c.tests.map((e, a) => el("tr", {}, el("th", { scope: "row" }, e.title), c.correlation[a].map((x) => td(num(x, 2)))))));
      out.push(el("h2", {}, "All of them in one account"));
      if (c.together) {
        const t = c.together, name = Object.fromEntries(c.tests.map((e) => [e.id, e.title]));
        out.push(p("Their orders compete for the same money. Choosing which ones to combine is one more try, so this proves nothing for any of them."), table(["", "A year", "Largest fall", "Worst day"], [...t.rules.map((k) => el("tr", {}, el("th", { scope: "row" }, name[k]), td(pct(t.alone[k].a_year), loss(t.alone[k].a_year)), td(pct(-t.alone[k].largest_fall)), td(pct(t.alone[k].worst_day)))), el("tr", { class: "chosen" }, el("th", { scope: "row" }, "Together"), td(pct(t.together.a_year), loss(t.together.a_year)), td(pct(-t.together.largest_fall)), td(pct(t.together.worst_day)))]),
          facts([["Trades", num(t.together.trades)], ["Most money used at one moment", pct(t.together.most_money_used, 0, false)], ["Days on which all of them lost", pct(t.days_all_lost, 0, false)], ["Money by industry", Object.entries(t.industries).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${pct(v, 0, false)}`).join(", ")]]));
      } else out.push(p("Not worked out yet. It counts as one more try."), button("Put them in one account", () => test("joint", { experiments: ids }), "second", { disabled: busy() }));
    }
    return out;
  }

  async function log() {
    const all = await get("experiments");
    const newest = {};
    all.forEach((e) => { if (e.state === "done" && !newest[e.strategy]) newest[e.strategy] = e.id; });
    return [el("h1", {}, "Every test"), el("p", { class: "lead" }, "Everything that was ever tested here, also what failed or was cancelled. Nothing can be deleted."), all.length ? table(["Test", "Started", "Settings", "Tried until then", "State", "Verdict then", "Verdict now"], all.map((e) => el("tr", {}, el("th", { scope: "row" }, el("a", { href: `#test/${e.id}` }, e.title), el("div", { class: "quiet small" }, `${e.id}, version ${e.version}, prices ${e.dataset}`)), el("td", {}, when(e.at)), td(num(e.settings)), td(num(e.tried)), el("td", {}, e.state === "done" ? "Finished" : cap(e.state)), el("td", {}, e.then ? verdict(e.then) : "–"), el("td", {}, e.verdict ? [verdict(e.verdict), newest[e.strategy] !== e.id ? el("div", { class: "quiet small" }, "There is a newer test") : stale(e) ? el("div", { class: "quiet small" }, `${stale(e)}, test again`) : null] : e.error || "–"))), { words: 2 }) : p("Nothing yet.")];
  }

  const RATE = { stt_sell: "Securities transaction tax, on the sale", txn_nse: "Exchange charge, both sides", sebi: "SEBI fee, both sides", stamp_buy: "Stamp duty, on the purchase", gst: "GST, on brokerage, exchange charge and SEBI fee", gst_on_sebi_fee: "GST is also due on the SEBI fee (1 = yes)" };
  async function costs() {
    const s = await get("settings"), out = [el("h1", {}, "What a trade costs"), el("p", { class: "lead" }, "Buying and selling again on the same day, at today's rates. The price has to move this far before anything is earned.")], told = el("div");
    const price = el("input", { type: "text", id: "price", inputmode: "decimal", size: 9, value: "1000" }), shares = el("input", { type: "text", id: "shares", inputmode: "numeric", size: 7, value: "50" });
    const side = el("select", { id: "side" }, el("option", { value: "buy" }, "Buy first"), el("option", { value: "sell short" }, "Sell short first")), broker = el("select", { id: "with" }, s.brokers.map((b) => el("option", { value: b.id }, b.title)));
    broker.value = s.broker === s.unknown ? "zerodha" : s.broker;
    async function work() {
      try {
        const c = await get(`costs?price=${encodeURIComponent(price.value.replace(/,/g, ""))}&shares=${encodeURIComponent(shares.value.replace(/,/g, ""))}&side=${encodeURIComponent(side.value)}&broker=${broker.value}`);
        const fees = Object.values(c.charges).reduce((a, b) => a + b, 0), usual = c.slippage ? c.slippage.by_time["10:15 to 15:00"] : null, slip = usual ? ((usual.enter + usual.leave) / 1e4) * c.value : 0, all = fees + slip;
        told.replaceChildren(el("table", { class: "sum" }, el("caption", { class: "small quiet", style: { "text-align": "left" } }, `${num(c.shares)} shares at Rs ${num(c.price, 2)}, an order of ${rs(c.value)}`), el("tbody", {}, [...Object.entries(c.charges).map(([k, v]) => [Show.FEES[k] || k, v]), ["Slippage in and out, as usual around midday", slip], ["Together", all]].map(([k, v]) => el("tr", {}, el("th", { scope: "row" }, k), td(rs(v, 2)))))),
          p(`The price has to move ${pct(all / c.value, 2, false)}, that is about ${rs((all / c.value) * c.price, 2)} a share, before the first rupee is earned. Charges alone need ${c.move === null ? "more than the price can give" : `${rs(c.move, 2)} a share`}.`), c.value < 20000 ? el("div", { class: "note" }, p("A small order pays a much larger part of its value, because brokerage has a least or fixed amount.")) : "");
        rates.replaceChildren(slippage(c.slippage), el("h2", {}, "Every rate and where it was read"), table(["Rate", "From", "Part of the value", "Read at", "Check again by"], c.rates.map((r) => el("tr", {}, el("th", { scope: "row" }, RATE[r.name] || r.name), el("td", { class: "tight" }, date(r.from)), td(r.name === "gst_on_sebi_fee" ? r.value : `${num(Number(r.value) * 100, r.name === "gst" ? 0 : 5)}%`), el("td", {}, el("a", { href: r.source, target: "_blank", rel: "noreferrer noopener" }, r.status === "VERIFIED" ? "the exchange or regulator" : "a second-hand source")), el("td", { class: "tight" }, date(r.check_by)))), { words: [0, 1, 3, 4] }));
      } catch (e) { told.replaceChildren(el("div", { class: "note bad" }, p(cap(e.message)))); }
    }
    const rates = el("div");
    for (const x of [price, shares, side, broker]) x.addEventListener("change", work);
    out.push(el("div", { class: "row" }, el("label", { for: "price" }, "Price"), price, el("label", { for: "shares" }, "Shares"), shares, side, broker), told, rates);
    await work();
    return out;
  }
  function slippage(s) {
    if (!s) return "";
    return el("div", {}, el("h2", {}, "Usual slippage by time of day"), p(`Middle value of all shares in your prices, for an order of ${rs(s.order)}, one way. A stop that is hit costs much more than an order placed calmly.`), table(["Time", "Order after a signal", "Planned exit", "Stop"], Object.entries(s.by_time).map(([k, v]) => el("tr", {}, el("th", { scope: "row" }, k), ...["enter", "leave", "stop"].map((x) => td(rs((v[x] / 1e4) * s.order, 2)))))));
  }

  // --- records ------------------------------------------------------------------------------------
  async function data() {
    const d = await get("data"), m = d.datasets.find((x) => !x.error), have = d.files.filter((f) => f.bars), out = [el("h1", {}, "Prices")];
    out.push(el("p", { class: "lead" }, m ? `Tests use ${Object.keys(m.stocks).length} shares from ${date(d.plan.development[0])} to ${date(d.plan.development[1])}. That is ${pct(m.coverage.share, 0, false)} of the Nifty 50 as it was on each day. ${d.plan.holdout[0].slice(0, 4)} is here too, but locked.` : "There are no prices on this PC yet."));
    if (m && m.coverage.share < 0.95) out.push(el("div", { class: "note" }, p(`The missing part matters. Shares that did badly leave the index, and leaving them out flatters every result. ${d.files.filter((f) => !f.events_checked).length} shares wait for a check of their splits, bonuses and demergers before a test may use them.`)));
    out.push(el("div", { class: "row" }, button("Download new prices", () => test("prices", {}), "", { disabled: busy() || state.practice }), button("Download the shares that are not checked yet", () => test("prices", { mode: "all" }), "second", { disabled: busy() || state.practice }), button("Use one-minute prices", () => test("prices", { mode: "minutes" }), "second", { disabled: busy() || state.practice })), p("One-minute prices show what the minute between a signal and its order really cost, instead of an estimate. The first download takes about half an hour and makes new tests necessary."), el("p", { class: "quiet small" }, "Prices come from the public pages of Upstox, without an account. They are for you only: do not pass them on."));
    if (m) {
      out.push(el("h2", {}, "The dataset in use"), facts([["Name", `${m.id}. The name is a fingerprint of the contents: other prices get another name.`], ["Made", when(m.made)], ["For tests", `${num(m.sessions.development)} sessions, ${date(d.plan.development[0])} to ${date(d.plan.development[1])}`], ["Locked", `${num(m.sessions.holdout)} sessions, ${date(d.plan.holdout[0])} to ${date(d.plan.holdout[1])}. ${m.findings_on_later_days ? `${m.findings_on_later_days} findings on these days are locked too.` : ""}`], ["Bars", m.late_prices ? "five minutes, with the price one minute into each bar" : "five minutes"], ["List of index members", m.stock_list_status === "VERIFIED" ? "confirmed" : "from second-hand sources, not confirmed by the exchange's own files"], ["Never available", Object.entries(m.coverage.never_available).map(([k, v]) => `${k}: ${v}`).join("; ") || "–"]]));
      out.push(el("h3", {}, "What the checks found"), m.problems.length ? el("details", {}, el("summary", {}, `${num(m.problems.length)} findings, none hidden`), table(["Share", "Finding", "What was done", "How often"], m.problems.map((x) => el("tr", {}, el("th", { scope: "row" }, x.symbol), el("td", {}, cap(x.what), x.days.length ? el("div", { class: "quiet small" }, x.days.slice(0, 6).map(date).join(", ") + (x.days.length > 6 ? " and more" : "")) : null), el("td", {}, { block: "Share left out", stop: "No trading from there on that day", warn: "Only noted" }[x.level]), td(num(x.count)))), { words: 3 })) : p("Nothing."));
      if (Object.keys(m.left_out).length) out.push(el("h3", {}, "Left out"), facts(Object.entries(m.left_out)));
    }
    for (const x of d.datasets.filter((y) => y.error)) out.push(el("div", { class: "note bad" }, p(`${x.id}: ${x.error}`)));
    out.push(el("h2", {}, "Share by share"), p(`${have.length} of ${d.files.length} shares that were in the index at some time since 2022 are on this PC.`), table(["Share", "Industry", "In the index", "Prices", "Bars", "Days missing", "Splits and bonuses"], d.files.map((f) => el("tr", {}, el("th", { scope: "row" }, f.symbol, el("div", { class: "quiet small" }, f.name)), el("td", {}, f.industry), el("td", {}, f.member_from || f.member_to ? `${f.member_from ? `from ${date(f.member_from)}` : ""} ${f.member_to ? `until ${date(f.member_to)}` : ""}` : "all the time"), el("td", {}, f.first ? `${date(f.first)} to ${date(f.last)}` : "–"), td(num(f.bars)), td(f.bars ? num(f.absent.length) : "–"), el("td", {}, f.events_checked ? "checked" : "not checked yet"))), { words: [0, 1, 2, 3, 6] }));
    return out;
  }

  async function records() {
    const r = await get("records"), out = [el("h1", {}, "Audit trail"), el("p", { class: "lead" }, "Every row carries the fingerprint of the row before it. If a row were changed or taken out, all later ones would no longer fit, and the program would say so.")];
    out.push(el("div", { class: "row" }, button("Check everything now", () => test("verify", {}), "", { disabled: busy() })));
    if (state.job.kind === "verify" && state.job.state === "done") { const d = state.job.done; out.push(el("div", { class: `note ${d.problems.length ? "bad" : "good"}` }, p(`${num(d.rows)} rows, ${num(d.datasets)} datasets and ${num(d.files)} files with trades were compared with their fingerprints. ${d.problems.length ? "Something does not fit:" : "Everything fits."}`), d.problems.map((x) => p(x)))); }
    for (const b of r.books) {
      const find = el("input", { type: "text", "aria-label": `Search in ${b.title}`, placeholder: "Search" }), body = el("tbody");
      const draw = () => { const w = find.value.toLowerCase(); body.replaceChildren(...b.lines.filter((x) => `${x.kind} ${x.text}`.toLowerCase().includes(w)).slice(0, 120).map((x) => el("tr", {}, el("th", { scope: "row", class: "n" }, num(x.n)), el("td", {}, when(x.at)), el("td", {}, cap(x.kind)), el("td", {}, x.text), el("td", { class: "hash" }, x.hash)))); };
      find.addEventListener("input", draw); draw();
      out.push(el("h2", {}, b.title), b.rows ? [p(`${num(b.rows)} rows. Newest fingerprint: `, el("span", { class: "hash" }, b.head)), b.restarted.length ? p(`Its second copy outside this folder was started again on ${b.restarted.map((x) => date(x.slice(0, 10))).join(" and ")}, as it is on another PC. Rows that were removed before that could not have been noticed.`) : null, el("div", { class: "row" }, find), el("div", { class: "wide small" }, el("table", {}, el("thead", {}, el("tr", {}, ["Row", "When", "Kind", "What", "Fingerprint"].map((h) => el("th", { scope: "col" }, h)))), body))] : p("Empty so far."));
    }
    out.push(el("h2", {}, "Program and settings"), facts([["Program", `${r.software.program}, code ${r.software.code}`], ["Python and numpy", `${r.software.python}, ${r.software.numpy}`], ...Object.entries(r.settings).map(([k, v]) => [k, el("span", { class: "hash" }, v)])]));
    return out;
  }

  async function check() {
    const { measured: m } = await get("records"), out = [el("h1", {}, "Self-check"), el("p", { class: "lead" }, "Can this program be fooled? It is tested on invented markets where the truth is known, and with strategies built to cheat it.")];
    out.push(el("div", { class: "row" }, button("Run the self-check now", () => test("selfcheck", {}), "", { disabled: busy() || state.practice }), el("span", { class: "quiet" }, "Takes several minutes.")));
    if (m.selfcheck) {
      const c = m.selfcheck.cases, bad = c.filter((x) => !x.passed);
      out.push(el("div", { class: `note ${bad.length ? "bad" : "good"}` }, p(`${c.length - bad.length} of ${c.length} cases came out as they must, on ${date(m.selfcheck.at)} with code ${m.selfcheck.software.code}.${bad.length ? " Do not trust verdicts of this version." : ""}`)));
      for (const g of [...new Set(c.map((x) => x.group))]) out.push(el("h2", {}, g), table(["", "What must come out", "What came out", "As it must"], c.filter((x) => x.group === g).map((x) => el("tr", {}, el("th", { scope: "row" }, x.title), el("td", {}, x.expected), el("td", {}, cap(x.found)), el("td", {}, yes(x.passed)))), { words: 9 }));
    } else out.push(p("It has not run yet."));
    if (m.calibration) {
      const c = m.calibration;
      out.push(el("h2", {}, "How often does it err?"), p(`Rules that know nothing were run on the real prices of 2022 to 2025. Then the same rules were given a known profit before costs. The costs were about Rs ${plain(each(-c.rounds[0].after_costs_bps + c.rounds[0].before_costs_bps))} for each order of Rs ${plain(ORDER)}.`),
        table(["Profit planted before costs", "Rules", "Before costs", "After costs", "Pass every check", "Rejected"], c.rounds.map((r) => el("tr", {}, el("th", { scope: "row" }, r.planted_bps ? rs(each(r.planted_bps), 0, true) : "None"), td(num(r.rules)), td(rs(each(r.before_costs_bps), 2, true), loss(r.before_costs_bps)), td(rs(each(r.after_costs_bps), 2, true), loss(r.after_costs_bps)), td(pct(r.pass_every_check, 1, false)), td(pct(r.rejected, 1, false))))));
    }
    return out;
  }

  async function settings() {
    const s = await get("settings"), out = [el("h1", {}, "Settings")], broker = el("select", { id: "broker" }, el("option", { value: s.unknown }, "I have not decided"), s.brokers.map((b) => el("option", { value: b.id, selected: b.id === s.broker }, b.title)));
    broker.value = s.broker;
    const boxes = s.strategies.map((x) => el("label", { class: "choice" }, el("input", { type: "checkbox", value: x.id, checked: s.follow.includes(x.id) }), el("span", {}, x.title)));
    out.push(el("h2", {}, "Your broker"), p("Charges differ. As long as no broker is named, the cheapest plan is used, and no strategy can get the best verdict. A change makes new tests necessary."), el("div", { class: "row" }, el("label", { for: "broker" }, "Broker"), broker),
      table(["Broker", "Most per order", "Part of the order", "Least per order", "Read on"], s.brokers.map((b) => el("tr", {}, el("th", { scope: "row" }, el("a", { href: b.source, rel: "noreferrer noopener", target: "_blank" }, b.title)), td(`Rs ${b.flat}`), td(pct(Number(b.pct), 2, false)), td(`Rs ${b.min}`), td(date(b.read_on))))),
      el("h2", {}, "Strategies to follow with pretend money"), p("At most 12. They are watched on real prices to see whether live days go as the tests assume. Watching a rejected strategy does not make it better."), boxes,
      el("div", { class: "row" }, button("Save", () => act("settings", { broker: broker.value, follow: boxes.map((b) => b.firstChild).filter((x) => x.checked).map((x) => x.value) }, () => say("Saved. A change of the strategies counts from the next session.", "good")))),
      el("h2", {}, "The account every strategy is tested with"), facts([["Money every morning", rs(s.account.capital)], ["Most in one share", `${s.account.per_stock_pct}%`], ["Most in one industry", `${s.account.per_industry_pct}%`], ["Positions at the same time", num(s.account.max_positions)], ["Trades a day", num(s.account.max_trades_per_day)], ["Loss that ends the day", `${s.account.daily_loss_pct}%`]]), p("These stand in config/research.yaml. A change there makes every earlier result incomparable."));
    return out;
  }

  const HELP = [
    ["Rejected", "The strategy loses money or earns less than would be worth the trouble, and there is enough data to say so."],
    ["Not proven", "It may work or not. The data cannot tell, or a check was not passed. Treat it as not working."],
    ["Worth paper trading", "It passed every check, also on days nobody had seen. The next step is pretend money, not real money. It is no promise of profit."],
    ["Slippage", "The difference between the price you see and the price you get."], ["Before costs, after costs", "What the price moves alone would have brought, and what is left after slippage, brokerage, taxes and fees."],
    ["Honest account", "Settings are chosen on the past only and then trade the next quarter, twelve times in a row. Also called walk-forward."], ["Best in hindsight", "The setting that would have been best, chosen after seeing everything. It always looks better than what you would have got."],
    ["Locked year", "2026 was put away before any strategy was tested with this program. It can be opened once, for at most three strategies."], ["Test on future days", "The hardest test: 250 sessions that lie in the future when it is planned."],
    ["Sharpe ratio", "Average result divided by how much it goes up and down, for a year. Below 0 loses, above 1 is good, above 3 on past days is usually a mistake."], ["Largest fall", "The deepest loss from a high point of the account."], ["Tried", "Every setting that was ever tested. The best of a hundred worthless ones looks good, so each try makes the test stricter."],
    ["Closing price of a bar", "Prices are looked at in pieces of five minutes, called bars. A strategy only knows bars that have ended."],
  ];
  async function help() {
    return [el("h1", {}, "Help"), el("p", { class: "lead" }, "This program tests whether a day-trading rule for Indian shares would have earned money after all costs, and whether that was more than luck. It cannot place orders."),
      el("h2", {}, "How to use it"), el("ul", { class: "plain" }, ["All strategies shows what is known so far. Click on one to see why it was rejected or not.", "New test runs a strategy of the program or one you wrote yourself.", "Live follows chosen strategies during the session with pretend money. Leave the black window open from before 09:15 to after 15:30 and keep the PC on.", "If something looks wrong, close the black window and double-click SEND_HELP. It packs what is needed to find the reason."].map((x) => el("li", {}, x))),
      el("h2", {}, "Words"), facts(HELP), el("h2", {}, "What it cannot do"), el("ul", { class: "plain" }, ["Know the future. A strategy that worked can stop working tomorrow.", "Fill orders like the real exchange. Slippage is measured carefully, but only real orders would show it exactly.", "Say anything about shares it has no prices for, or about futures and options.", "Give advice. What you do with real money is your decision."].map((x) => el("li", {}, x))),
      p("The typeface is Anek Latin by Ek Type, Mumbai, under the SIL Open Font Licence.")];
  }

  // --- the frame ----------------------------------------------------------------------------------
  const ROUTES = { live, days, day, fills, tests, test: one, new: fresh, compare, log, costs, data, records, check, settings, help };
  function route() {
    const [name, ...rest] = decodeURIComponent(location.hash.replace(/^#\/?/, "")).split("/");
    return ROUTES[name] ? [name, rest.join("/")] : [state && state.practice ? "live" : "tests", ""];
  }
  async function render(quiet = false) {
    const [name, arg] = route(), key = `${name}/${arg}`, home = { day: "days", test: "tests" }[name] || name;
    for (const a of nav.querySelectorAll("a[data-page]")) { if (a.dataset.page === home) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
    try {
      const x = (await ROUTES[name](arg)).flat(9).filter((c) => c !== null && c !== undefined && c !== false);
      if (key !== route().join("/")) return;
      page.replaceChildren(...x);
    } catch (e) {
      page.replaceChildren(el("h1", {}, "This page cannot be shown"), p(cap(e.message)));
    }
    const h = page.querySelector("h1");
    document.title = `${h ? h.textContent : "Pages"} – Intraday Truth Checker`;
    if (!quiet) { if (shown) { document.getElementById("main").focus({ preventScroll: true }); window.scrollTo(0, 0); } notice.replaceChildren(); }
    shown = key;
  }
  function frame() {
    nav.replaceChildren(el("a", { class: "name", href: "#tests" }, "Intraday Truth Checker"), ...PAGES.map(([title, links]) => el("div", {}, el("h2", {}, title), el("ul", {}, links.map(([k, t]) => el("li", {}, el("a", { href: `#${k}`, "data-page": k }, t)))))), el("div", { class: "live", id: "live-line" }));
  }
  function jobs() {
    const j = state.job;
    if (j.state === "idle" || (j.state !== "running" && j.state !== "cancelling" && j.n !== job)) return jobBox.replaceChildren();
    job = j.n;
    if (busy()) {
      const bar = el("progress", { max: 1, value: j.part, "aria-label": "How far it is" });
      return jobBox.replaceChildren(el("div", { class: "job", role: "status" }, el("div", { class: "row" }, el("b", {}, j.title), button("Cancel", () => act("cancel", {}), "second")), bar, el("span", { class: "quiet" }, `${cap(j.text)}. ${j.kind === "test" ? "If you cancel, its settings still count as tried." : ""}`)));
    }
    const d = j.done || {}, close = button("Close", () => { job = -1; jobBox.replaceChildren(); }, "second");
    let what = `${j.title}: done.`;
    if (j.state === "done" && d.experiment) what = [`${j.title}: done. `, d.verdict ? verdict(d.verdict) : "", " ", el("a", { href: `#test/${d.experiment}` }, "See the result")];
    if (j.state === "done" && j.kind === "prices") what = `${Object.keys(d.shares).length} shares are up to date, dataset ${d.dataset}.${Object.keys(d.problems).length ? ` Problems: ${Object.entries(d.problems).map(([k, v]) => `${k}: ${v}`).join("; ")}` : ""}`;
    if (j.state === "done" && j.kind === "selfcheck") what = `Self-check: ${d.passed} of ${d.of} cases came out as they must.`;
    if (j.state === "cancelled") what = `${j.title}: cancelled. What was tried until then stays on record.`;
    jobBox.replaceChildren(el("div", { class: `note ${j.state === "failed" ? "bad" : "good"}` }, el("p", {}, j.state === "failed" ? `${j.title} did not finish. ${cap(j.error || "")}` : what), close));
  }
  async function look() {
    try {
      const before = state;
      state = await get("state");
      if (lost > 2) { notice.replaceChildren(); render(true); }
      lost = 0;
      banner.replaceChildren(...(state.practice ? [el("div", { class: "practice" }, state.demo ? state.demo : state.replay ? `Replay${state.today.day ? ` of ${state.today.day}` : ""}. Real prices of a day that is over, pretend money.` : "Practice day. All prices are invented and mean nothing.")] : []));
      const line = document.getElementById("live-line");
      if (line) line.replaceChildren(cap(state.today.status || ""));
      jobs();
      const changed = before && (before.job.n !== state.job.n || before.job.state !== state.job.state);
      if (changed && !["new", "settings"].includes(route()[0])) render(true);
      else if (route()[0] === "live" && before && JSON.stringify(before.today) !== JSON.stringify(state.today) && !page.contains(document.activeElement)) render(true);
    } catch {
      if (++lost === 3) say("The program does not answer. Its window was closed, or the PC was asleep. Your records are safe. Start it again with the START file, then reload this page.");
    }
  }
  frame();
  look().then(() => { render(); });
  window.addEventListener("hashchange", () => render());
  setInterval(() => { if (!document.hidden) look(); }, 2500);
  setInterval(() => { if (!document.hidden && state && route()[0] === "live") draw(); }, 5000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) look(); });
})();
