"use strict";
/* Stands in for the program in the demo: answers the pages from recorded results and lets the invented day pass, one bar in 2.5 seconds. */
(() => {
  const D = JSON.parse(document.getElementById("data").textContent), ALL = 75, BAR = 2500, START = 14;
  const NOTE = "Demo. On the pages under Today every price is invented. The test results are real: nine strategies and two trained models on NSE prices of 2022 to 2025.";
  let from = Date.now() - START * BAR;
  const now = () => Math.min(ALL, Math.floor((Date.now() - from) / BAR)), over = () => now() >= ALL;
  const clock = (bar) => { const m = 555 + 5 * bar; return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`; };
  function today() {
    const k = now(), s = D.bars_done[k - 1], full = Object.fromEntries(D.day.closed.accounts.map((a) => [a.id, a]));
    const accounts = s.map((a) => ({ ...full[a.id], ...a, trades: full[a.id].trades.slice(0, a.trades), waiting: [] }));
    return { day: D.day.day, stocks: Object.keys(D.shares).length, blocked: {}, problems: [], bars: k, accounts, following: D.following,
             status: over() ? "the invented day is over; reload this page to see it again" : `following an invented exchange, it is ${clock(k)}` };
  }
  function day() {
    const k = now();
    return { ...D.day, closed: over() ? D.day.closed : null, steps: D.day.steps.filter((x) => x.bar < k), events: Object.fromEntries(Object.entries(D.day.events).map(([a, v]) => [a, v.filter((e) => e.bar < k)])) };
  }
  function chart(stock) {
    const shares = Object.keys(D.shares), k = now();
    return stock ? { shares, stock, day: D.day.day, until: clock(k), problem: null, bars: D.shares[stock].filter((b) => b[0] < k) } : { shares };
  }
  function answer(url, body) {
    if (body) return [400, { error: "This is a demo, so nothing can be changed or tested here. Install the program to test your own ideas." }];
    const [path, query] = url.replace(/^\/api\//, "").split("?");
    if (path === "state") return [200, { ...D.state, demo: NOTE, today: today() }];
    if (path === "chart") return [200, chart(new URLSearchParams(query).get("stock"))];
    if (path === `day/${D.day.day}`) return [200, day()];
    if (path === "journal") return [200, over() ? D.journal : { ...D.journal, days: [] }];
    return path in D.pages ? [200, D.pages[path]] : [404, { error: "this page is not part of the demo" }];
  }
  window.fetch = async (url, how = {}) => { const [status, x] = answer(String(url), how.body); return { ok: status === 200, status, json: async () => JSON.parse(JSON.stringify(x)) }; };
})();
