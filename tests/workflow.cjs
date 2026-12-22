const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ channel: "msedge" });
  const p = await b.newPage({ viewport: { width: 1360, height: 900 } });
  const errors = [];
  p.on("pageerror", (e) => {
    console.error(e);
    errors.push(e);
  });
  p.setDefaultTimeout(6000);
  const visible = (s) => p.locator(s).isVisible();
  const snap = async (name) => {
    if (process.env.BEQAS_SCREENSHOT)
      await p.screenshot({ path: "results/flow-" + name + ".png" });
  };
  try {
    await p.goto("http://127.0.0.1:8765/tasks");
    assert(await visible("#problem"));
    assert(!(await visible("#configuration")));
    assert(!(await visible("#circuit")));
    await p.click("#ask");
    assert.match(await p.innerText("#reason"), /输入/);
    const graph = process.env.BEQAS_GRAPH === "1";
    await p.click(graph ? '[data-example="0"]' : '[data-example="1"]');
    await snap("problem");
    const model = p.waitForResponse((r) => r.url().endsWith("/model"), {
      timeout: 180000,
    });
    await p.click("#ask");
    const resp = await model;
    if (!resp.ok()) throw Error(await resp.text());
    await p.waitForSelector("#confirmModel", { timeout: 30000 });
    console.log(await p.innerText("#modelTitle"));
    assert(!(await visible("#configuration")));
    await p.click("#confirmModel");
    await snap("resources");
    assert(await visible("#budget"));
    assert(!(await visible("#circuit")));
    await p.fill("#budget", "3000");
    await p.click('[data-step="1"]');
    assert(await visible("#review"));
    await p.click("#confirmModel");
    assert.equal(await p.inputValue("#budget"), "3000");
    if (graph) await p.fill("#budget", "30000");
    await p.fill("#depth", "8");
    await p.fill("#limit", "4");
    const solve = p.waitForResponse(
      (r) => r.url().endsWith("/tasks") && r.request().method() === "POST",
      { timeout: 180000 },
    );
    await p.click("#run");
    const solved = await solve;
    if (!solved.ok()) throw Error(await solved.text());
    await p.waitForSelector("#stats", { timeout: 15000 });
    await p.waitForSelector(".gate");
    assert(!(await visible("#palette")));
    console.log(await p.innerText("#stats"));
    await snap("results");
    await p.click("#mode");
    await p.waitForSelector("#compare tbody", { timeout: 60000 });
    await p.click('[data-add="ry"]');
    await p.locator(".insert-point").first().click();
    await p.waitForSelector("#compare tbody");
    console.log(await p.innerText("#compare"));
    await snap("edit");
    await p.click("#mode");
    assert(await visible("#stats"));
    assert(!(await visible("#palette")));
    await p.click("#restore");
    assert.equal(await p.inputValue("#budget"), graph ? "30000" : "3000");
    await p.click("#agent");
    assert(await visible("#problem"));
    assert.equal(errors.length, 0);
  } finally {
    await b.close();
  }
})();
