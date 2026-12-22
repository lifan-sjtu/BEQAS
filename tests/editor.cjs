const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ channel: "msedge" });
  const p = await b.newPage({ viewport: { width: 1400, height: 950 } });
  p.setDefaultTimeout(60000);
  const errors = [];
  p.on("pageerror", (e) => {
    console.log(e);
    errors.push(e);
  });
  const l = (s) => p.locator(s).first();
  async function ready() {
    await l("#compare tbody").waitFor();
    const values = await p
      .locator("#compare tbody tr:last-child td")
      .allTextContents();
    console.log(values);
    return values.map(parseFloat);
  }
  async function drag(s, t) {
    let src = await l(s).boundingBox(),
      m = p.mouse;
    await m.move(src.x + src.width / 2, src.y + src.height / 2);
    await m.down();
    await m.move(t.x + t.width * 0.6, t.y + t.height / 2, { steps: 20 });
    await m.up();
  }
  try {
    await p.goto("http://127.0.0.1:8765/tasks?task=demo-bell");
    await l(".gate").waitFor();
    await p.click("#mode");
    const orig = await l("#qasm").getAttribute("href");

    assert.equal((await ready())[0], 1);
    const wire = async (i) => p.locator("#circuit .wire").nth(i).boundingBox();
    await drag('[data-add="ry"]', await wire(0));
    assert.deepEqual(await ready(), [0.5, 3, 3, 1]);
    await p.mouse.move(5, 5);
    if (process.env.BEQAS_SCREENSHOT)
      await p.screenshot({ path: "docs/workbench.png" });
    const download = p.waitForEvent("download");
    await p.click("#draftFile");
    const file = await download;
    assert.match(
      require("node:fs").readFileSync(await file.path(), "utf8"),
      /ry\(1\.57079.*q\[0\];/,
    );
    await l('[data-gate="2"]').click();
    await p.fill("#theta", "3.141592653589793");
    await p.click("#editGate button");
    assert((await ready())[0] < 0.0001);
    await drag('[data-gate="2"]', await wire(1));
    await ready();
    assert.match(await l('[data-gate="2"]').getAttribute("aria-label"), /q1/);
    await drag('[data-gate="2"]', await l("#trash").boundingBox());
    assert.equal((await ready())[0], 1);
    await p.click("#undo");
    assert.equal((await ready())[1], 3);
    await p.click("#mode");
    assert.equal(await p.locator(".gate").count(), 2);
    assert.equal(await l("#qasm").getAttribute("href"), orig);
    await p.click("#mode");
    await ready();
    await p.click('[data-gate="2"]');
    await p.click("#removeGate");
    assert.equal((await ready())[1], 2);
    await p.click('[data-add="h"]');
    await p.keyboard.press("Escape");
    assert.equal(await p.locator(".insert-point").count(), 0);
    await p.click('[data-add="h"]');
    await p.locator(".insert-point").nth(1).click();
    assert.match(await l('[data-gate="2"]').getAttribute("aria-label"), /q1/);
    assert.equal((await ready())[1], 3);
    await p.click("#resetDraft");
    assert.equal((await ready())[1], 2);
    await p.click('[data-add="cx"]');
    await p.locator(".insert-point").nth(1).click();
    assert.equal(await p.locator(".insert-point").count(), 1);
    await p.click(".insert-point");
    assert.equal((await ready())[3], 2);
    await p.selectOption("#history", "demo-maxcut6");
    await p.waitForURL(/task=demo-maxcut6/);
    await p.selectOption("#history", "demo-bell");
    await p.waitForURL(/task=demo-bell/);
    await p.click("#mode");
    assert.equal((await ready())[3], 2);
    await p.click("#undo");
    await ready();
    await p.click(".gate-two .target");
    await p.selectOption("#wireB", "0");
    await p.click("#editGate button");
    assert.match(await l("#gateError").innerText(), /连接/);
    await p.keyboard.press("Escape");
    for (const task of ["maxcut6", "distribution", "pauli"]) {
      await p.goto("http://127.0.0.1:8765/tasks?task=demo-" + task);
      await l(".gate").waitFor();
      await p.click("#mode");

      await ready();
    }
    assert.equal(errors.length, 0);
  } catch (e) {
    console.log(
      await l("#compare").textContent(),
      await l("#feedback").textContent(),
    );
    throw e;
  } finally {
    await b.close();
  }
})();
