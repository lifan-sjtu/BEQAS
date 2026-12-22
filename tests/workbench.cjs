const { chromium } = require("playwright-core"),
  assert = require("node:assert");
(async () => {
  const b = await chromium.launch({ channel: "msedge" });
  try {
    const p = await b.newPage({
      viewport: { width: 1360, height: 900 },
      hasTouch: true,
    });
    p.setDefaultTimeout(3500);
    p.on("pageerror", console.error);
    await p.goto("http://127.0.0.1:8765/tasks?task=demo-maxcut6");
    const l = (s) => p.locator(s).first(),
      g = l(".gate"),
      v = l("#circuit"),
      z = () => l("#scale").innerText(),
      pos = async () => Math.round((await g.boundingBox()).x);
    await g.waitFor();
    await p.waitForTimeout(350);
    console.log(await v.boundingBox(), await g.boundingBox(), await z());

    await g.hover();
    await l("#tooltip").waitFor();
    await g.click();
    await l("#inspector").waitFor();
    console.log(await l("#inspector").innerText());
    await p.keyboard.press("Escape");
    await g.press("Enter");
    await l("#inspector").waitFor();
    await p.keyboard.press("Escape");
    let a = await z();
    await p.click("#larger");
    assert((await z()) != a);
    await p.click("#smaller");
    assert.equal(await z(), a);
    const r = await v.boundingBox(),
      m = p.mouse,
      x = r.x + r.width * 0.55,
      y = r.y + 120;
    let origin = await pos();
    await m.move(x, y);
    await m.down();
    await m.move(x + 60, y + 30, { steps: 6 });
    await m.up();
    assert.equal(await pos(), origin + 60);
    await m.wheel(0, -100);
    await p.waitForTimeout(200);
    assert((await z()) != a);
    await p.click("#fit");
    assert.equal(await pos(), origin);
    await v.press("ArrowRight");
    assert.equal(await pos(), origin + 32);
    await v.press("+");
    assert((await z()) != a);
    await v.press("0");
    assert.equal(await pos(), origin);
    await p.click("#expand");
    await p.waitForTimeout(150);
    assert((await v.boundingBox()).height > r.height);
    await p.keyboard.press("Escape");
    await p.waitForTimeout(150);
    assert.equal(await z(), a);
    console.log("desktop OK");
    for (const width of [390, 320]) {
      await p.setViewportSize({ width, height: 820 });
      await p.waitForTimeout(250);
      console.log(
        width,
        await p.evaluate(() => document.body.scrollWidth),
        await g.boundingBox(),
      );
      await g.tap();
      await l("#inspector").waitFor();
      await p.keyboard.press("Escape");
    }
    console.log("touch OK");
    await p.click('a[href="#configuration"]');
    await p.waitForTimeout(800);
    assert((await l("#configuration").boundingBox()).y < 820);
    await p.setViewportSize({ width: 1360, height: 900 });
    await p.goto("http://127.0.0.1:8765/tasks?task=demo-bell");
    await l(".gate-two .target").click();
    await l("#inspector").waitFor();
    assert.match(await l("#inspector").innerText(), /控制/);
    await p.keyboard.press("Escape");
    await p.click("#expand");
    await p.click("#expand");
    await p.click("#smaller");
    await p.click("#fit");
    await p.click('a[href="#convergence"]');
    await p.waitForTimeout(750);
    const curve = l("#chart svg");
    await curve.hover({ position: { x: 65, y: 50 } });
    await curve.click({ position: { x: 65, y: 50 } });
    await l("#chart input").press("End");
    assert.equal(
      await l("#chart input").inputValue(),
      await l("#chart input").getAttribute("max"),
    );
    console.log("Bell + chart OK");
  } finally {
    await b.close();
  }
})();
