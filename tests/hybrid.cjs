const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({channel:"msedge"});
  try {
    const page = await browser.newPage({viewport:{width:1400,height:960}});
    page.setDefaultTimeout(45000);
    page.on("pageerror", console.error);
    await page.goto("http://127.0.0.1:8765/tasks?task=demo-bell");
    await page.locator(".gate").first().waitFor();
    await page.click("#mode");
    const src = await page.locator('[data-add="ry"]').boundingBox();
    const wire = await page.locator("#circuit .wire").first().boundingBox();
    await page.mouse.move(src.x+src.width/2,src.y+src.height/2);
    await page.mouse.down();
    await page.mouse.move(wire.x+wire.width*.6,wire.y+wire.height/2,{steps:20});
    await page.mouse.up();
    await page.click('[data-gate="2"]');
    await page.fill("#theta","0");
    await page.click("#editGate button");
    await page.click("#hybrid summary");
    await page.fill("#mhz","2");
    await page.click("#compile");
    await page.waitForFunction(()=>document.querySelector("#hybridResult").textContent.includes("保真度"));
    console.log(await page.textContent("#hybridResult"));
    const [file] = await Promise.all([page.waitForEvent("download"),page.click("#schedule")]);
    const result = JSON.parse(require("fs").readFileSync(await file.path()));
    assert.equal(result.zz_us,.0625);
    assert.equal(result.before.size,3);
    assert.equal(result.after.size,2);
    assert(result.ideal>.999999 && result.biased < result.ideal);
    await page.fill("#bias","0");
    assert(await page.isHidden("#schedule"));
    await page.click("#undo");
    assert.equal(await page.locator(".gate").count(),3);
  } finally { await browser.close(); }
})();
