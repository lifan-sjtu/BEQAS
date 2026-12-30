const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
(async()=>{
  const browser = await chromium.launch({channel:"msedge"});
  const p = await browser.newPage({viewport:{width:1440,height:980}});
  p.setDefaultTimeout(45000);
  const errors=[];
  p.on("pageerror",e=>errors.push(e.message));
  try {
    await p.goto("http://127.0.0.1:8765/tasks?task=demo-bell");
    await p.click("#restore");
    await p.selectOption("#searchMethod","V5");
    await p.selectOption("#vProfile","guadalupe");
    await p.selectOption("#vPolicy","adaptive");
    assert(await p.isHidden("#v_p2"));
    await p.fill("#v_bias","0.025");
    await p.fill("#budget","1280");
    await p.click("#run");
    await p.waitForSelector("#pulseFile");
    console.log(await p.textContent("#pareto"));
    const [file] = await Promise.all([p.waitForEvent("download"),p.click("#pulseFile")]);
    const result = JSON.parse(require("fs").readFileSync(await file.path()));
    assert.equal(result.device.bias,.025);
    assert.equal(result.calibration.backend,"ibmq_guadalupe");
    await p.click("[data-candidate='0']");
    await p.waitForSelector("#compare tbody");
    await p.click("#undo");
    await p.click("#mode");
    await p.click("#restore");
    assert.equal(await p.inputValue("#v_bias"),"0.025");
    assert.equal(await p.inputValue("#vProfile"),"guadalupe");
    await p.selectOption("#vProfile","manual");
    assert(await p.isVisible("#v_p2"));
    await p.selectOption("#searchMethod","M2");
    assert(await p.isHidden("#devicePanel"));
    assert.deepEqual(errors,[]);
  } catch(e) {
    console.log(errors,await p.textContent("#status"));
    throw e;
  } finally {await browser.close();}
})();
