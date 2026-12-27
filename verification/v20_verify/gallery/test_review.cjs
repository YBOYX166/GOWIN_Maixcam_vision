// Run locally, no existing browser profile, all HTTP requests prohibited.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createHash } = require('node:crypto');

async function smoke(name) {
  assert.match(name, /^[A-Za-z0-9_-]{1,35}$/);
  const base = path.resolve(__dirname, '../../../.sim_out/v20/review',name);
  const file=path.join(base,'review.html');
  const stamp=JSON.parse(fs.readFileSync(path.join(base,'receipt.json')));
  const sha = b=>createHash('sha256').update(b).digest('hex');
  assert.equal(stamp.synthetic,true);assert.equal(stamp.physical,false); assert.equal(stamp.poses,12);
  assert.equal(sha(fs.readFileSync(file)),stamp.html);
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  const errors=[];
  await page.route(/^https?:/i,r=>{errors.push(r.request().url());return r.abort();});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text());});
  page.setDefaultTimeout(10000);
  const click=(id,n)=>page.locator('#'+id+' button').nth(n).click();
  const shown=seq=>page.locator('body[data-review="'+seq+'"]').waitFor();
  const fit=async()=>assert.ok(await page.evaluate(()=>
      document.documentElement.scrollWidth <= innerWidth+1 &&
      [...document.querySelectorAll('canvas')].every(c=>c.clientWidth>200&&c.clientHeight>140)));
  try {
    await page.goto(pathToFileURL(file).href);
    await shown('0-1-1-0-0');
    await fit();
    await page.screenshot({path:path.join(base,'overview.png'),fullPage:true});
    const title=await page.locator('#origin').innerText();
    assert.match(title,/非实拍/);
    const brief=()=>page.locator('#metrics strong').allTextContents();
    const baseNumbers=await brief();
    assert.deepEqual(baseNumbers.slice(0,4),['314.96','137.20','166.06','7.176']);
    await click('mode',0);await shown('0-1-0-0-0');
    const one=await brief();
    assert.deepEqual(one.slice(0,3),['315.04','137.27','166.14']);
    assert.equal(one[4],baseNumbers[4]);
    await click('mode',1);await click('eyes',2);
    await page.locator('#flat').click();
    const pixel=await page.locator('#inspect').textContent();
    assert.match(pixel,/mm|无可信深度/);
    await click('eyes',1);
    assert.match(await page.locator('#inspect').textContent(),/左目为准/);
    await click('eyes',0);
    await page.locator('#overlay').click();
    assert.equal(await page.locator('#overlay').getAttribute('aria-pressed'),'false');
    await page.locator('#overlay').click();
    const canvas=page.locator('#scene');
    const head=async()=>sha(await page.evaluate(()=>document.getElementById('scene').toDataURL()));
    const before=await head();
    await canvas.press('ArrowLeft');
    await page.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
    assert.notEqual(await head(),before);
    await click('layers',2);
    await page.locator('#reset').click();
    await click('layers',0);
    const counts=[];
    for (let i=0;i<4;i++) {
      if(i!==0)await click('sessions',i);
      await shown(i+'-1-1-0-0');
      for(const j of [1,0,2]){
        await click('comparison',j);await shown([i,j,1,0,0].join('-'));
        await page.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));
        const m=(await page.locator('#cloud').textContent()).replace(/\D/g,'');
        assert.ok(+m>0);
        counts.push(+m);
      }
    }
    await page.setViewportSize({width:390,height:830});await fit();
    await page.screenshot({path:path.join(base,'narrow.png'),fullPage:true});
    await page.setViewportSize({width:1366,height:768});await fit();
    await click('sessions',2);await shown('2-1-1-0-0');
    await click('eyes',2);
    await page.screenshot({path:path.join(base,'far.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log('PASS offline review',counts,'center',pixel,await brief());
  } finally {
    if(errors.length)console.error(errors.slice(0,3));
    await browser.close();
  }
}
smoke(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
