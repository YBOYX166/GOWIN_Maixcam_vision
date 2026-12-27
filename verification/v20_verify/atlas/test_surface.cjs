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
  assert.equal(stamp.synthetic,true);assert.equal(stamp.physical,false); assert.equal(stamp.poses,6);
  assert.equal(sha(fs.readFileSync(file)),stamp.html);
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  const errors=[];
  await page.route(/^https?:/i,r=>{errors.push(r.request().url());return r.abort();});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text());});
  page.setDefaultTimeout(10000);
  const click=(id,n)=>page.locator('#'+id+' button').nth(n).click();

  const shown=(what,value)=>page.locator('body[data-'+what+'="'+value+'"]').waitFor();
  const fit=async()=>assert.ok(await page.evaluate(()=>
      document.documentElement.scrollWidth<=innerWidth+1));
  const capture=f=>page.screenshot({path:path.join(base,f+'.png'),fullPage:true});
  const ready=async()=>{await page.evaluate(()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok))));};
  const frame=async()=>sha(await page.locator('#scene').screenshot());
  try{
    await page.goto(pathToFileURL(file).href);
    await shown('photo','0-1-0-1');await shown('surface','0-0');
    await fit();await ready();await capture('overview');
    const first=await frame();
    await page.locator('#scene').press('ArrowLeft');await ready();
    assert.notEqual(first,await frame());
    await page.locator('#reset').click();await ready();
    const read=async id=>page.locator('#'+id).innerText();
    for(const i of [0,1]){
      await click('sets',i);await shown('surface',i+'-0');
      const q=await read('quality');
      assert.ok(q.replace(/,/g,'').includes(''+stamp.counts[i].cells));
      const modes=new Set();
      for(const k of [0,1,2,3]){
        await click('layers',k);await shown('surface',i+'-'+k);await ready();
        modes.add(await frame());
        if(i===0&&k===2)await capture('points');
        if(i===1&&k===1)await capture('overlap');
      }
      assert.equal(modes.size,4);
      await click('layers',0);
      for(const j of [0,1,2]){
        await click('poses',j);

        const nums=new Set();
        for(const k of [0,1]){
          await click('mode',k);
          for(const n of [0,1,2]){
            await click('eyes',n);
            await shown('photo',[i,j,n,k].join('-'));
            await fit();
          }
          nums.add(await read('numbers'));
        }
        assert.equal(nums.size,2);
        await page.locator('#photo').hover();
        assert.match(await read('probe'),/无可信视差|mm/);
        assert.doesNotMatch(await read('probe'),/NaN|Infinity/);
      }
      console.log('sample',i,q.replaceAll('\n',' '));
    }
    await click('eyes',0);await shown('photo','1-2-0-1');
    await page.setViewportSize({width:390,height:830});await ready();await fit();
    await capture('narrow');
    await page.setViewportSize({width:1366,height:768});await fit();
    await capture('far');
    assert.deepEqual(errors,[]);
    console.log('PASS 36 2D states, 8 3D states, 3 screen sizes');
  } finally {
    if(errors.length)console.error(errors.slice(0,3));
    await browser.close();
  }
}
smoke(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
