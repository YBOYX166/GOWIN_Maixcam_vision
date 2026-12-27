// Local synthetic exercise only. No attachment to user tabs, monitoring or input.
const {chromium} = require("playwright");
const assert = require('node:assert/strict');
const readline = require("node:readline");
async function test() {
  const reader=readline.createInterface({input:process.stdin});
  const it=reader[Symbol.asyncIterator]();
  const line=async()=>{const f=await it.next();assert(!f.done);return f.value;};
  const address=new URL(await line());
  assert(address.protocol==="http:" && address.hostname==="127.0.0.1" && address.port);
  assert.match(address.pathname,/^\/[a-z0-9_-]{20,35}\/$/i);
  const browser=await chromium.launch({channel:"msedge",headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1344,height:856}});
    const problems=[];
    page.on('pageerror',e=>problems.push(e.message));
    page.on('console',msg=>{if(msg.type()==='error')problems.push(msg.text());});
    await page.route("**/*",r=>{
      if(r.request().url()!==address.href)return r.abort();
      return r.continue();
    });
    await page.goto(address.href);
    await page.locator("body[data-ready='1']").waitFor({timeout:9000});
    assert.match(await page.locator("#source").innerText(),/合成双目/);
    const sample=async()=>{
      const values=await page.evaluate(async()=>{
        const c=document.querySelector("canvas"),d=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
        const h=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",d)),x=>x.toString(16).padStart(2,"0")).join("");
        return [document.querySelector("#seq").textContent,h,c.width,c.height,
          document.querySelector("#info").textContent,document.querySelector("#state").textContent];
      });
      console.log(JSON.stringify(values));
    };
    console.log("ready");
    for (;;) {
      const cmd=await line();
      if(cmd==="sample")await sample();
      else if(cmd==="draw_labels"){
        const v=await page.evaluate(()=>globalThis.__pg200DrawLabels);
        assert(Array.isArray(v) && v.length<=2500);
        console.log(JSON.stringify(v));
      }
      else if(cmd==="toggle"){await page.locator("#mode").click();console.log("changed");}
      else if(cmd==="stop")break;
      else throw Error("unrecognized");
    }
    await page.goto("about:blank");
    assert.deepEqual(problems,[]);
    console.log("done");
  } finally {await browser.close();reader.close();}
}
test().catch(e=>{console.error(e);process.exit(1);});
