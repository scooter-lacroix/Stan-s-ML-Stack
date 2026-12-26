// The existing pinned, sandboxed Chromium fixture supplies the actual UI
// and safe local host-bridge. Browser accessibility and text preference
// evidence are separate from installed AppImage and native cadence.
import assert from "node:assert/strict";
import {mkdir,writeFile} from "node:fs/promises";
import path from "node:path";
import {parityViewports,runParityCase} from "../../packaging/qa/native-offscreen-isolation.mjs";

export async function verifyOffscreenRows(newPage,origin,ids,out,audit) {
  await mkdir(out,{recursive:true});
  assert.ok(process.env.AXE_CORE,"pinned axe-core witness required for optional browser parity");
  const variants=[...parityViewports,
    {name:"forced-reduced",width:1000,height:700,forcedColors:"active",reducedMotion:"reduce"},
    {name:"large-text",width:600,height:550,textScale:true,forcedColors:"active",reducedMotion:"reduce"}];
  const results=[];
  for(const v of variants){
    const page=await newPage({viewport:{width:v.width,height:v.height},forcedColors:v.forcedColors??"none",
      reducedMotion:v.reducedMotion??"no-preference"});
    const execute=script=>page.evaluate("(()=>{"+script+"})()");
    try{
      await page.goto(origin+"/#overview");
      await page.locator("#page-title").filter({hasText:"Control room"}).waitFor();
      if(v.textScale){
        const defaultSize=await page.evaluate(()=>parseFloat(getComputedStyle(document.documentElement).fontSize));
        await page.evaluate(()=>{document.documentElement.style.fontSize="200%";});
        assert.equal(await page.evaluate(()=>parseFloat(getComputedStyle(document.documentElement).fontSize)),2*defaultSize);
      }
      const settle=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      const click=selector=>page.locator(selector).click();
      const navigate=async (route,title)=>{
        await click('[data-route="'+route+'"]');
        await page.locator("#page-title").filter({hasText:title}).waitFor();
        assert.equal(await page.locator("#view").evaluate(node=>document.activeElement===node),true);
      };
      const adapter={execute,navigate,click,settle,key:key=>page.keyboard.press(key),type:text=>page.keyboard.type(text),
        wheel:()=>page.mouse.move(v.width/2,v.height*0.8).then(()=>page.mouse.wheel(0,240)),
        ax:async state=>{
          const list=page.locator("#catalog-list");
          const snap=await list.ariaSnapshot();
          // Validate actual accessible roles for every visible row, including
          // rows below the fold. No generic DOM attribute-only AX assertion.
          const visible=state.rows.filter(row=>!row.hidden);
          assert.equal(await list.locator(".library-row-line").getByRole("button").count(),visible.length);
          assert.equal(await list.locator(".library-row-line").getByRole("checkbox").count(),visible.filter(row=>row.checkbox).length);
          assert.ok(snap&&snap.includes("button"));
          return {supported:true,tree:snap};
        },
        audit:()=>audit(page,"offscreen candidate "+v.name),
        screenshot:async name=>{
          await page.mouse.move(0,0);await settle();
          return page.screenshot({path:path.join(out,name+".png"),animations:"allow",caret:"hide"});
        }};
      const report=await runParityCase(adapter,ids,v.name);
      // Independent normal and candidate accessibility snapshots are retained
      // by runParityCase. Existing axe runs again after restoring rules.
      if(report.status==="observed")await audit(page,"unmodified offscreen diagnostic restoration "+v.name);
      results.push({...report,preferences:{forcedColors:v.forcedColors??"none",reducedMotion:v.reducedMotion??"no-preference",
        textScale:v.textScale?"200% document root (fixture; not OS zoom)":"default"}});
    }catch(error){results.push({name:v.name,status:"incomplete",reason:String(error?.message??error).slice(0,1500)});}
    finally{await page.close();}
  }
  const report={schema:1,sourceCommit:process.env.GITHUB_SHA,scope:"sandboxed Chromium UI and local fixture; native timing separate",
    status:results.length===variants.length&&results.every(row=>row.status==="observed"&&row.accessibilityQualified)?"observed":"incomplete",results};
  await writeFile(path.join(out,"browser-offscreen-rows.json"),JSON.stringify(report,null,2)+"\n");
  return report;
}
