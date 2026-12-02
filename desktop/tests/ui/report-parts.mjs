import assert from "node:assert/strict";
import {createHash} from "node:crypto";

export async function monitorReportDigest(page) {
  await page.addInitScript(() => {
    const digest=crypto.subtle.digest.bind(crypto.subtle);
    window.reportDigest={calls:0,settled:0,mode:"real",finish:null};
    crypto.subtle.digest=async (...args) => {
      window.reportDigest.calls++;
      try {
        if (window.reportDigest.mode==="failed") throw Error("Fixture digest denied");
        if (window.reportDigest.mode==="held") {
          await new Promise(resolve=>{window.reportDigest.finish=resolve;});
        }
        return await digest(...args);
      } finally {
        window.reportDigest.settled++;
      }
    };
  });
}

export async function verifyReportParts(page,raw,audit) {
  const button=name=>page.getByRole("button",{name,exact:true});
  const whole=page.getByRole("textbox",{name:"Frame timing JSON",exact:true});
  const part=page.getByRole("textbox",{name:"Frame timing JSON part",exact:true});
  const metadata=page.getByRole("group",{name:"Frame timing JSON part metadata",exact:true});
  const heading=page.getByRole("heading",{name:"Frame timing JSON parts",exact:true});
  const read=button("Read report in parts");
  const prev=button("Previous report part");
  const next=button("Next report part");
  const captured=JSON.parse(raw);
  const digest="SHA-256: "+createHash("sha256").update(raw,"utf8").digest("hex");
  const focused=node=>node.evaluate(el=>el===document.activeElement);
  const viewport=page.viewportSize();
  await page.setViewportSize({width:300,height:520});
  try {
    assert.equal(await page.evaluate(()=>window.reportDigest.calls),0,"Do not hash during capture or full disclosure.");
    await read.focus();
    await page.keyboard.press("Enter");
    await heading.waitFor();
    assert.equal(await focused(heading),true);
    await metadata.getByText("Capture ID: "+captured.captureId,{exact:true}).waitFor();
    await metadata.getByText("UTF-8 bytes: "+Buffer.byteLength(raw),{exact:true}).waitFor();
    await metadata.getByText(digest,{exact:true}).waitFor();
    assert.equal(await whole.count(),0,"Only one report editor should be mounted.");
    const editor=await part.elementHandle();
    assert.equal(await editor.evaluate(node=>node.readOnly && !node.spellcheck),true);
    const size=await page.evaluate(()=>({
      content:document.documentElement.scrollWidth,viewport:document.documentElement.clientWidth
    }));
    assert.ok(size.content<=size.viewport,"Part metadata and controls must reflow: "+JSON.stringify(size));
    if (audit) await audit(page);
    const status=metadata.getByText(/^Part \d+ of \d+$/);
    assert.equal(await status.getAttribute("role"),"status");
    const initial=await status.textContent();
    const count=Number(/^Part 1 of (\d+)$/.exec(initial)?.[1]);
    assert.ok(count>=2);
    assert.equal(await prev.isDisabled(),true);
    assert.equal(await next.isEnabled(),true);
    const chunks=[];
    for (let i=1;i<=count;i++) {
      assert.equal(await status.textContent(),"Part "+i+" of "+count);
      const chunk=await part.inputValue();
      assert.ok(Buffer.byteLength(chunk)>0 && Buffer.byteLength(chunk)<=4096);
      chunks.push(chunk);
      if(i<count) {
        await next.focus();
        await page.keyboard.press("Enter");
      }
    }
    assert.equal(chunks.join(""),raw);
    assert.equal(await next.isDisabled(),true);
    assert.equal(await prev.isEnabled(),true);
    assert.equal(await focused(editor),true,"When the activated button becomes disabled, focus the new part.");
    assert.equal(await editor.evaluate(node=>node.selectionStart===0),true);
    await page.keyboard.type("not stored");
    assert.equal(await part.inputValue(),chunks.at(-1));
    await prev.focus();
    await page.keyboard.press("Enter");
    assert.equal(await status.textContent(),"Part "+(count-1)+" of "+count);
    assert.equal(await editor.evaluate(node=>node.isConnected),true,"Keep the one editor across parts.");
    await button("Read full JSON").focus();
    await page.keyboard.press("Enter");
    assert.equal(await whole.inputValue(),raw);
    assert.equal(await focused(whole),true);
    assert.equal(await part.count(),0);
    await read.click();
    await metadata.getByText(digest,{exact:true}).waitFor();
    assert.equal(await page.evaluate(()=>window.reportDigest.calls),1,"Do not recompute a report within the same disclosure.");

    await button("Hide frame timing JSON").click();
    await page.evaluate(()=>{window.reportDigest.mode="held";});
    await button("Show frame timing JSON").click();
    await read.click();
    await metadata.getByText("Computing SHA-256…",{exact:true}).waitFor();
    const routes=page.getByRole("navigation");
    await routes.getByRole("link",{name:"Overview",exact:true}).click();
    await page.getByRole("heading",{name:"Your ML workstation.",exact:true}).waitFor();
    await routes.getByRole("link",{name:"Checks",exact:true}).click();
    await page.getByRole("heading",{name:"Frame timing results",exact:true}).waitFor();
    assert.equal(await metadata.count(),0);
    await page.evaluate(()=>{window.reportDigest.mode="failed";});
    await button("Show frame timing JSON").click();
    await read.click();
    await metadata.getByText("SHA-256 unavailable",{exact:true}).waitFor();
    // Release the prior checksum only after the new editor is visible. It
    // must not overwrite the new receipt's known failure or steal focus.
    await page.evaluate(()=>window.reportDigest.finish());
    await page.waitForFunction(()=>window.reportDigest.settled===3);
    assert.equal(await metadata.getByText("SHA-256 unavailable",{exact:true}).count(),1);
    assert.equal(await focused(heading),true);
    assert.equal(await part.inputValue(),chunks[0]);
    await button("Read full JSON").click();
    assert.equal(await whole.inputValue(),raw);
    assert.equal(await page.evaluate(()=>window.reportDigest.calls),3);
  } finally {
    if (viewport) await page.setViewportSize(viewport);
  }
}
