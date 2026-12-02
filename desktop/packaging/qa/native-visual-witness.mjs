// Supplemental product screenshots only; never an input to the frame gate.
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import path from "node:path";

export async function captureOrdinaryVisuals({out,bundle,head,open,close,resize,navigate,
  dimensions,assertFits,execution,click,screenshot,xdo,until,hashBundle}) {
  const artifactName="rusty-stack-desktop-linux-x86_64.AppImage";
  assert.equal(path.basename(bundle??""),artifactName,"Expected the ordinary Linux desktop package.");
  if (head) assert.match(head,/^[a-f0-9]{40}$/,"Malformed checked-out CI revision.");
  const artifactSha256=await hashBundle(bundle);
  assert.match(artifactSha256,/^[a-f0-9]{64}$/);
  const report={schemaVersion:1,status:"unverified",artifactName,artifactSha256,sourceCommit:head||null,
    scope:"Ordinary extracted AppImage; packaged UI with disposable home, no installation, terminal handoff, GPU compute or network action. Includes a read-only core CLI verification after all timing workloads.",
    images:[]};
  let stage="open-owned-native-package";
  let owner;
  const checkOwner=()=>{
    assert.equal(xdo("getwindowpid",owner.win),String(owner.pid),"The renderer window is no longer owned.");
    assert.equal(xdo("getwindowfocus"),owner.win,"The renderer window is not foreground.");
  };
  const keys=(...key)=>{checkOwner(); xdo("key","--clearmodifiers",...key);};
  const quote=JSON.stringify;
  const matches=selector=>execution("return !!document.activeElement?.matches("+quote(selector)+");");
  async function tabTo(selector,back=false) {
    for (let step=0;step<14;step++) {
      if (await matches(selector)) return;
      keys(back?"shift+Tab":"Tab");
    }
    throw Error("Actual keyboard traversal did not reach the named control.");
  }
  const control=(id,js)=>execution("const node=document.getElementById("+quote(id)+"); return "+js+";");
  async function choose(id,label,value,option) {
    await tabTo("#"+id);
    const state=await control(id,`node&&{label:node.labels[0]?.textContent.trim(),disabled:node.disabled,
      options:[...node.options].map(x=>[x.value,x.textContent.trim()]),value:node.value}`);
    assert.equal(state?.label,label);
    assert.equal(state.disabled,false);
    const before=state.options.findIndex(([key])=>key===state.value);
    const wanted=state.options.findIndex(([key,text])=>key===value&&text===option);
    assert.ok(before>=0&&wanted>=0,"The expected labeled choice is not offered by this package.");
    const directions=(count,key)=>Array.from({length:count},()=>key);
    if (before!==wanted) keys(...directions(Math.abs(wanted-before),wanted>before?"Down":"Up"));
    if (!await control(id,"node.value==="+quote(value))) {
      // GTK variants may use a native popup rather than change a closed select.
      keys("Escape","space","Home",...directions(wanted,"Down"),"Return");
    }
    assert.equal(await control(id,"node.value"),value,"Actual native keyboard input did not select the expected value.");
    assert.equal(await matches("#"+id),true,"Selection lost focus in the owned UI.");
  }
  async function capture(name,selector) {
    checkOwner();
    const viewport=await dimensions();
    assertFits(viewport,name);
    assert.ok(await execution(`const node=document.activeElement, pane=document.querySelector(".workbench-scroll");
      if (!node?.matches(${quote(selector)})) return false;
      const r=node.getBoundingClientRect(), p=pane.getBoundingClientRect();
      return r.width>0 && r.height>0 && r.left>=0 && r.right<=innerWidth &&
        r.top>=Math.max(0,p.top) && r.bottom<=Math.min(innerHeight,p.bottom);`),
      "The actual keyboard-focused control must be visible in the client and scroll viewport.");
    await screenshot(name,{reset:false});
    report.images.push({file:name+".png",viewport:{width:viewport.width,height:viewport.height}});
  }
  try {
    owner=await open();
    assert.equal(await execution("return location.protocol;"),"tauri:","Native packaged origin required.");
    for (const [size,width,height] of [["compact",600,480],["wide",1600,960]]) {
      await resize(owner.win,width,height);
      stage=size+"-first-run-guide";
      await navigate("guide","Guided setup");
      const step=size==="compact" ? "#host-guide-step" : ".guide-steps [data-step='0'][aria-current='step']";
      assert.ok(await execution(`const step=document.querySelector(${quote(step)}), intro=document.querySelector(".guide-card > p.quiet");
        const heading=document.getElementById("guide-step-title");
        const next=document.querySelector(".guide-card .actions [data-step='1']");
        const visible=node=>{const r=node?.getBoundingClientRect();return r?.height>0&&r.top>=0&&r.bottom<=innerHeight;};
        const exactLesson=heading?.textContent.trim()==="Choose where your tools run" &&
          intro?.textContent.includes("First, open the one that will run your ML tools.") &&
          !!document.querySelector(".guide-card [data-action='skip']");
        return exactLesson && visible(heading) && visible(intro) && visible(next) && !!step &&
          (${size==="wide"} || (step.value==="0" && step.selectedOptions[0].textContent.trim()===heading.textContent.trim()));`),
        "Expected the actual first lesson, full selected step and Continue above the fold.");
      await tabTo(step);
      await capture("ordinary-"+stage,step);

      stage=size+"-preferences";
      await navigate("preferences","Preferences");
      assert.ok(await execution(`return document.getElementById("pref-motion")?.labels[0]?.textContent.trim()==="Motion" &&
        document.getElementById("pref-report-wrap")?.labels[0]?.textContent.trim()==="CLI report text" &&
        document.getElementById("pref-install-kind")?.labels[0]?.textContent.trim()==="Install environment";`),
        "Expected actual presentation and next-operation preferences.");
      await tabTo("#pref-motion");
      await capture("ordinary-"+stage,"#pref-motion");

      stage=size+"-advanced-inference";
      await navigate("checks","System checks");
      const summary=".advanced-install > summary";
      assert.ok(await execution(`const summary=document.querySelector(${quote(summary)});
        return summary?.textContent.trim()==="Advanced installer settings" && !summary.parentElement.open;`),
        "Expected a fresh advanced disclosure, not a persisted install draft.");
      await click(summary);
      await until(()=>execution(`return document.querySelector(".advanced-install")?.open &&
        document.getElementById("advanced-install-guide")?.textContent.trim()==="In the terminal" &&
        Array.from(document.querySelectorAll("fieldset.advanced-install-pair > legend"),node=>node.textContent.trim()).join("|")==="ONNX Runtime|vLLM source releases" &&
        document.querySelectorAll(".advanced-install-step:not([open])").length===3;`),
        "actual expanded inference form and terminal explanation");
      await choose("advanced-install-onnxMethod","ONNX installation method","migraphx","MIGraphX wheel (PyPI)");
      await choose("advanced-install-onnxVersion","MIGraphX wheel version","1.27.1","Pin 1.27.1");
      await choose("advanced-install-vllmVersionLag","vLLM version lag","0","0 · Skip none");
      await choose("advanced-install-vllmMinAgeDays","vLLM minimum release age","30","30 days");
      assert.equal(await execution('return document.querySelector("#host-op-advanced-count:not([hidden])")?.textContent;'),
        "4 advanced choices to check in this review.","The real UI must observe all four trusted, draft-only selections.");
      // Capture the actual scrolled focus, not a synthetic viewport reset.
      if (size==="compact") await capture("ordinary-compact-vllm-inference","#advanced-install-vllmMinAgeDays");
      await tabTo("#advanced-install-onnxMethod",true);
      await capture("ordinary-"+stage,"#advanced-install-onnxMethod");
    }
    stage="ordinary-workspace-core-inventory";
    await navigate("overview","Control room");
    await until(()=>execution(`return document.querySelector("#overview-runtime-state")?.textContent==="CLI detected" && document.querySelector('[data-check="verify"]')?.disabled===false;`),"ready core verification");
    const verify='.signal-console [data-check="verify"]';
    await click(verify);
    await until(()=>execution('return !!document.querySelector("#overview-inventory-items meter");'),"actual parsed core inventory");
    const counts=await execution(`const meter=document.querySelector("#overview-inventory-items meter");
      return {checked:meter.max,detected:meter.value,recorded:document.querySelectorAll("#overview-inventory-items li").length};`);
    assert.ok(Number.isInteger(counts.detected)&&counts.detected>=0&&counts.detected<=counts.checked);
    assert.equal(counts.checked,6);assert.equal(counts.checked,counts.recorded);
    assert.equal((await readFile(process.env.RUSTY_QA_HOST_RECEIPT+".inventory","utf8")).trim(),
      "Exact verify --full --json argv, host HOME, clean injected paths, preserved ROCm env");
    const details="#overview-inventory-items summary";
    await click(details);
    await until(()=>execution('return !!document.querySelector("#overview-inventory-items details[open]");'),"open real inventory evidence");
    await tabTo(details,true);
    await capture("ordinary-wide-observed-inventory",details);
    report.inventory={command:"verify --full --json",...counts};
    report.status="verified";
  } finally {
    if (report.status!=="verified") report.incompleteStage=stage;
    try { await writeFile(path.join(out,"native-ordinary-visual.json"),JSON.stringify(report,null,2)+"\n"); }
    finally { await close(); }
  }
}
