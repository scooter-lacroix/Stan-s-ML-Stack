// Supplemental product screenshots only; never an input to the frame gate.
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import path from "node:path";

const catalogRoute="#components";
const libraryTitle="Component library";
const noMatches="No components match this search or category.";

// Evaluated read-only against the ordinary packaged document. No focus,
// event, live region, reload or navigation is manufactured by this projection.
function componentKeyboardState() {
  const active=document.activeElement;
  const main=document.querySelector("main#view"), heading=main?.querySelector("h1#page-title");
  const search=main?.querySelector("#catalog-search"), category=main?.querySelector("#catalog-category");
  const tally=main?.querySelector("#library-results-count"), empty=main?.querySelector("#catalog-empty");
  const focus=active===main ? "main" : search && active===search ? "search" : category && active===category ? "category"
    : active?.matches('nav a[data-route="components"][href="#components"]') ? "route"
    : active?.matches('a.skip-link[href="#view"]') ? "skip" : "other";
  const label=node=>node?.labels?.[0]?.textContent.trim() ?? "";
  const text=node=>node?.textContent.trim() ?? "";
  const inView=node=>{
    if (!node) return false;
    const r=node.getBoundingClientRect(), style=getComputedStyle(node);
    const pane=main?.parentElement, scroll=pane && ["auto","scroll"].includes(getComputedStyle(pane).overflowY);
        const clip=scroll && pane.contains(node) ? pane.getBoundingClientRect() : null;
    const top=clip ? Math.max(0,clip.top) : 0, bottom=clip ? Math.min(innerHeight,clip.bottom) : innerHeight;
    return style.visibility==="visible" && Number(style.opacity)>0 && r.width>0 && r.height>0
      && r.left>=0 && r.right<=innerWidth && r.top>=top && r.bottom<=bottom;
  };
  const marker=main && getComputedStyle(main,"::before");
  return {
    foreground:document.hasFocus(), modal:Boolean(document.querySelector("dialog[open]")),
    route:location.hash, focus, activeLabel:text(active),
    focusOrder:Array.prototype.indexOf.call(document.querySelectorAll("a[href],button,input,select,summary,textarea,[tabindex]"),active),
    skipVisible:focus==="skip" && inView(active) && getComputedStyle(active).clipPath==="none",
    heading:text(heading), headingVisible:inView(heading), mainName:main?.getAttribute("aria-label"),
    focusVisible:main?.matches(":focus-visible")===true, outline:main && getComputedStyle(main).outlineStyle,
    marker:Boolean(marker && !["none","normal"].includes(marker.content) && marker.display==="block"
      && marker.position==="sticky" && marker.visibility==="visible" && parseFloat(marker.width)>0
      && parseFloat(marker.height)>0 && marker.borderInlineStartStyle==="solid" && parseFloat(marker.borderInlineStartWidth)>=2
      && !["transparent","rgba(0, 0, 0, 0)"].includes(marker.borderInlineStartColor)),
    search:search && {label:label(search),value:search.value,type:search.type,controls:search.getAttribute("aria-controls")},
    category:category && {label:label(category),value:category.value, type:category.type,
      controls:category.getAttribute("aria-controls"),
      firstOptions:Array.from(category.options).slice(0,2).map(option=>[option.value,text(option)])},
    tally:tally && {text:text(tally),role:tally.getAttribute("role"),atomic:tally.getAttribute("aria-atomic"),
      live:tally.getAttribute("aria-live"),visible:inView(tally)},
    duplicates:tally ? [...document.querySelectorAll('[role="status"]')].filter(node=>text(node)===text(tally)).length : 0,
    otherStatus:tally ? [...document.querySelectorAll('[role="status"]')].filter(node=>node!==tally).map(text) : [],
    rows:[...document.querySelectorAll("#catalog-list > li[data-library-row]:not([hidden])")].map(row=>row.dataset.libraryRow),
    empty:empty && !empty.hidden ? text(empty) : null
  };
}

/** Exact keyboard transitions; desktop adapters provide an owned foreground read and actual X11 keys. */
export async function verifyComponentKeyboard({read,sendKey,checkOwner,until,total,foundation}) {
  assert.ok(Number.isInteger(total) && total>1 && foundation.length>0 && foundation.length<total);
  const snapshot=async()=>{
    checkOwner();
    const s=await read();
    assert.equal(s.foreground,true,"Packaged document lost keyboard focus.");
    assert.equal(s.modal,false,"Unexpected native workbench dialog; no keyboard input sent.");
    return s;
  };
  const dispatch=key=>{checkOwner();sendKey(key);};
  const wait=async(predicate,label)=>until(async()=>{
    const s=await snapshot();
    return predicate(s) ? s : null;
  },label,3000);
  const tabTo=async(focus,route,back=false)=>{
    let state=await snapshot();
    for (let step=0;step<=14;step++) {
      assert.equal(state.route,route,"Route changed during native Tab traversal.");
      if (state.focus===focus) return state;
      if (step===14) break;
      dispatch(back?"shift+Tab":"Tab");
      const previous=state.focusOrder;
      state=await wait(s=>s.focusOrder!==previous,"native Tab focus changed");
    }
    assert.fail("Native Tab traversal did not reach "+focus);
  };
  const press=async({focus,route},key)=>{
    const s=await snapshot();
    assert.equal(s.route,route,"Wrong packaged route; no activation or edit sent.");
    assert.equal(s.focus,focus,"Wrong native focus; no activation or edit sent.");
    dispatch(key);
  };
  const assertLandmark=s=>{
    assert.equal(s.route,catalogRoute);
    assert.equal(s.focus,"main");
    assert.equal(s.mainName,libraryTitle);
    assert.equal(s.heading,libraryTitle);
    assert.equal(s.headingVisible,true);
    assert.equal(s.focusVisible,true);
    assert.equal(s.outline,"none","Native keyboard focus should not outline the whole workbench.");
    assert.equal(s.marker,true,"Named main must have its visible gutter focus marker.");
  };
  const overview=await snapshot();
  assert.equal(overview.heading,"Control room","Start in the freshly opened Workspace.");
  assert.ok(["","#overview"].includes(overview.route));
  const routeLink=await tabTo("route",overview.route);
  assert.equal(routeLink.activeLabel,"Components");
  await press({focus:"route",route:overview.route},"Return");
  const routed=await wait(s=>s.route===catalogRoute && s.heading===libraryTitle,"keyboard enters the Component library");
  assertLandmark(routed);

  const skip=await tabTo("skip",catalogRoute,true);
  assert.equal(skip.activeLabel,"Skip to main content");
  assert.equal(skip.skipVisible,true);
  await press({focus:"skip",route:catalogRoute},"Return");
  assertLandmark(await wait(s=>s.focus==="main","Skip moves focus to main")); // Skip must preserve the route hash.

  const search={focus:"search",route:catalogRoute}, category={focus:"category",route:catalogRoute};
  await press({focus:"main",route:catalogRoute},"Tab");
  const initial=await wait(s=>s.focus==="search","next Tab reaches Search components");
  const controls="catalog-list library-results-count";
  assert.equal(initial.search?.label,"Search components");
  assert.equal(initial.search?.type,"search");
  assert.equal(initial.search?.controls,controls);
  assert.equal(initial.category?.label,"Category");
  assert.equal(initial.category?.type,"select-one");
  assert.equal(initial.category?.controls,controls);
  assert.deepEqual(initial.category.firstOptions,[["","All categories"],["Foundation","Foundation"]]);

  const tallies=[];
  const assertResults=async({focus,route},query,chosen,visible,ids)=>{
    const s=await wait(observed=>observed.search?.value===query && observed.category?.value===chosen,
      "native filter control reflects the exact input");
    assert.equal(s.route,route);
    assert.equal(s.focus,focus,"The input must retain native keyboard focus.");
    assert.equal(s.marker,false,"Focused controls must not keep the main gutter marker.");
    assert.equal(s.search?.value,query);
    assert.equal(s.category?.value,chosen);
    assert.deepEqual(s.tally && {...s.tally,live:s.tally.live??"polite"},
      {text:visible+" of "+total+" shown",role:"status",atomic:"true",live:"polite",visible:true},
      "The visible tally must be the atomic status (implicit polite).");
    assert.equal(s.duplicates,1,"Only one status may publish the filter count.");
    assert.deepEqual(s.otherStatus,initial.otherStatus,"Filtering must not modify another status message.");
    assert.equal(s.rows.length,visible);
    if (ids) assert.deepEqual([...s.rows].sort(),[...ids].sort());
    assert.equal(s.empty,visible===0?noMatches:null);
    tallies.push({search:query,category:chosen,visible,total});
  };

  await assertResults(search,"","",total);
  for (const key of "pytorch") await press(search,key);
  await assertResults(search,"pytorch","",1,["pytorch"]);
  await press(search,"z");
  await assertResults(search,"pytorchz","",0,[]);
  await press(search,"ctrl+a");
  await press(search,"BackSpace");
  await assertResults(search,"","",total);

  await press(search,"Tab");
  await wait(s=>s.focus==="category","next Tab reaches Category");
  await press(category,"Down");
  await assertResults(category,"","Foundation",foundation.length,foundation);
  await press(category,"Up");
  await assertResults(category,"","",total);
  return {status:"verified",scope:"Owned X11 keyboard and packaged WebKit DOM semantics; no AT-SPI event or screen-reader speech proof.",
    routeMain:true,skipMain:true,nextAfterSkip:"Search components",nextAfterSearch:"Category",tallies};
}

// Standalone read-only projection for the native x86-64 Linux AppImage; not the
// terminal/Flatpak/WSL guide. Only booleans and control boxes leave the document.
export function nativeLinuxFirstGuide(size) {
  const compact=size==="compact",main=document.querySelector("main#view");
  const card=main?.querySelector(".guide-card[data-guide-first]");
  const heading=card?.querySelector("#guide-step-title"),intro=card?.querySelector(":scope > p.quiet");
  const next=card?.querySelector(".actions [data-step='1']");
  const steps=main?.querySelector(".guide-steps");
  const step=compact?main?.querySelector("#host-guide-step"):steps?.querySelector("[data-step='0'][aria-current='step']");
  const text=node=>node?.textContent.trim();
  const selected=compact?step?.selectedOptions[0]:step?.querySelector("span:last-child");
  const second=compact?step?.options[1]:steps?.querySelector("[data-step='1'] span:last-child");
  const pane=main?.closest(".workbench-scroll")?.getBoundingClientRect();
  const clip={left:Math.max(0,pane?.left??0),top:Math.max(0,pane?.top??0),
    right:Math.min(innerWidth,pane?.right??innerWidth),bottom:Math.min(innerHeight,pane?.bottom??innerHeight)};
  const bounds=node=>{
    if(!node?.isConnected||node.closest("[hidden]")||getComputedStyle(node).visibility!=="visible")return null;
    const {left,top,right,bottom}=node.getBoundingClientRect();
    return {left,top,right,bottom};
  };
  const boxes={step:bounds(step),heading:bounds(heading),intro:bounds(intro),next:bounds(next)};
  return {
    nativeLesson:location.hash==="#guide"&&text(heading)==="Choose where your tools run"&&
      text(intro)==="This desktop app works on your Linux computer. You can prepare a Python workspace or set up the supported local inference runtime without first installing the command-line app."&&
      text(second)==="Prepare your workspace"&&text(card?.querySelector("[data-action='skip']"))==="Skip for now"&&text(next)==="Continue",
    selected:(size==="wide"||compact&&step?.value==="0")&&text(selected)===text(heading)&&!!heading,
    aboveFold:Object.values(boxes).every(r=>r&&r.right>r.left&&r.bottom>r.top&&r.left>=clip.left&&r.right<=clip.right&&r.top>=clip.top&&r.bottom<=clip.bottom),
    clip,boxes
  };
}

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
    stage="native-components-keyboard";
    const manifest=JSON.parse(await readFile(new URL("../../../rusty-stack/src/core/fixtures/baseline_manifest.json",import.meta.url),"utf8"));
    const componentViewport=await resize(owner.win,1600,960);
    assertFits(componentViewport,stage);
    report.componentKeyboard=await verifyComponentKeyboard({
      read:()=>execution("return ("+componentKeyboardState.toString()+")()"),
      sendKey:key=>xdo("key","--clearmodifiers",key),
      checkOwner,until,total:manifest.components.length,
      foundation:manifest.components.filter(item=>item.category==="Foundation").map(item=>item.id)
    });
    report.componentKeyboard.viewport={width:componentViewport.width,height:componentViewport.height};
    for (const [size,width,height] of [["compact",600,480],["wide",1600,960]]) {
      await resize(owner.win,width,height);
      stage=size+"-first-run-guide";
      await navigate("guide","Guided setup");
      const step=size==="compact" ? "#host-guide-step" : ".guide-steps [data-step='0'][aria-current='step']";
      const guide=await execution("return ("+nativeLinuxFirstGuide.toString()+")("+quote(size)+");");
      assert.ok(guide.nativeLesson&&guide.selected&&guide.aboveFold,
        "Expected the native Linux first lesson, full selected step and Continue above the fold: "+JSON.stringify(guide));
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
