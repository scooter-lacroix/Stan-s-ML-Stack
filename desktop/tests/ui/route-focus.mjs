import assert from "node:assert/strict";

const titles = Object.freeze({
  overview: "Control room",
  components: "Component library",
  checks: "System checks",
  guide: "Guided setup",
  preferences: "Preferences",
});

async function focusIndicator(main) {
  return main.evaluate(node=>{
    const outline=getComputedStyle(node), marker=getComputedStyle(node,"::before");
    const generated=marker.content!=="none" && marker.content!=="normal";
    return {active:node===document.activeElement,visible:node.matches(":focus-visible"),outline:outline.outlineStyle,generated,
      marker:generated && marker.position==="sticky" && marker.borderInlineStartStyle==="solid"
        && parseFloat(marker.borderInlineStartWidth)>=2};
  });
}

async function tabTo(page, selector) {
  for (let step=0;step<12;step++) {
    await page.keyboard.press("Tab");
    if (await page.evaluate(target=>document.activeElement.matches(target),selector)) return;
  }
  assert.fail("Tab did not reach "+selector);
}

async function scrollSnapshot(main, scrollDeep=false) {
  return main.evaluate((node,deep)=>{
    const fixed=matchMedia("(min-width:791px)").matches;
    const scroller=fixed?node.parentElement:document.scrollingElement;
    if (deep) scroller.scrollTop=scroller.scrollHeight;
    const bounds=node.querySelector("#page-title").getBoundingClientRect();
    return {top:scroller.scrollTop,extent:scroller.scrollHeight,mainTop:node.getBoundingClientRect().top,
      headingAbove:bounds.bottom<=(fixed?scroller.getBoundingClientRect().top:0),
      headingVisible:bounds.top>=(fixed?scroller.getBoundingClientRect().top:0)&&bounds.bottom<=innerHeight};
  },scrollDeep);
}

async function verifyLandmarkIndicator(page,origin) {
  const main=page.getByRole("main");
  const keyboard={active:true,visible:true,outline:"none",generated:true,marker:true};
  const pointer={active:true,visible:false,outline:"none",generated:false,marker:false};

  await page.goto(origin+"/?route-focus=skip#components");
  await page.getByRole("main",{name:titles.components,exact:true}).waitFor();
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  await tabTo(page,".skip-link");
  const deep=await scrollSnapshot(main,true);
  assert.ok(deep.headingAbove,"Skip must start with the title above the scrollport");
  await page.keyboard.press("Enter");
  assert.deepEqual(await focusIndicator(main),keyboard);
  const afterSkip=await scrollSnapshot(main);
  assert.ok(afterSkip.headingVisible && afterSkip.top<deep.top,"Skip must bring main content into view");
  assert.match(page.url(),/#components$/,"Skip must not replace the current route hash");
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(()=>document.activeElement.id),"catalog-search");
  assert.equal((await focusIndicator(main)).generated,false,"The landmark cue must clear when a control gains focus");

  // No scroll reset on a keyboard action that intentionally keeps the
  // current route and focuses the main region below its heading.
  await page.goto(origin+"/?route-focus=restore#checks");
  await page.getByRole("main",{name:titles.checks,exact:true}).waitFor();
  await tabTo(page,"#connection");
  const before=await scrollSnapshot(main,true);
  assert.ok(before.headingAbove,"The same-route case must exercise an offscreen heading");
  await page.keyboard.press("Enter");
  assert.deepEqual(await focusIndicator(main),keyboard);
  assert.deepEqual(await scrollSnapshot(main),before,"The focus cue must not move or resize the workbench");

  await page.locator("nav [data-route=components]").click();
  await page.getByRole("main",{name:titles.components,exact:true}).waitFor();
  assert.deepEqual(await focusIndicator(main),pointer);
}

// Stock Chromium's real keyboard/pointer events, with this test's inert host
// bridge. Node identity proves the re-entry mechanism, not rendering speed.
async function verifyUntouchedOverviewReturn(page,origin,width,height) {
  const main=page.locator("#view");
  const route=name=>page.locator("nav [data-route="+name+"]");
  async function open(name) {
    await route(name).press("Enter");
    await page.getByRole("main",{name:titles[name],exact:true}).waitFor();
    await page.getByRole("heading",{name:titles[name],exact:true,level:1}).waitFor();
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
  }
  await page.goto(origin+"/?overview-return=quiet#overview");
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  const announcement=page.locator("#announcement");
  const status=await announcement.textContent();
  const roots=await main.evaluateHandle(node=>Array.from(node.childNodes));
  try {
    assert.equal(await roots.evaluate(nodes=>nodes.length),4);
    await open("components");
    assert.equal(await roots.evaluate(nodes=>nodes.every(node=>node.parentNode===null)),true);
    const search=page.getByRole("searchbox",{name:"Search components",exact:true});
    await search.pressSequentially("rocm");
    const count=()=>page.locator("#catalog-list [data-library-row]:not([hidden])").count();
    assert.equal(await count(),2);
    await search.press("Control+a");
    await search.press("Backspace");
    assert.equal(await count(),22);
    // Re-entry uses the currently active scroll container, not the one in use
    // at departure. The scrolled catalog must not hide the returned landmark.
    await page.setViewportSize(width<791?{width:1600,height:960}:{width:600,height:480});
    assert.ok((await scrollSnapshot(main,true)).headingAbove);
    await open("overview");
    assert.ok((await scrollSnapshot(main)).headingVisible);
    assert.equal(await roots.evaluate(nodes=>nodes.every((node,index)=>node===document.getElementById("view").childNodes[index])),true);
    assert.equal(await announcement.textContent(),status);
    assert.equal(await page.evaluate(()=>window.fixtureCalls.filter(([command])=>command==="probe_runtime").length),1);
  } finally {
    await roots.dispose();
    await page.setViewportSize({width,height});
  }

  // Press on the original action, use the rail to leave and return before
  // release, and require fresh controls rather than resurrecting that target.
  await page.goto(origin+"/?overview-return=held#overview");
  const check=page.getByRole("button",{name:"Check installed components",exact:true});
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  const previous=await check.elementHandle();
  assert.ok(previous);
  await check.hover();
  await page.mouse.down();
  try {
    await open("components");
    await open("overview");
    assert.equal(await previous.evaluate(node=>node.isConnected),false);
  } finally {
    await page.mouse.up();
    await previous.dispose();
  }
  assert.equal(await page.evaluate(()=>window.fixtureCalls.some(([command])=>command==="run_check")),false);
}

// Exact native-Linux catalog route, real keyboard/mouse, inert host bridge.
async function verifyUntouchedComponentsReturn(page,origin,width,height) {
  const main=page.locator("#view");
  const route=name=>page.locator("nav [data-route="+name+"]");
  const search=page.getByRole("searchbox",{name:"Search components",exact:true});
  const category=page.getByRole("combobox",{name:"Category",exact:true});
  const row=page.getByRole("button",{name:"ROCm",exact:true});
  const count=()=>page.locator("#catalog-list [data-library-row]:not([hidden])").count();
  async function open(name) {
    await route(name).press("Enter");
    await page.getByRole("main",{name:titles[name],exact:true}).waitFor();
    await page.getByRole("heading",{name:titles[name],exact:true,level:1}).waitFor();
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
  }
  await page.goto(origin+"/?catalog-return=quiet#overview");
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  await open("components");
  const nodes=await main.evaluateHandle(node=>[node.firstChild,...node.querySelectorAll("*")]);
  const exact=()=>nodes.evaluate(old=>{
    const view=document.getElementById("view"),current=[view.firstChild,...view.querySelectorAll("*")];
    return {same:old.length===current.length&&old.every((item,i)=>item===current[i]),count:current.length};
  });
  try {
    const baseline=await exact();
    assert.ok(baseline.same&&baseline.count>100,"Use the real complete catalog, not an empty fixture");
    await search.pressSequentially("rocm");
    assert.equal(await count(),2);
    await search.press("Control+a");
    await search.press("Backspace");
    assert.equal(await count(),22);
    // Both physical and logical route state must be reset on return.
    assert.ok((await scrollSnapshot(main,true)).headingAbove);
    await open("overview");
    assert.equal(await nodes.evaluate(old=>old.every(node=>!node.isConnected)),true);
    const other=width<1150?{width:1600,height:960}:{width:600,height:480};
    const parkedHidden=await nodes.evaluate(old=>old.find(node=>node.id==="library-inspector").hidden);
    await page.setViewportSize(other);
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
    assert.equal(await nodes.evaluate(old=>old.find(node=>node.id==="library-inspector").hidden),parkedHidden,
      "Departing media listeners must not update the detached inspector");
    await open("components");
    assert.deepEqual(await exact(),baseline,"Reuse every real catalog DOM element on the clean direct return");
    assert.equal((await scrollSnapshot(main)).top,0);
    assert.equal(await search.inputValue(),"");
    assert.equal(await category.inputValue(),"");
    assert.equal(await count(),22);
    assert.equal(await page.locator("#library-inspector").count(),1);
    assert.equal(await page.locator("#library-inspector").evaluate(node=>node.hidden),other.width<1150);
    await page.keyboard.press("Tab");
    assert.equal(await search.evaluate(node=>node===document.activeElement),true);
    await search.pressSequentially("rocm");
    assert.equal(await count(),2);
    await search.press("Control+a");
    await search.press("Backspace");
    assert.equal(await count(),22);

    await open("overview");
    await open("components");
    assert.deepEqual(await exact(),baseline,"A second clean bounce still retains the original catalog elements");
    assert.equal((await scrollSnapshot(main)).top,0);

    // A pending pointer press must never be resurrected on the retained root.
    await row.hover();
    await page.mouse.down();
    try {
      await open("overview");
      await open("components");
      assert.equal(await nodes.evaluate(old=>old.every(node=>!node.isConnected)),true);
    } finally { await page.mouse.up(); }
    assert.equal(await row.getAttribute("aria-expanded"),"false");
    assert.equal(await page.locator("#library-inspector").count(),1);
    await row.press("Enter");
    assert.equal(await row.getAttribute("aria-expanded"),"true");
    await page.keyboard.press("Escape");
    assert.equal(await row.getAttribute("aria-expanded"),"false");

    // Interactions outside the neutral filters or an intervening route retire
    // the old nodes, but the latest catalog remains fully functional.
    const touched=await row.elementHandle();
    try {
      await open("overview");
      await open("components");
      assert.equal(await touched.evaluate(node=>node.isConnected),false);
    } finally { await touched.dispose(); }
    const indirect=await row.elementHandle();
    try {
      await open("overview");
      await open("guide");
      await open("components");
      assert.equal(await indirect.evaluate(node=>node.isConnected),false);
    } finally { await indirect.dispose(); }
    assert.equal(await count(),22);
    // An already departing input must not change filters or leave an
    // inconsistent cached field if the hash changes before its handler.
    await search.evaluate(field=>document.addEventListener("input",event=>{
      if (event.target===field) location.hash="overview";
    },{capture:true,once:true}));
    await search.press("r");
    await page.getByRole("main",{name:titles.overview,exact:true}).waitFor();
    await open("components");
    assert.equal(await search.inputValue(),"");
    assert.equal(await count(),22);
    assert.equal(await page.evaluate(()=>window.fixtureCalls.some(([name])=>name==="run_check")),false);
  } finally {
    await nodes.dispose();
    await page.setViewportSize({width,height});
  }
}

// A real keyboard initiates the check. Only its host reply is an inert,
// deliberately controlled fixture so the same races can be ordered explicitly.
async function verifyQuickCheckVisits({newPage,origin},width,height) {
  const page=await newPage({viewport:{width,height}},{deferOverviewInventory:true});
  const main=page.locator("#view"), announcement=page.locator("#announcement");
  const rail=name=>page.locator("nav [data-route="+name+"]");
  const launcher=page.getByRole("button",{name:"Check installed components",exact:true});
  const observed=[{component_id:"rocm",label:"ROCm",installed:true}];
  const calls=()=>page.evaluate(()=>window.fixtureCalls.filter(([command])=>command==="run_check"));
  const hasFocus=locator=>locator.evaluate(node=>document.activeElement===node);
  async function arrive(name) {
    await page.getByRole("heading",{name:titles[name],exact:true,level:1}).waitFor();
    await page.getByRole("main",{name:titles[name],exact:true}).waitFor();
    assert.equal(await hasFocus(main),true);
  }
  async function open(name) {
    await rail(name).press("Enter");
    await arrive(name);
  }
  async function load(name) {
    await page.goto(origin+"/?quick-check-visit="+name+"#overview");
    await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
    assert.equal(await launcher.isEnabled(),true);
  }
  async function start(button=launcher) {
    await button.press("Enter");
    await page.waitForFunction(()=>typeof window.finishOverviewInventory==="function");
    assert.equal(await announcement.textContent(),"Installation verification started.");
    assert.deepEqual(await calls(),[["run_check",{kind:"verify"}]]);
  }
  async function finish() {
    await page.evaluate(items=>window.finishOverviewInventory(items),observed);
    await page.waitForFunction(()=>document.getElementById("announcement").textContent==="Installation verification finished.");
  }
  async function inventory() {
    assert.equal(await page.getByRole("meter").getAttribute("value"),"1");
    assert.equal(await page.locator("#overview-inventory-reading").textContent(),"1 detected");
  }
  try {
    // No committed visit occurs when hashes coalesce. The uninterrupted
    // check must still restore its focused launcher from the pending landmark.
    await load("same");
    await start();
    assert.equal(await hasFocus(main),true);
    await page.evaluate(()=>{location.hash="components";location.hash="overview";});
    await finish();
    await inventory();
    assert.equal(await hasFocus(launcher),true);

    await load("moved");
    await start();
    await page.keyboard.press("Tab");
    const cancel=page.getByRole("button",{name:"Cancel check",exact:true});
    assert.equal(await hasFocus(cancel),true);
    await page.keyboard.press("Tab");
    const browse=page.getByRole("link",{name:"Browse components",exact:true});
    assert.equal(await hasFocus(browse),true);
    await finish();
    await inventory();
    assert.equal(await hasFocus(browse),true);

    await load("returned");
    const original=await launcher.elementHandle();
    assert.ok(original);
    try {
      await start();
      await open("components");
      await open("overview");
      assert.equal(await original.evaluate(node=>node.isConnected),false);
      assert.equal(await launcher.isDisabled(),true);
      await finish();
      await inventory();
      assert.ok((await scrollSnapshot(main)).headingVisible);
      assert.equal(await hasFocus(main),true,"a completed check must not focus a new Overview visit's launcher");
    } finally { await original.dispose(); }

    // Resolve before hashchange commits. The report is still accepted, but
    // neither a fleeting old-route focus nor a second check belongs here.
    // A real host-state change while the detached catalog is parked must
    // invalidate it even though the subsequent navigation is direct.
    await load("catalog-invalidate");
    await open("components");
    const catalogBeforeCheck=await page.locator("#catalog-list").elementHandle();
    try {
      await open("overview");
      assert.equal(await catalogBeforeCheck.evaluate(node=>node.isConnected),false);
      await start();
      await finish();
      await open("components");
      assert.equal(await catalogBeforeCheck.evaluate(node=>node.isConnected),false);
      assert.equal(await page.locator("#catalog-list [data-library-row]").count(),22);
    } finally { await catalogBeforeCheck.dispose(); }

    await load("departing-result");
    await start();
    assert.equal(await hasFocus(main),true);
    await page.evaluate(items=>{
      window.departingCheckFocus=[];
      document.addEventListener("focusin",event=>{
        if (event.target.matches('[data-check="verify"]')) window.departingCheckFocus.push(location.hash);
      });
      location.hash="components";
      window.finishOverviewInventory(items);
    },observed);
    await arrive("components");
    assert.deepEqual(await page.evaluate(()=>window.departingCheckFocus),[]);
    assert.equal(await announcement.textContent(),"Installation verification finished.");
    await open("overview");
    await inventory();

    await load("departing-command");
    await launcher.evaluate(button=>document.addEventListener("click",event=>{
      if (!button.contains(event.target)) return;
      window.departingCheck={trusted:event.isTrusted,owned:document.getElementById("view").contains(button),
        prevented:event.defaultPrevented};
      location.hash="components";
    },{capture:true,once:true}));
    await launcher.press("Enter");
    await arrive("components");
    assert.deepEqual(await page.evaluate(()=>window.departingCheck),{trusted:true,owned:true,prevented:false});
    assert.deepEqual(await calls(),[],"a departing view's trusted click must not dispatch the check");
    assert.notEqual(await announcement.textContent(),"Installation verification started.");
    // The real, current Checks action still owns its ordinary report flow.
    await open("checks");
    await start(page.getByRole("button",{name:"Run installation verification",exact:true}));
    const report=page.locator("#operation-title");
    assert.equal(await hasFocus(report),true);
    await finish();
    const verified=page.getByRole("list",{name:"Verified components",exact:true});
    assert.equal(await verified.getByRole("listitem").count(),1);
    assert.equal(await verified.getByText("ROCm",{exact:true}).count(),1);
    assert.equal(await verified.getByText("Detected",{exact:true}).count(),1);
    assert.equal(await hasFocus(report),true);
  } finally { await page.close(); }
}

// Real keyboard/pointer events; the CLI result and cancel replies are inert.
async function verifyOverviewStop({newPage,origin},width,height) {
  const forcedColors=width===600?"active":"none";
  const page=await newPage({viewport:{width,height},forcedColors},{deferOverviewInventory:true,deferQuickCancel:true,smoke:false});
  const stop=page.locator("#overview-cancel-check"), main=page.locator("#view");
  const detail=page.locator("#overview-activity-detail");
  const requests=()=>page.evaluate(()=>window.fixtureCalls.filter(([command])=>command==="cancel_check").length);
  try {
    await page.goto(origin+"/?quick-check-visit=cancel#overview");
    await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
    await page.getByRole("button",{name:"Check installed components",exact:true}).press("Enter");
    await page.waitForFunction(()=>typeof window.finishOverviewInventory==="function");
    await page.keyboard.press("Tab");
    await stop.evaluate(button=>{
      window.fixtureOverviewStop=button;
      window.fixtureStopClicks=[];
      button.addEventListener("click",event=>window.fixtureStopClicks.push({
        trusted:event.isTrusted, pointer:event.detail>0,
      }));
    });
    const sameFocused=()=>stop.evaluate(button=>button===window.fixtureOverviewStop && document.activeElement===button);
    assert.equal(await sameFocused(),true);

    await page.keyboard.press("Enter");
    await page.waitForFunction(()=>typeof window.finishQuickCancel==="function");
    assert.equal(await stop.getAttribute("aria-disabled"),"true");
    assert.equal(await stop.textContent(),"Requesting cancellation…");
    assert.equal(await detail.textContent(),"Waiting for the cancellation request to be accepted.");
    assert.equal(await sameFocused(),true);
    assert.deepEqual(await stop.evaluate(button=>({
      cursor:getComputedStyle(button).cursor, transform:getComputedStyle(button).transform,
      forced:matchMedia("(forced-colors: active)").matches,
    })),{cursor:"not-allowed",transform:"none",forced:forcedColors==="active"});
    await page.keyboard.press("Enter");
    await stop.scrollIntoViewIfNeeded();
    const bounds=await stop.boundingBox();
    assert.ok(bounds);
    await page.mouse.click(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
    assert.deepEqual(await page.evaluate(()=>window.fixtureStopClicks),[
      {trusted:true,pointer:false},{trusted:true,pointer:false},{trusted:true,pointer:true},
    ]);
    assert.equal(await requests(),1,"pending keyboard and pointer attempts must not start another cancellation");

    await page.evaluate(()=>window.finishQuickCancel(false));
    await page.waitForFunction(text=>document.getElementById("overview-activity-detail").textContent===text,"Fixture cancellation was refused.");
    assert.equal(await stop.getAttribute("aria-disabled"),"false");
    assert.equal(await stop.textContent(),"Cancel check");
    assert.equal(await sameFocused(),true);
    await page.locator('nav [data-route="components"]').press("Enter");
    await page.getByRole("main",{name:titles.components,exact:true}).waitFor();
    await page.locator('nav [data-route="overview"]').press("Enter");
    await page.getByRole("main",{name:titles.overview,exact:true}).waitFor();
    assert.equal(await detail.textContent(),"Fixture cancellation was refused.");
    assert.equal(await stop.evaluate(button=>button!==window.fixtureOverviewStop),true);
    assert.equal(await requests(),1,"route return must not retry");
    assert.equal(await main.evaluate(node=>document.activeElement===node),true);
    await page.keyboard.press("Tab");
    assert.equal(await stop.evaluate(node=>document.activeElement===node),true);
    await page.keyboard.press("Enter");
    await page.waitForFunction(()=>typeof window.finishQuickCancel==="function");
    await page.evaluate(()=>window.finishQuickCancel(true));
    await page.waitForFunction(text=>document.getElementById("overview-activity-detail").textContent===text,"Waiting for the check to stop.");
    assert.equal(await stop.textContent(),"Stopping…");
    assert.equal(await stop.getAttribute("aria-disabled"),"true");
    assert.equal(await stop.evaluate(node=>document.activeElement===node),true);
    assert.equal(await requests(),2);
    assert.equal(await page.locator("#announcement").textContent(),"Cancellation requested. Waiting for the check to stop.");

    await page.evaluate(()=>window.finishOverviewInventory(null));
    await stop.waitFor({state:"hidden"});
    await page.waitForFunction(()=>document.getElementById("announcement").textContent==="Installation verification cancelled.");
    assert.equal(await main.evaluate(node=>document.activeElement===node),true,"settlement must not focus a previous visit's launcher");
    assert.equal(await requests(),2);
  } finally { await page.close(); }
}

// A trusted activation can still belong to the departing view. Keep an
// already running check until the user explicitly stops it from the live route.
async function verifyDepartingQuickCancel({newPage,origin},width,height) {
  const page=await newPage({viewport:{width,height}},
    {deferOverviewInventory:true,deferQuickCancel:true,smoke:false});
  const requests=()=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="cancel_check").length);
  try {
    for (const route of ["overview","checks"]) {
      const destination=route==="overview"?"components":"preferences";
      const start=route==="overview"?"Check installed components":"Run installation verification";
      await page.goto(origin+"/?departing-quick-cancel="+route+"#"+route);
      await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
      await page.getByRole("button",{name:start,exact:true}).press("Enter");
      await page.waitForFunction(()=>typeof window.finishOverviewInventory==="function");
      const cancel=page.getByRole("button",{name:"Cancel check",exact:true});
      await cancel.evaluate((button,next)=>{
        document.addEventListener("click",event=>{
          if (!button.contains(event.target)) return;
          window.departingQuickCancel={trusted:event.isTrusted,owned:document.getElementById("view").contains(button)};
          location.hash=next;
        },{capture:true,once:true});
      },destination);
      await cancel.press("Enter");
      await page.getByRole("main",{name:titles[destination],exact:true}).waitFor();
      assert.deepEqual(await page.evaluate(()=>window.departingQuickCancel),{trusted:true,owned:true});
      assert.equal(await requests(),0);
      assert.deepEqual(await page.evaluate(()=>[
        typeof window.finishOverviewInventory,typeof window.finishQuickCancel,
      ]),["function","undefined"],"the admitted check is still running with no Cancel request");

      await page.locator('nav [data-route="'+route+'"]').press("Enter");
      await page.getByRole("main",{name:titles[route],exact:true}).waitFor();
      assert.equal(await requests(),0,"a new visit cannot replay the previous control");
      await cancel.press("Enter");
      await page.waitForFunction(()=>typeof window.finishQuickCancel==="function");
      assert.equal(await requests(),1);
      await page.evaluate(()=>window.finishQuickCancel(true));
      const announcement=page.locator("#announcement");
      await page.waitForFunction(()=>document.getElementById("announcement").textContent===
        "Cancellation requested. Waiting for the check to stop.");
      assert.equal(await page.evaluate(()=>typeof window.finishOverviewInventory),"function");
      await page.evaluate(()=>window.finishOverviewInventory(null));
      await page.waitForFunction(()=>document.getElementById("announcement").textContent==="Installation verification cancelled.");
      assert.equal(await announcement.textContent(),"Installation verification cancelled.");
      assert.equal(await requests(),1);
    }
  } finally { await page.close(); }
}

// Arm before the real key, not from a hashchange listener on Window: the
// browser's at-target dispatch can invoke the App before the later listener.
function observeCatalogVisibility() {
  const rowPrototype=HTMLLIElement.prototype;
  const own=Object.getOwnPropertyDescriptor(rowPrototype,"hidden");
  const hidden=own??Object.getOwnPropertyDescriptor(HTMLElement.prototype,"hidden");
  if (typeof hidden?.get!=="function" || typeof hidden?.set!=="function")
    throw Error("The browser's normal row visibility accessor is unavailable.");
  const view=document.getElementById("view");
  let sample=null;
  const owns=row=>row.parentElement?.id==="catalog-list" && view.contains(row) && row.hasAttribute("data-library-row");
  const observeInput=event=>{
    if (!sample || event.target.id!=="catalog-search" || !view.contains(event.target)) return;
    sample.inputs++;
    if (event.isTrusted) sample.trustedInputs++;
  };
  view.addEventListener("input",observeInput,true);
  Object.defineProperty(rowPrototype,"hidden",{
    ...hidden,get(){
      if (sample && owns(this)) sample.reads++;
      return hidden.get.call(this);
    },set(value){
      if (sample && owns(this)) sample.writes++;
      hidden.set.call(this,value);
    }
  });
  return {
    arm(mode="entry"){
      const list=view.querySelector("#catalog-list");
      const label=view.getAttribute("aria-label");
      if (sample || !(mode==="entry"?label==="Control room"&&!list:label==="Component library"&&list))
        throw Error("The old or current library was not owned at the expected transition.");
      sample={reads:0,writes:0,inputs:0,trustedInputs:0};
    },
    take(){
      const list=view.querySelector("#catalog-list");
      const visible=list?.querySelector("[data-library-row]:not([hidden])");
      const invisible=list?.querySelector("[data-library-row][hidden]");
      if (!sample || !(visible||invisible)) throw Error("No owned catalog was observed.");
      const counters={...sample};
      // Prove the accessor works on the actual rows and exclude these
      // test reads from the product count in both visibility states.
      const calibrated=(!visible||visible.hidden===false) && (!invisible||invisible.hidden===true)
        && sample.reads-counters.reads===Number(Boolean(visible))+Number(Boolean(invisible));
      sample=null;
      return {...counters,calibrated};
    },
    stop(){
      sample=null;
      view.removeEventListener("input",observeInput,true);
      if (own) Object.defineProperty(rowPrototype,"hidden",own);
      else delete rowPrototype.hidden;
    }
  };
}

async function verifyComponentsVisibilityCustody(page,origin,width,height) {
  await page.goto(origin+"/?components-visible=owned#overview");
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  const witness=await page.evaluateHandle(observeCatalogVisibility);
  const route=name=>page.locator("nav [data-route="+name+"]");
  const main=page.locator("#view");
  const tally=page.locator("#library-results-count");
  const search=page.getByRole("searchbox",{name:"Search components",exact:true});
  const category=page.getByRole("combobox",{name:"Category",exact:true});
  const checked=page.getByRole("checkbox",{name:"Select ROCm for review",exact:true});
  const visible=()=>page.locator("#catalog-list [data-library-row]:not([hidden])").count();
  async function open(name) {
    await route(name).press("Enter");
    await page.getByRole("main",{name:titles[name],exact:true}).waitFor();
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
  }
  async function entry(expected,writes) {
    await route("components").focus();
    await witness.evaluate(probe=>probe.arm());
    await page.keyboard.press("Enter");
    // Observe completion without opening an accessibility locator that could
    // itself read visibility while the sample is still armed.
    await page.waitForFunction(()=>{
      const view=document.getElementById("view");
      return view.getAttribute("aria-label")==="Component library" &&
        Boolean(view.querySelector("#catalog-list > [data-library-row]"));
    });
    assert.deepEqual(await witness.evaluate(probe=>probe.take()),{reads:0,writes,inputs:0,trustedInputs:0,calibrated:true});
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
    assert.equal(await visible(),expected);
    assert.equal(await tally.textContent(),expected+" of 22 shown");
  }
  async function typing(press,expected,writes) {
    await witness.evaluate(probe=>probe.arm("typing"));
    await press();
    assert.deepEqual(await witness.evaluate(probe=>probe.take()),{reads:0,writes,inputs:1,trustedInputs:1,calibrated:true});
    assert.equal(await visible(),expected);
    assert.equal(await tally.textContent(),expected+" of 22 shown");
    assert.equal(await search.evaluate(node=>node===document.activeElement),true);
  }
  try {
    await entry(22,0);
    await search.focus();
    await typing(()=>page.keyboard.insertText("rocm"),2,20);
    await search.press("ControlOrMeta+a");
    await typing(()=>page.keyboard.press("Backspace"),22,20);
    for (const [key,shown,writes] of [["r",18,4],["o",4,14],["c",2,2],["m",2,0]]) {
      await typing(()=>page.keyboard.press(key),shown,writes);
    }
    await typing(()=>page.keyboard.press("Space"),2,0); // Equal normalized filter.
    await typing(()=>page.keyboard.press("Backspace"),2,0);
    await category.press("ArrowDown");
    assert.equal(await category.inputValue(),"Foundation");
    await checked.press("Space");
    assert.equal(await checked.isChecked(),true);
    await search.press("End");
    await page.keyboard.press("-");
    assert.equal(await tally.textContent(),"1 of 22 shown");
    await open("overview");
    // An active filter still hides the same 21 newly created rows.
    await entry(1,21);
    assert.equal(await search.inputValue(),"rocm-");
    assert.equal(await category.inputValue(),"Foundation");
    assert.equal(await page.locator("#library-hidden-selected").textContent(),"1 selection is hidden by filters.");
    assert.equal(await page.locator('input[data-component="rocm"]').isChecked(),true);

    const row=page.getByRole("button",{name:"ROCm SMI",exact:true});
    await row.press("Enter");
    const detail=page.getByRole("region",{name:"ROCm SMI",exact:true});
    const heading=detail.getByRole("heading",{name:"ROCm SMI",exact:true});
    await heading.waitFor();
    const docked=()=>detail.evaluate(node=>node.parentElement.classList.contains("library-inspector-dock"));
    assert.equal(await docked(),width>=1150);
    await page.setViewportSize(width<1150?{width:1600,height:960}:{width:600,height:480});
    await page.waitForFunction(wide=>document.getElementById("library-inspector").parentElement
      .classList.contains("library-inspector-dock")===wide,width<1150);
    assert.equal(await heading.evaluate(node=>document.activeElement===node),true);

    await search.press("ControlOrMeta+a");
    await search.press("Backspace");
    assert.equal(await tally.textContent(),"2 of 22 shown");
    await category.press("ArrowUp");
    assert.equal(await category.inputValue(),"");
    assert.equal(await tally.textContent(),"22 of 22 shown");
    assert.equal(await page.locator("#library-hidden-selected").isHidden(),true);
    await open("overview");
    await entry(22,0);
    assert.equal(await checked.isChecked(),true);
    assert.equal(await page.locator("#selection-count").textContent(),"1 selected across all filters");
  } finally {
    await witness.evaluate(probe=>probe.stop());
    await witness.dispose();
    await page.setViewportSize({width,height});
  }
}

// The ordinary Windows target switch must not run from a select control
// that lost its route. Only the test reply is a fixture, not the key input.
async function verifyDepartingTargetChange({newPage,origin},width,height,bridge) {
  const page=await newPage({viewport:{width,height}},{...bridge,smoke:false});
  const picker=page.locator("#windows-execution-target"), scope=page.locator("#platform");
  const overview=page.locator('nav [data-route="overview"]');
  const calls=()=>page.evaluate(()=>window.fixtureCalls
    .filter(([name])=>["wsl_request_connection","probe_runtime","wsl_disconnect"].includes(name)));
  try {
    await page.goto(origin+"/?target-ownership=departure#overview");
    await page.waitForFunction(()=>document.getElementById("platform").textContent==="Windows (this PC)");
    const depart=async key=>{
      await picker.evaluate(control=>{
        document.addEventListener("change",event=>{
          if (event.target!==control) return;
          window.departingTargetChange={control,trusted:event.isTrusted,owned:document.getElementById("view").contains(control)};
          location.hash="preferences";
        },{capture:true,once:true});
      });
      await picker.press(key);
      await page.getByRole("main",{name:titles.preferences,exact:true}).waitFor();
      return page.evaluate(()=>{
        const {trusted,owned,control}=window.departingTargetChange;
        return {trusted,owned,value:control.value};
      });
    };

    assert.deepEqual(await depart("End"),{trusted:true,owned:true,value:"native"});
    assert.equal(await scope.textContent(),"Windows (this PC)");
    assert.deepEqual(await calls(),[]);
    await overview.press("Enter");
    await page.getByRole("main",{name:titles.overview,exact:true}).waitFor();
    await picker.press("End");
    const review=page.getByRole("button",{name:"Review WSL connection",exact:true});
    await review.waitFor();
    assert.deepEqual(await calls(),[],"Selecting WSL does not yet review or probe it.");
    await review.press("Enter");
    await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();

    assert.deepEqual(await depart("Home"),{trusted:true,owned:true,value:"wsl2"});
    assert.equal(await scope.textContent(),"Windows / WSL");
    const admitted=await calls();
    assert.deepEqual(admitted.map(([name])=>name),["wsl_request_connection","probe_runtime"]);
    const admittedView=admitted[1][1].wslView;
    await overview.press("Enter");
    await page.getByRole("main",{name:titles.overview,exact:true}).waitFor();
    await picker.press("Home");
    await page.waitForFunction(()=>document.getElementById("platform").textContent==="Windows (this PC)");
    assert.deepEqual((await calls()).slice(2),[["wsl_disconnect",{wslView:admittedView}]]);
  } finally { await page.close(); }
}

// Observe only the real pane/landmark APIs, not elapsed time. A zero scroll
// write and a preventScroll focus can both require layout of their current
// contents. The route must already own its destination tree at each call.
async function verifyCatalogLandingOrder(page,origin) {
  await page.goto(origin+"/?route-landing#components");
  await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
  const field=page.getByRole("searchbox",{name:"Search components"});
  await field.focus();
  await page.keyboard.type("rocm");
  await page.getByText("2 of 22 shown",{exact:true}).waitFor();
  await page.keyboard.press("Control+a");
  await page.keyboard.press("Backspace");
  await page.getByText("22 of 22 shown",{exact:true}).waitFor();
  const pane=page.locator(".workbench-scroll");
  const startedDeep=await pane.evaluate(element=>{element.scrollTop=element.scrollHeight;return element.scrollTop;});
  assert.ok(startedDeep>0,"Catalog must start scrolled below its origin");
  await pane.evaluate(element=>{
    const main=document.getElementById("view"),observations=[];
    const record=(kind,value)=>observations.push([kind,location.hash,main.querySelector("#page-title")?.textContent,value]);
    let target=element,descriptor;
    while(target && !(descriptor=Object.getOwnPropertyDescriptor(target,"scrollTop")))target=Object.getPrototypeOf(target);
    if(!descriptor?.get || !descriptor?.set)throw Error("Native scrollTop accessor not available");
    Object.defineProperty(element,"scrollTop",{configurable:true,get(){return descriptor.get.call(this);},
      set(value){record("scroll",value);return descriptor.set.call(this,value);}});
    const focus=main.focus;
    main.focus=function(options){record("focus",options?.preventScroll);return Reflect.apply(focus,this,arguments);};
    window.__rustyLandingObservations=observations;
  });
  async function checkLanding(route) {
    const name=titles[route];
    await page.getByRole("heading",{name,level:1,exact:true}).waitFor();
    const receipt=await pane.evaluate(element=>({
      steps:window.__rustyLandingObservations.splice(0),
      top:element.scrollTop,active:document.activeElement.id
    }));
    assert.deepEqual(receipt,{steps:[["scroll","#"+route,name,0],["focus","#"+route,name,true]],top:0,active:"view"},
      "Synchronous route landing may only scroll/focus the committed destination");
  }
  for(const route of ["overview","components"]) {
    await page.locator('nav [data-route="'+route+'"]').focus();
    await page.keyboard.press("Enter");
    await checkLanding(route);
  }
  // Browser history can leave an actual departing control focused. No old
  // search field should win focus on the destination or regain it on return.
  await field.focus();
  await page.keyboard.type("rocm");
  await page.getByText("2 of 22 shown",{exact:true}).waitFor();
  await page.goBack();await checkLanding("overview");
  await page.goForward();await checkLanding("components");
  assert.equal(await field.inputValue(),"rocm");
  await page.getByText("2 of 22 shown",{exact:true}).waitFor();
}

export async function verifyRouteFocus({newPage,origin}) {
  for (const [settings,bridge] of [
    [{width:600,height:480}, {}],
    [{width:1600,height:960}, {}],
    [{width:1000,height:760}, {platform:"windows",native:{schema:1,components:[]}}],
    [{width:300,height:480,deviceScaleFactor:2,forcedColors:"active"}, {}],
  ]) {
    const {width,height,...options}=settings;
    const page=await newPage({viewport:{width,height},...options},bridge);
    const main=page.locator("#view");
    const route=key=>page.locator("nav [data-route="+key+"]");
    async function witness(key) {
      await page.getByRole("heading",{name:titles[key],exact:true,level:1}).waitFor();
      await page.getByRole("main",{name:titles[key],exact:true}).waitFor();
    }
    async function focused(key) {
      await witness(key);
      const state=await main.evaluate(node=>({active:node===document.activeElement,witness:node.dataset.qaFocusName}));
      assert.deepEqual(state,{active:true,witness:titles[key]},
        "route focus must have the destination's name when granted");
    }
    try {
      for (const key of Object.keys(titles)) {
        await page.goto(origin+"/#"+key);
        await witness(key);
      }
      await main.evaluate(node=>{
        // Some headless browsers don't emit a focus event for an inactive
        // window. Observe the actual focus call, then check activeElement.
        const focus=node.focus;
        node.focus=function(...args) {
          node.dataset.qaFocusName=node.getAttribute("aria-label")??"";
          return Reflect.apply(focus,this,args);
        };
      });
      for (const key of ["components","checks","guide","overview"]) {
        await route(key).focus();
        await page.keyboard.press("Enter");
        await focused(key);
        assert.deepEqual(await focusIndicator(main),{active:true,visible:true,outline:"none",generated:true,marker:true});
        await page.keyboard.press("Tab");
        assert.ok(await main.evaluate(node=>node!==document.activeElement&&node.contains(document.activeElement)),
          "Tab after the focused route must enter its content");
      }
      await page.goBack();
      await focused("guide");
      await page.locator(".skip-link").focus();
      await page.keyboard.press("Enter");
      await focused("guide");
      assert.match(page.url(),/#guide$/);
      await page.goForward();
      await focused("overview");
      // The empty native-Windows fixture is not a deep-scroll test.
      if (!bridge.platform) await verifyLandmarkIndicator(page,origin);
      if (!bridge.platform && width===1600) await verifyCatalogLandingOrder(page,origin);
      if (!bridge.platform && (width===600||width===1600)) {
        await verifyUntouchedOverviewReturn(page,origin,width,height);
        await verifyUntouchedComponentsReturn(page,origin,width,height);
        await verifyComponentsVisibilityCustody(page,origin,width,height);
      }
    } finally { await page.close(); }
    if (!bridge.platform && (width===600||width===1600)) {
      await verifyQuickCheckVisits({newPage,origin},width,height);
      await verifyOverviewStop({newPage,origin},width,height);
      await verifyDepartingQuickCancel({newPage,origin},width,height);
    } else if (bridge.platform==="windows") {
      await verifyDepartingTargetChange({newPage,origin},width,height,bridge);
    }
  }
}
