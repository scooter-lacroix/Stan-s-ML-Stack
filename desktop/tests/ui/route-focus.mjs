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
      if (!bridge.platform && (width===600||width===1600)) await verifyUntouchedOverviewReturn(page,origin,width,height);
    } finally { await page.close(); }
  }
}
