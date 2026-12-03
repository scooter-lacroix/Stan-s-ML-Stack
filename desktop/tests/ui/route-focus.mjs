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
    } finally { await page.close(); }
  }
}
