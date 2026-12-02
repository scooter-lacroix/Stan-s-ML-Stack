import assert from "node:assert/strict";

const titles = Object.freeze({
  overview: "Control room",
  components: "Component library",
  checks: "System checks",
  guide: "Guided setup",
  preferences: "Preferences",
});

export async function verifyRouteFocus({newPage,origin}) {
  for (const [viewport,bridge] of [
    [{width:600,height:660}, {}],
    [{width:1600,height:960}, {}],
    [{width:1000,height:760}, {platform:"windows",native:{schema:1,components:[]}}],
  ]) {
    const page=await newPage({viewport},bridge);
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
    } finally { await page.close(); }
  }
}
