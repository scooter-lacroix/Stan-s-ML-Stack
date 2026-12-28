import assert from "node:assert/strict";

const diagnosticsAssets = new Set(["/frame-diagnostics.mjs","/frame-timing.mjs"]);
const moduleRequests = page => {
  const requests=[];
  page.on("request",request => {
    const pathname=new URL(request.url()).pathname;
    if (diagnosticsAssets.has(pathname)) requests.push(pathname);
  });
  return requests;
};
async function delayFrameTiming(page) {
  let release;
  const gate=new Promise(resolve => {release=resolve;});
  await page.route("**/frame-timing.mjs",async route => {
    await gate;
    await route.continue();
  });
  return release;
}
const loadFrame = page => page.getByRole("button",{name:"Measure frame timing",exact:true});
const startFrame = page => page.getByRole("button",{name:"Start 8-second capture",exact:true});

export async function verifyFrameLoader(newPage,origin) {
  const departed = await newPage();
  const releaseDeparted = await delayFrameTiming(departed);
  try {
    await departed.goto(origin + "/#checks");
    const checkLinks=departed.getByRole("navigation");
    const timingRequest=departed.waitForRequest("**/frame-timing.mjs");
    await loadFrame(departed).click();
    await timingRequest;
    await checkLinks.getByRole("link",{name:"Workspace",exact:true}).click();
    await departed.getByRole("heading",{name:"Control room"}).waitFor();
    await checkLinks.getByRole("link",{name:"Checks",exact:true}).click();
    // The main landmark persists across routes; wait for Checks to commit.
    await departed.getByRole("heading",{name:"System checks",exact:true}).waitFor();
    const main=departed.getByRole("main");
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
    releaseDeparted();
    // Explicitly await evaluation of the same module map, beyond receipt of
    // the response, so a late stale open cannot slip through the assertion.
    await departed.evaluate(()=>import("./frame-diagnostics.mjs"));
    assert.equal(await main.evaluate(node=>node===document.activeElement),true);
    assert.equal(await startFrame(departed).count(),0);
    assert.equal(await loadFrame(departed).isEnabled(),true);
    await loadFrame(departed).click();
    await startFrame(departed).waitFor();
  } finally { releaseDeparted(); await departed.close(); }

  const focusMoved = await newPage();
  const releaseMoved = await delayFrameTiming(focusMoved);
  try {
    await focusMoved.goto(origin + "/#checks");
    await loadFrame(focusMoved).focus();
    const timingRequest=focusMoved.waitForRequest("**/frame-timing.mjs");
    await focusMoved.keyboard.press("Enter");
    await timingRequest;
    await focusMoved.keyboard.press("Shift+Tab");
    const nextFocus=await focusMoved.evaluateHandle(()=>document.activeElement);
    assert.equal(await nextFocus.evaluate(node=>!node.closest("#frame-diagnostics")),true);
    releaseMoved();
    await startFrame(focusMoved).waitFor();
    assert.equal(await nextFocus.evaluate(node=>node===document.activeElement),true);
  } finally { releaseMoved(); await focusMoved.close(); }

  const moduleFailed = await newPage({viewport:{width:300,height:480}});
  try {
    await moduleFailed.route("**/frame-timing.mjs",route=>route.fulfill({status:404,body:"Fixture: local module unavailable."}));
    await moduleFailed.goto(origin + "/#checks");
    await loadFrame(moduleFailed).focus();
    await moduleFailed.keyboard.press("Enter");
    await moduleFailed.getByText(/Close and reopen Rusty Stack Desktop/).waitFor();
    assert.equal(await loadFrame(moduleFailed).evaluate(node=>node===document.activeElement),true);
    assert.equal(await startFrame(moduleFailed).count(),0);
    const sizes=await moduleFailed.evaluate(() => ({
      width:document.documentElement.clientWidth, scroll:document.documentElement.scrollWidth
    }));
    assert.ok(sizes.scroll<=sizes.width,"Missing-module recovery must reflow: "+JSON.stringify(sizes));
    await moduleFailed.getByRole("button",{name:"Run benchmark list",exact:true}).click();
    await moduleFailed.getByText("Command finished",{exact:true}).waitFor();
    await moduleFailed.getByText("Raw CLI output",{exact:true}).click();
    await moduleFailed.getByRole("region",{name:"CLI output",exact:true}).getByText(/gpu-capability/).waitFor();
  } finally { await moduleFailed.close(); }
}

export async function verifyFirstFrameActivation(diagnostics,origin) {
  const navigation=diagnostics.getByRole("navigation");
  const fetched=moduleRequests(diagnostics);
  const release=await delayFrameTiming(diagnostics);
  try {
    await diagnostics.goto(origin + "/");
    await diagnostics.getByRole("heading",{name:"Control room"}).waitFor();
    assert.deepEqual(fetched,[]);
    await navigation.getByRole("link",{name:"Checks",exact:true}).click();
    const measure=loadFrame(diagnostics);
    await measure.waitFor();
    assert.deepEqual(fetched,[]);
    await measure.dispatchEvent("click");
    assert.deepEqual(fetched,[]);
    assert.equal(await diagnostics.getByRole("textbox",{name:"Frame timing JSON",exact:true}).count(),0);
    await measure.focus();
    const entry=await measure.elementHandle();
    const timingRequested=diagnostics.waitForRequest("**/frame-timing.mjs");
    await diagnostics.keyboard.press("Enter");
    await timingRequested;
    await diagnostics.getByText("Loading local frame diagnostics…",{exact:true}).waitFor();
    assert.equal(await entry.evaluate(node=>node.isConnected && node===document.activeElement && node.getAttribute("aria-disabled")==="true"),true);
    await diagnostics.keyboard.press("Enter");
    assert.deepEqual(fetched,["/frame-diagnostics.mjs","/frame-timing.mjs"]);
    release();
    await startFrame(diagnostics).waitFor();
    assert.equal(await startFrame(diagnostics).evaluate(node=>node===document.activeElement),true);
  } finally {release();}
  return fetched;
}
