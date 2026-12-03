import assert from "node:assert/strict";

async function runtimePage(newPage,catalog,platform) {
  const page=await newPage({viewport:{width:900,height:680},reducedMotion:"reduce"},null);
  await page.addInitScript(({catalog,platform}) => {
    let startup, probe;
    window.completeStartup=()=>startup({
      platform,wslView:platform==="windows"?21:undefined,sandbox:"native",version:"0.1.0",catalog,runtime:{available:null,detail:"Awaiting probe."},
      capabilities:{terminal:false,cargo:false}
    });
    window.completeProbe=(success=true)=>{
      const pending=probe;
      probe=null;
      if (success) pending.resolve({target:platform==="windows"?{kind:"wsl2",distribution:"Runtime fixture"}:{kind:"linux"},runtime:{available:true,detail:"Fixture probe ready."},capabilities:{terminal:true,cargo:true}});
      else pending.reject({kind:"host",target:platform==="windows"?{kind:"wsl2",distribution:"Runtime fixture"}:{kind:"linux"},message:"Fixture <runtime> unavailable."});
    };
    window.__TAURI__={core:{invoke(command) {
      if (command==="startup") return new Promise(resolve=>{startup=resolve;});
      if (command==="wsl_request_connection") return Promise.resolve({view:22,approved:true});
      if (command==="probe_runtime") return new Promise((resolve,reject)=>{probe={resolve,reject};});
      throw new Error("Unexpected runtime fixture command "+command);
    }}};
  },{catalog,platform});
  return page;
}
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const link=(page,name)=>page.getByRole("link",{name,exact:true});
const focused=node=>node.evaluate(node=>node.isConnected && node===document.activeElement);

async function captureRoots(page) {
  return page.locator("#view").evaluateHandle(view=>Array.from(view.children));
}
async function sameRoots(roots) {
  return roots.evaluate(nodes=>nodes.length>0 && nodes.every(node=>node.isConnected && node.parentElement.id==="view"));
}

export async function verifyStableRuntimeViews(newPage,origin,catalog) {
  const page=await runtimePage(newPage,catalog,"linux");
  try {
    await page.goto(origin);
    const consolePanel=await page.locator(".signal-console").elementHandle();
    const browse=await link(page,"Browse components").elementHandle();
    const refresh=await button(page,"Refresh connection").elementHandle();
    const overviewRoots=await captureRoots(page);
    await browse.focus();
    await page.evaluate(()=>window.completeStartup());
    await button(page,"Detecting…").waitFor();
    assert.equal(await button(page,"Detecting…").isDisabled(),true);
    assert.equal(await refresh.evaluate(node=>node.isConnected && node.disabled),true);
    assert.equal(await page.locator("#overview-catalog-count").textContent(),catalog.length+" catalog entries");
    await page.evaluate(()=>window.completeProbe());
    await page.getByText("Fixture probe ready.",{exact:true}).waitFor();
    assert.equal(await focused(browse),true);
    assert.equal(await sameRoots(overviewRoots),true);

    await refresh.focus();
    await page.keyboard.press("Enter");
    await button(page,"Detecting…").waitFor();
    const guidedSetup=page.locator('.task-row[href="#guide"]').filter({has:page.getByText("Open guided setup",{exact:true})});
    await guidedSetup.focus();
    await page.keyboard.press("Enter");
    const continueButton=button(page,"Continue");
    const next=await continueButton.elementHandle();
    assert.equal(await consolePanel.evaluate(node=>node.isConnected),false,"Overview must not remain mounted off-route.");
    const guideRoots=await captureRoots(page);
    await next.focus();
    await page.evaluate(()=>window.completeProbe());
    await button(page,"CLI detected").waitFor();
    assert.equal(await focused(next),true,"Do not move Continue focus to the sidebar button sharing its step.");
    assert.equal(await sameRoots(guideRoots),true);
    await page.keyboard.press("Enter");
    await page.getByRole("heading",{name:"Connect the Rusty Stack CLI",exact:true}).waitFor();
    const setup=await button(page,"Set up the CLI").elementHandle();
    assert.equal(await setup.isEnabled(),true);
    const setupRefresh=await button(page,"Refresh connection").elementHandle();
    await setupRefresh.focus();
    await page.keyboard.press("Enter");
    await button(page,"Detecting…").waitFor();
    assert.equal(await setup.isDisabled(),true);
    const afterSetup=await continueButton.elementHandle();
    await afterSetup.focus();
    await page.evaluate(()=>window.completeProbe(false));
    await page.getByText("Fixture <runtime> unavailable.",{exact:true}).waitFor();
    assert.equal(await page.locator("runtime").count(),0,"Host error text is not markup.");
    await page.getByText(/Automatic handoff needs both Cargo/).waitFor();
    assert.equal(await setup.evaluate(node=>node.isConnected && node.disabled),true);
    assert.equal(await focused(afterSetup),true);
    await page.keyboard.press("Enter");
    await page.getByRole("heading",{name:"Check before you change",exact:true}).waitFor();
    await button(page,"Skip for now").click();
    await page.locator('.task-row[href="#guide"]').getByText("Resume guided setup",{exact:true}).waitFor();
    await page.getByText("Step 3 of 4",{exact:true}).waitFor();
    assert.equal(await consolePanel.evaluate(node=>node.isConnected),false,"Reentry must create a fresh Overview.");
  } finally {await page.close();}

  const windows=await runtimePage(newPage,catalog,"windows");
  try {
    // This stable-view regression exercises a previously explicit WSL choice,
    // not the separate native-first target on a fresh install.
    await windows.addInitScript(() => { localStorage.setItem("rusty-stack.windows-target.v1","wsl2"); });
    await windows.goto(origin+"/#guide");
    const next=await button(windows,"Continue").elementHandle();
    const guideRoots=await captureRoots(windows);
    await next.focus();
    await windows.getByText(/Rusty Stack could not detect the platform/).waitFor();
    await windows.evaluate(()=>window.completeStartup());
    await windows.getByText("wsl --list --verbose",{exact:true}).waitFor();
    assert.equal(await focused(next),true);
    assert.equal(await sameRoots(guideRoots),true);
    assert.equal(await button(windows,"WSL connection not reviewed").count(),1);
    await next.click();
    const wslStep=await captureRoots(windows);
    await button(windows,"Review WSL connection").click();
    await button(windows,"Reviewing…").waitFor();
    const move=await button(windows,"Continue").elementHandle();
    await move.focus();
    await windows.evaluate(()=>window.completeProbe());
    await button(windows,"CLI detected").waitFor();
    assert.equal(await focused(move),true);
    assert.equal(await sameRoots(wslStep),true);
  } finally {await windows.close();}
}
