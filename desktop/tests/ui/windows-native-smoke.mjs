import assert from "node:assert/strict";
import {requiredNativeRecipes} from "../../packaging/qa/windows-native-installed-evidence.mjs";

const catalog = {
  schema:1,
  components:[
    {id:"hip-fixture",name:"Windows HIP SDK fixture",version:"7.2",category:"Foundation",
      summary:"Native Windows SDK fixture recipe.",source:"Verified vendor fixture",
      downloadBytes:1048576,installLabel:"Install Windows HIP SDK fixture",
      verification:"Load the SDK runtime from the selected native location.",scope:"Current user's Rusty Stack native directory"},
    {id:"launcher-fixture",name:"Standalone launcher fixture",version:"1.1",category:"Gaming",
      summary:"Publisher launcher only; nothing is started.",source:"Verified publisher fixture",
      downloadBytes:2300000,installLabel:"Install standalone launcher fixture",
      verification:"Check the locally present launcher only.",scope:"Current user's Rusty Stack native directory"}
  ]
};
const findings=[
  {id:"hip-fixture",status:"present",detail:"Found native SDK files, compute was not checked.",location:"C:/Fixture/RustyStack/HIP"},
  {id:"launcher-fixture",status:"incomplete",detail:"Native launcher files need attention."},
  {id:"not-allowlisted",status:"present",detail:"Must not enter the separated native catalog."}
];

export async function verifyNativeWindows({newPage,origin,audit,screenshot,noOverflow}) {
  const route=(page,name)=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  const countCalls=(page,name)=>page.evaluate(name=>window.fixtureCalls.filter(([called])=>called===name).length,name);
  const page=await newPage({viewport:{width:1000,height:700}},{platform:"windows",native:catalog,nativeFindings:findings,nativeDiscoverError:true});
  try {
    await page.goto(origin+"/");
    const picker=page.getByLabel("Execution target");
    await picker.waitFor();
    assert.equal(await picker.inputValue(),"native");
    assert.equal(await countCalls(page,"probe_runtime"),0);
    assert.equal(await countCalls(page,"windows_native_discover"),0);
    await page.waitForFunction(()=>window.fixtureCalls.some(([name])=>name==="ui_ready"));
    assert.equal(await countCalls(page,"ui_ready"),1);
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await page.getByText("Cold fixture discovery failed.").waitFor();
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await page.getByRole("button",{name:"Native discovery complete"}).waitFor();
    await route(page,"Components");
    const sdk=page.locator('[data-native-card="hip-fixture"]');
    const launcher=page.locator('[data-native-card="launcher-fixture"]');
    await sdk.getByText("Detected",{exact:true}).waitFor();
    await launcher.getByText("Needs attention",{exact:true}).waitFor();
    assert.equal(await page.locator("[data-native-card]").count(),2);
    assert.equal(await page.getByLabel("Select ROCm for review").count(),0);
    assert.equal(await page.getByText("not-allowlisted",{exact:true}).count(),0);
    const search=page.getByRole("searchbox",{name:"Search native components"});
    await search.fill("gaming");
    assert.equal(await sdk.isVisible(),false);
    assert.equal(await launcher.isVisible(),true);
    await search.fill("");
    await audit(page,"Windows native component inventory");
    await screenshot(page,"windows-native-library");
    await noOverflow(page,"Windows native catalog");
    const install=sdk.getByRole("button",{name:"Install Windows HIP SDK fixture"});
    await install.focus();
    await page.keyboard.press("Enter");
    const dialog=page.getByRole("dialog",{name:"Review native install"});
    await dialog.waitFor();
    for (const label of ["Verified vendor fixture","1.0 MiB","Current user's Rusty Stack native directory"]) {
      await dialog.getByText(label,{exact:true}).waitFor();
    }
    await dialog.getByText(/does not amend the system PATH/).waitFor();
    assert.equal(await countCalls(page,"windows_native_apply"),0);
    await audit(page,"Windows native confirmation");
    await screenshot(page,"windows-native-confirmation");
    await page.keyboard.press("Escape");
    assert.equal(await install.evaluate(node=>node===document.activeElement),true);
    assert.equal(await countCalls(page,"windows_native_apply"),0);
    await install.click();
    await page.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.equal(await countCalls(page,"windows_native_apply"),0,"Synthetic clicks must not confirm installs");
    await dialog.getByRole("button",{name:"Confirm install"}).click();
    await page.getByText("Installer reported success",{exact:true}).waitFor();
    await sdk.getByText("Install reported",{exact:true}).waitFor();
    assert.equal(await sdk.getByText("Verification passed",{exact:true}).count(),0);
    await sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture"}).click();
    await sdk.getByText("Verification passed",{exact:true}).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply")),[
      ["windows_native_apply",{id:"hip-fixture",operation:"install"}],
      ["windows_native_apply",{id:"hip-fixture",operation:"verify"}]
    ]);
    assert.equal(await countCalls(page,"probe_runtime"),0);
    await route(page,"Checks");
    await page.getByRole("heading",{name:"Native verification",exact:true}).waitFor();
    await page.getByRole("button",{name:"Measure frame timing",exact:true}).click();
    await page.getByRole("button",{name:"Start 8-second capture",exact:true}).waitFor();
    await page.getByRole("button",{name:"Back",exact:true}).click();
    await route(page,"Overview");
    await picker.selectOption("wsl2");
    await page.getByRole("button",{name:"CLI detected"}).waitFor();
    assert.equal(await countCalls(page,"probe_runtime"),1);
    await route(page,"Components");
    await page.getByLabel("Select ROCm for review").waitFor();
    assert.equal(await page.locator("[data-native-card]").count(),0);
  } finally { await page.close(); }

  const raced=await newPage({viewport:{width:900,height:650}},
    {platform:"windows",native:catalog,nativeFindings:findings,deferNativeDiscovery:true});
  try {
    await raced.goto(origin+"/");
    await raced.getByRole("button",{name:"Check this PC",exact:true}).click();
    await raced.getByRole("button",{name:"Checking this PC…",exact:true}).first().waitFor();
    await raced.getByLabel("Execution target").selectOption("wsl2");
    await raced.getByRole("button",{name:"CLI detected"}).waitFor();
    await raced.evaluate(()=>window.finishNativeDiscovery());
    await raced.getByLabel("Execution target").selectOption("native");
    await raced.getByRole("button",{name:"Ready to check this PC",exact:true}).waitFor();
    assert.equal(await countCalls(raced,"windows_native_discover"),1);
    assert.equal(await countCalls(raced,"probe_runtime"),1);
  } finally { await raced.close(); }

  const cancel=await newPage({viewport:{width:600,height:500},reducedMotion:"reduce"},
    {platform:"windows",native:catalog,deferNativeApply:true});
  try {
    await cancel.goto(origin+"/#components");
    await cancel.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).click();
    const cancelButton=cancel.getByRole("button",{name:"Cancel native operation"});
    await cancelButton.focus();
    await cancel.evaluate(()=>window.emitNativeProgress({stage:"Fixture is checking",done:1,total:3}));
    await cancel.getByText(/Fixture is checking/).waitFor();
    assert.equal(await cancelButton.evaluate(node=>node===document.activeElement),true);
    const meter=cancel.getByRole("progressbar",{name:"Native operation progress"});
    assert.equal(await meter.getAttribute("value"),"1");
    assert.equal(await meter.getAttribute("max"),"3");
    await cancelButton.click();
    await cancel.getByText(/Native fixture canceled/).waitFor();
    assert.equal(await countCalls(cancel,"windows_native_cancel"),1);
    assert.equal(await countCalls(cancel,"probe_runtime"),0);
  } finally { await cancel.close(); }

  const directmlVerification="Runs a small ONNX test on the first AMD hardware adapter Windows lists, without CPU fallback.";
  const reviewedRecipes=[...requiredNativeRecipes,{
    id:"onnxruntime-directml",name:"ONNX Runtime (DirectML)",category:"Core",installLabel:"Install Windows DirectML",
    source:"https://pypi.org/project/onnxruntime-directml/1.24.4/"
  }];
  const installedShape=await newPage({viewport:{width:980,height:650}},{
    platform:"windows",
    native:{schema:1,components:reviewedRecipes.map(item=>({...item,version:"1",summary:"Catalog shape fixture.",
      downloadBytes:131_072,verification:item.id==="onnxruntime-directml"?directmlVerification:"Fixture only.",
      scope:"Current user's managed directory"}))},
    nativeFindings:reviewedRecipes.map(item=>({id:item.id,status:"notInstalled",detail:"Fresh fixture; no installation."}))
  });
  try {
    await installedShape.goto(origin+"/");
    await installedShape.getByRole("button",{name:"Ready to check this PC",exact:true}).waitFor();
    assert.equal(await installedShape.getByLabel("Execution target").inputValue(),"native");
    await installedShape.getByRole("button",{name:"Check this PC",exact:true}).click();
    await installedShape.getByRole("button",{name:"Native discovery complete",exact:true}).waitFor();
    await route(installedShape,"Components");
    const search=installedShape.getByRole("searchbox",{name:"Search native components"});
    await search.focus();
    await installedShape.keyboard.type("rocm");
    assert.equal(await search.inputValue(),"rocm");
    assert.deepEqual(await installedShape.locator("[data-native-card]:not([hidden])").evaluateAll(nodes=>nodes.map(node=>node.dataset.nativeCard)),["rocm"]);
    for (let i=0;i<4;i++) await installedShape.keyboard.press("Backspace");
    for (const recipe of reviewedRecipes) {
      const card=installedShape.getByRole("article",{name:recipe.name,exact:true});
      await card.getByText(recipe.category,{exact:true}).waitFor();
      await card.getByText("Not installed",{exact:true}).waitFor();
      const action=card.getByRole("button",{name:recipe.installLabel,exact:true});
      await action.focus();
      await installedShape.keyboard.press("Enter");
      const consent=installedShape.getByRole("dialog",{name:"Review native install"});
      await consent.getByText(recipe.source,{exact:true}).waitFor();
      if (["onnxruntime-directml","mpi4py","wandb"].includes(recipe.id)) {
        const check=recipe.id==="onnxruntime-directml"?directmlVerification:"Fixture only.";
        await consent.getByText("Before registering a new installation, Rusty Stack runs this local check: "+check,{exact:true}).waitFor();
        assert.equal(await consent.getByText(/does not launch the installed component/).count(),0);
      } else {
        await consent.getByText("This request does not launch the installed component.",{exact:true}).waitFor();
      }
      assert.equal(await consent.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
      await installedShape.keyboard.press("Escape");
      await consent.waitFor({state:"hidden"});
    }
    assert.equal(await countCalls(installedShape,"probe_runtime"),0);
    assert.equal(await countCalls(installedShape,"windows_native_apply"),0);
    const directml=installedShape.getByRole("article",{name:"ONNX Runtime (DirectML)",exact:true});
    const verify=directml.getByRole("button",{name:"Verify ONNX Runtime (DirectML)",exact:true});
    const consent=installedShape.getByRole("dialog",{name:"Review DirectML verification"});
    await verify.click();
    await consent.getByText(directmlVerification,{exact:true}).waitFor();
    await consent.getByText(/GPU settings and environment stay unchanged/).waitFor();
    await audit(installedShape,"Windows DirectML verification consent");
    await noOverflow(installedShape,"Windows DirectML verification consent");
    assert.equal(await consent.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
    await installedShape.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.equal(await countCalls(installedShape,"windows_native_apply"),0,"Synthetic clicks must not approve DirectML verification");
    await installedShape.keyboard.press("Escape");
    await consent.waitFor({state:"hidden"});
    assert.equal(await countCalls(installedShape,"windows_native_apply"),0,"Cancel must not start a DirectML workload");
    await verify.click();
    await consent.getByRole("button",{name:"Run DirectML check",exact:true}).click();
    await directml.getByText("Verification passed",{exact:true}).waitFor();
    assert.deepEqual(await installedShape.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply")),[
      ["windows_native_apply",{id:"onnxruntime-directml",operation:"verify"}]
    ]);
  } finally { await installedShape.close(); }

  const small=await newPage({viewport:{width:300,height:660},forcedColors:"active",reducedMotion:"reduce"},
    {platform:"windows",native:catalog});
  try {
    await small.goto(origin+"/#guide");
    const continueButton=small.getByRole("button",{name:"Continue",exact:true});
    await small.getByLabel("Execution target").waitFor();
    await audit(small,"Windows native first run at 300 CSS px forced colors");
    await noOverflow(small,"Windows native guide at 300 CSS px");
    await continueButton.focus();
    await small.keyboard.press("Enter");
    await small.getByRole("heading",{name:"Check this PC",exact:true}).waitFor();
    assert.equal(await small.locator("#guide-step-title").evaluate(n=>n===document.activeElement),true);
    await continueButton.click();
    await small.getByRole("heading",{name:"Review native setup",exact:true}).waitFor();
    await noOverflow(small,"Windows native review at 300 CSS px");
    await screenshot(small,"windows-native-guide-300-forced-colors");
    const guidedRecipe=small.getByRole("list",{name:"Native foundation recipes"}).getByRole("button",{name:"Install Windows HIP SDK fixture",exact:true});
    await guidedRecipe.focus();
    await small.keyboard.press("Enter");
    await small.getByRole("dialog",{name:"Review native install"}).waitFor();
    assert.equal(await countCalls(small,"windows_native_apply"),0);
    await small.keyboard.press("Escape");
    await continueButton.click();
    await small.getByRole("heading",{name:"Verify and discover software",exact:true}).waitFor();
    await small.getByRole("list",{name:"Native foundation recipes"}).getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).waitFor();
    const callsBefore=await small.evaluate(()=>window.fixtureCalls.length);
    await small.waitForTimeout(450);
    assert.equal(await small.evaluate(()=>window.fixtureCalls.length),callsBefore,"Windows native idle must not poll");
    assert.equal(await countCalls(small,"probe_runtime"),0);
  } finally { await small.close(); }
}

const generation = "generation-P9z0V1q2KsA6xp7L";
const graphicsRecipe = {
  id:"amd-nr-stage",name:"AMD NR offline graphics stage",version:"1.0",category:"Gaming",
  summary:"Processes explicitly selected local PFM files.",source:"Verified component fixture",
  downloadBytes:0,installLabel:"Install local stage",verification:"Run the WARP graphics self-test.",
  scope:"Current user's Rusty Stack native directory"
};
const graphicsFinding = {
  id:graphicsRecipe.id,status:"present",detail:"A managed generation is active.",
  location:"C:/Users/Fixture/AppData/Local/Rusty Stack/components/amd-nr-stage/"+generation,managedGeneration:generation
};
const graphicsCatalog = {...catalog,components:[...catalog.components,graphicsRecipe]};

export async function verifyNativeManagement({newPage,origin,audit,screenshot,noOverflow}) {
  const calls=(page,command)=>page.evaluate(command=>window.fixtureCalls.filter(([name])=>name===command),command);
  const config={platform:"windows",native:graphicsCatalog,nativeFindings:[...findings,graphicsFinding]};
  const page=await newPage({viewport:{width:940,height:670}},{
    ...config,nativeImageResults:[
      {ok:false,cancelled:true,summary:"Windows file selection was dismissed."},
      {error:"That output filename already exists. Choose a new file."},
      {ok:true,summary:"Processed one new file.",location:"C:/Fixture/新規 image.pfm"}
    ]
  });
  try {
    await page.goto(origin+"/#components");
    const stage=page.getByRole("article",{name:graphicsRecipe.name,exact:true});
    const verify=stage.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true});
    const verifyHardware=stage.getByRole("button",{name:"Verify Direct3D GPU",exact:true});
    const use=stage.getByRole("button",{name:"Use native graphics stage",exact:true});
    const remove=stage.getByRole("button",{name:"Remove "+graphicsRecipe.name,exact:true});
    const report=page.getByRole("region",{name:"Last native operation"});
    const removal=page.getByRole("dialog",{name:"Review native removal"});
    const image=page.getByRole("dialog",{name:"Use native graphics stage"});
    const choose=image.getByRole("button",{name:"Choose PFM files"});
    await stage.waitFor();
    assert.equal(await verify.isDisabled(),true);
    assert.equal(await verifyHardware.isDisabled(),true);
    assert.equal(await use.count(),0);
    assert.equal(await remove.count(),0);
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await stage.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await use.count(),0,"Detected is not verified");
    assert.equal(await page.locator('[data-native-id="hip-fixture"][data-native-action="remove"]').count(),0,
      "Plain presence does not confer ownership or permit removal");
    assert.equal(await page.locator('[data-native-id="launcher-fixture"][data-native-action="remove"]').count(),0,
      "Incomplete or externally detected recipes are not removable");

    await remove.focus();
    await page.keyboard.press("Enter");
    await removal.getByText("Managed generation",{exact:true}).waitFor();
    await removal.getByText(generation,{exact:true}).waitFor();
    await removal.getByText(graphicsFinding.location,{exact:true}).waitFor();
    await removal.getByText(/does not free disk space/).waitFor();
    assert.equal(await removal.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
    await audit(page,"Windows remove managed generation review");
    await screenshot(page,"windows-native-removal-review");
    await page.keyboard.press("Escape");
    await removal.waitFor({state:"hidden"});
    assert.equal(await remove.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"windows_native_apply"),[]);

    await verify.click();
    await use.waitFor();
    assert.deepEqual(await calls(page,"windows_native_apply"),[
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"verify",generation,backend:"warp"}]
    ]);
    assert.equal(await page.getByRole("button",{name:"Use native graphics stage",exact:true}).count(),1);

    await use.focus();
    await page.keyboard.press("Enter");
    await image.getByText(/reference image before denoising/).waitFor();
    await image.getByText(/existing files are never overwritten/).waitFor();
    assert.equal(await image.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
    assert.equal(await image.getByRole("option",{name:"Reconstruct correction",exact:true}).count(),0,
      "Previously approved stage without a capability declaration must not advertise residual reconstruction");
    assert.equal(await image.getByLabel("Processing device").inputValue(),"warp");
    assert.equal(await image.getByRole("option",{name:"Direct3D GPU (not verified)",exact:true}).isDisabled(),true);
    // Even forcing an unverified DOM choice cannot start native file selection.
    await image.getByLabel("Processing device").evaluate(node=>{node.value="hardware";});
    await choose.click();
    assert.deepEqual(await calls(page,"windows_native_image"),[]);
    await image.getByLabel("Processing device").selectOption("warp");
    assert.equal(await image.getByLabel("Denoised brightness").inputValue(),"0.65");
    assert.equal(await image.getByLabel("Denoised colour").inputValue(),"0.25");
    assert.equal(await image.getByRole("textbox").count(),0,"The renderer has no path input");
    await audit(page,"Windows graphics stage two-file review");
    await screenshot(page,"windows-native-image-mix");
    await page.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.deepEqual(await calls(page,"windows_native_image"),[]);
    await image.getByLabel("Denoised brightness").fill("10");
    await choose.click();
    assert.deepEqual(await calls(page,"windows_native_image"),[],"Out-of-range settings must prevent file dialog IPC");
    await image.getByLabel("Denoised brightness").fill("0.65");
    await page.keyboard.press("Escape");
    assert.equal(await use.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"windows_native_image"),[],"Cancel before native selection must make no request");

    await use.click();
    await choose.click();
    await report.getByText("Image operation canceled",{exact:true}).waitFor();
    assert.equal(await report.getByText(/New output/).count(),0);

    await verifyHardware.click();
    await stage.getByText("Direct3D GPU verified",{exact:true}).waitFor();
    await stage.getByText("WARP (software) verified",{exact:true}).waitFor();
    assert.deepEqual(await calls(page,"windows_native_apply"),[
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"verify",generation,backend:"warp"}],
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"verify",generation,backend:"hardware"}],
    ]);
    await use.click();
    assert.equal(await image.getByLabel("Processing device").inputValue(),"warp","WARP stays the default when both checks pass");
    await image.getByLabel("Operation",{exact:true}).selectOption("transfer");
    await image.getByText(/one input image and a new output file/).waitFor();
    assert.equal(await image.getByRole("spinbutton").count(),0);
    await image.getByLabel("Processing device").selectOption("hardware");
    await image.getByLabel("Transfer curve").selectOption("gamma22-decode");
    await audit(page,"Windows graphics stage one-file review");
    await screenshot(page,"windows-native-image-transfer");
    await noOverflow(page,"Windows graphics stage review");
    await choose.click();
    await report.getByText(/That output filename already exists/).waitFor();
    assert.equal(await report.getByText(/New output/).count(),0);
    await use.click();
    await choose.click();
    await report.getByText("New PFM image saved",{exact:true}).waitFor();
    await report.getByText("C:/Fixture/新規 image.pfm",{exact:true}).waitFor();
    const imageCalls=[
      ["windows_native_image",{generation,kind:"mix",backend:"warp",settings:{detail:0.65,colour:0.25}}],
      ["windows_native_image",{generation,kind:"transfer",backend:"hardware",settings:{curve:"gamma22-decode"}}],
      ["windows_native_image",{generation,kind:"mix",backend:"warp",settings:{detail:0.65,colour:0.25}}],
    ];
    assert.deepEqual(await calls(page,"windows_native_image"),imageCalls);
    await page.setViewportSize({width:300,height:650});
    await page.emulateMedia({forcedColors:"active",reducedMotion:"reduce"});
    await use.focus();
    await page.keyboard.press("Enter");
    assert.equal(await image.evaluate(node=>{
      const review=node.querySelector(".native-confirmation-review");
      const boundary=review.getBoundingClientRect();
      const heading=node.querySelector("#dialog-title").getBoundingClientRect();
      const bottom=node.querySelector('[data-native-action="apply"]').getBoundingClientRect().bottom;
      return node.scrollWidth<=node.clientWidth && review.scrollTop===0 && heading.top>=boundary.top &&
        heading.bottom<=boundary.bottom && bottom<=innerHeight &&
        review.scrollHeight>review.clientHeight;
    }),true,"The compact sheet must keep its heading and safe footer visible while its review scrolls");
    await audit(page,"Windows graphics stage at 300 CSS px forced colors");
    await screenshot(page,"windows-native-image-300-forced-colors");
    await page.keyboard.press("Escape");
    assert.deepEqual(await calls(page,"windows_native_image"),imageCalls);
    await page.emulateMedia({forcedColors:"none",reducedMotion:"no-preference"});
    await page.setViewportSize({width:940,height:670});

    await remove.click();
    await page.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.equal((await calls(page,"windows_native_apply")).length,2,"Synthetic clicks must not confirm removal");
    await removal.getByRole("button",{name:"Deactivate and keep files",exact:true}).click();
    await report.getByText("Managed installation deactivated",{exact:true}).waitFor();
    await report.getByText(/Retained files:/).waitFor();
    await report.getByText(/removed-J9z0V1q2KsA6xp7L/).waitFor();
    await report.getByText(/No space was reclaimed/).waitFor();
    await stage.getByText("Inactive",{exact:true}).waitFor();
    assert.equal(await use.count(),0);
    assert.equal(await remove.count(),0);
    assert.deepEqual(await calls(page,"windows_native_apply"),[
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"verify",generation,backend:"warp"}],
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"verify",generation,backend:"hardware"}],
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"remove",generation}],
    ]);
    assert.equal((await calls(page,"probe_runtime")).length,0);
  } finally { await page.close(); }

  const stale=await newPage({viewport:{width:300,height:650},forcedColors:"active",reducedMotion:"reduce"},{
    ...config,nativeVerifyGenerationByBackend:{hardware:"generation-X9z0V1q2KsA6xp7L"}
  });
  try {
    await stale.goto(origin+"/#components");
    await stale.getByRole("button",{name:"Check this PC",exact:true}).click();
    const stage=stale.getByRole("article",{name:graphicsRecipe.name,exact:true});
    await stage.getByText("Detected",{exact:true}).waitFor();
    await stage.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true}).click();
    const use=stage.getByRole("button",{name:"Use native graphics stage",exact:true});
    await use.waitFor();
    await stage.getByRole("button",{name:"Verify Direct3D GPU",exact:true}).click();
    await stale.getByRole("region",{name:"Last native operation"}).getByText(/did not confirm the selected generation/).waitFor();
    await stage.getByText("Direct3D GPU check did not pass",{exact:true}).waitFor();
    await use.click();
    const image=stale.getByRole("dialog",{name:"Use native graphics stage"});
    assert.equal(await image.getByRole("option",{name:"Direct3D GPU (not verified)",exact:true}).isDisabled(),true);
    assert.equal(await image.getByLabel("Processing device").inputValue(),"warp");
    await stale.keyboard.press("Escape");
    await stage.getByRole("button",{name:"Remove "+graphicsRecipe.name,exact:true}).click();
    const modal=stale.getByRole("dialog",{name:"Review native removal"});
    assert.equal(await modal.evaluate(node=>node.scrollWidth<=node.clientWidth),true);
    await audit(stale,"Windows remove at 300 CSS px forced colors");
    await noOverflow(stale,"Windows removal at 300 CSS px forced colors");
    await stale.keyboard.press("Shift+Tab");
    const review=modal.getByRole("region",{name:"Review details",exact:true});
    assert.equal(await review.evaluate(node=>node===document.activeElement),true);
    await stale.keyboard.press("End");
    await stale.waitForFunction(()=>document.activeElement.scrollTop>0,null,{timeout:3000});
    await stale.keyboard.press("Escape");
    assert.equal((await calls(stale,"windows_native_apply")).length,2);
  } finally { await stale.close(); }
}

export async function verifyResidualStage({newPage,origin,audit,screenshot,noOverflow}) {
  const native={schema:1,components:[{...graphicsRecipe,imageKinds:["mix","transfer","residual","unapproved-feature"]}]};
  const page=await newPage({viewport:{width:600,height:560},reducedMotion:"reduce"},{
    platform:"windows",native,nativeFindings:[graphicsFinding],
    nativeImageResults:[{ok:true,summary:"Fixture combined the supplied correction at the original resolution.",location:"C:/Fixture/reconstructed.pfm"}]
  });
  const imageCalls=()=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_image"));
  try {
    await page.goto(origin+"/#components");
    const stage=page.getByRole("article",{name:graphicsRecipe.name,exact:true});
    const launch=stage.getByRole("button",{name:"Use native graphics stage",exact:true});
    await stage.waitFor();
    assert.equal(await launch.count(),0);
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await stage.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await launch.count(),0,"The descriptor alone cannot authorize file operations");
    await stage.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true}).click();
    await launch.focus();
    await page.keyboard.press("Enter");
    const dialog=page.getByRole("dialog",{name:"Use native graphics stage"});
    const choose=dialog.getByRole("button",{name:"Choose PFM files",exact:true});
    const kind=dialog.getByLabel("Operation",{exact:true});
    assert.deepEqual(await kind.evaluate(node=>[...node.options].map(option=>option.value)),["mix","transfer","residual"]);
    await kind.focus();
    await page.keyboard.press("End");
    assert.equal(await kind.inputValue(),"residual");
    await dialog.getByText(/full-resolution base, the lower-resolution base, the matching lower-resolution already corrected image, then a new output file/).waitFor();
    await dialog.getByText(/does not.*run a neural model/).first().waitFor();
    assert.equal(await dialog.getByLabel("Denoised brightness").isVisible(),false);
    assert.equal(await dialog.getByLabel("Transfer curve").isVisible(),false);
    const strength=dialog.getByRole("spinbutton",{name:"Correction strength (0 to 1)",exact:true});
    const limit=dialog.getByRole("spinbutton",{name:"Correction limit (0 to 1)",exact:true});
    const fade=dialog.getByRole("spinbutton",{name:"Fade (0 to 0.5)",exact:true});
    assert.equal(await strength.getAttribute("max"),"1");
    assert.equal(await limit.getAttribute("max"),"1");
    assert.equal(await fade.getAttribute("max"),"0.5");
    assert.deepEqual(await Promise.all([strength.inputValue(),limit.inputValue(),fade.inputValue()]),["0.8","0.25","0.02"]);
    await dialog.getByText(/16,384 pixels per side/).waitFor();
    await dialog.getByText(/no edge fade is applied/).waitFor();
    for (const [field,bad,good] of [[strength,"1.1","0.6375"],[limit,"-0.01","0.82"],[fade,"0.51","0.09"]]) {
      await field.fill(bad);
      await choose.click();
      assert.deepEqual(await imageCalls(),[],"Invalid residual settings cannot open native pickers");
      await field.fill(good);
    }
    await audit(page,"Windows residual reconstruction at 600 CSS px");
    await noOverflow(page,"Windows residual reconstruction");
    await screenshot(page,"windows-native-image-residual");
    await choose.focus();
    await page.keyboard.press("Enter");
    await page.getByRole("region",{name:"Last native operation"}).getByText("C:/Fixture/reconstructed.pfm",{exact:true}).waitFor();
    assert.deepEqual(await imageCalls(),[["windows_native_image",{
      generation,kind:"residual",backend:"warp",settings:{strength:0.6375,limit:0.82,fade:0.09},
    }]]);
  } finally { await page.close(); }
}

export async function verifyNativeStageCredits({newPage,origin,audit,noOverflow}) {
  const credit = "  Complete fixture notice — Créatrice 🪶\r\n\r\n"
    + "<em>Literal text, not markup.</em>\n"
    + "https://example.invalid/"+"provenance".repeat(60)+"\n"
    + Array.from({length:30},(_,i)=>"Credit "+i+"\tContributor and component\n").join("")
    + "License terms and final contributor.  \r\n";
  const leak = "PRIVATE-FIXTURE-CREDITS-MUST-NOT-BE-IN-ORDINARY-VIEW";
  const ordinaryRecipes=catalog.components.map(recipe=>({...recipe,credits:leak}));
  const qualified={...graphicsRecipe,credits:credit};
  const page=await newPage({viewport:{width:300,height:650},forcedColors:"active",reducedMotion:"reduce"},
    {platform:"windows",native:{schema:1,components:[...ordinaryRecipes,qualified]},nativeFindings:[graphicsFinding]});
  try {
    await page.goto(origin+"/#components");
    const stage=page.getByRole("article",{name:qualified.name,exact:true});
    const details=stage.locator("details");
    const toggle=details.locator("summary");
    await toggle.getByText("Source and credits",{exact:true}).waitFor();
    assert.equal(await page.getByText("Source and credits",{exact:true}).count(),1);
    assert.equal(await details.evaluate(node=>node.open),false);
    const output=details.locator("pre");
    assert.deepEqual(await output.evaluate(node=>[node.childNodes.length,node.textContent]),[0,""]);
    assert.equal(await page.locator("body").textContent().then(text=>text.includes(leak)),false);
    const calls=await page.evaluate(()=>window.fixtureCalls.length);

    await toggle.focus();
    await page.keyboard.press("Enter");
    await page.waitForFunction(notice=>document.querySelector("#native-stage-credit-text")?.textContent===notice,credit);
    assert.equal(await details.evaluate(node=>node.open),true);
    assert.equal(await output.locator("*").count(),0);
    assert.equal(await toggle.evaluate(node=>node===document.activeElement),true);
    await details.getByText(/do not imply endorsement/).waitFor();
    await details.getByText(/Original NVIDIA assets/).waitFor();
    await audit(page,"Windows internal standalone stage credits at 300 CSS px");
    await noOverflow(page,"Windows standalone stage credits at 300 CSS px");
    assert.equal(await output.evaluate(node=>node.scrollWidth<=node.clientWidth),true);
    assert.equal(await page.evaluate(()=>window.fixtureCalls.length),calls,"Disclosure must not invoke the backend");

    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await stage.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await details.evaluate(node=>node.open),true);
    assert.equal(await output.textContent(),credit);

    await toggle.focus();
    await page.keyboard.press("Space");
    await page.waitForFunction(()=>{const output=document.querySelector("#native-stage-credit-text");return output && !output.hasChildNodes();});
    assert.equal(await details.evaluate(node=>node.open),false);
    assert.equal(await output.textContent(),"");
    assert.equal(await toggle.evaluate(node=>node===document.activeElement),true);
  } finally { await page.close(); }

  const ordinary=await newPage({viewport:{width:600,height:550}},
    {platform:"windows",native:{schema:1,components:ordinaryRecipes}});
  try {
    await ordinary.goto(origin+"/#components");
    await ordinary.getByRole("article",{name:"Standalone launcher fixture",exact:true}).waitFor();
    assert.equal(await ordinary.getByText("Source and credits",{exact:true}).count(),0);
    assert.equal(await ordinary.locator("#native-stage-credit-text").count(),0);
    assert.equal(await ordinary.locator("body").textContent().then(text=>text.includes(leak)),false);
  } finally { await ordinary.close(); }
}
