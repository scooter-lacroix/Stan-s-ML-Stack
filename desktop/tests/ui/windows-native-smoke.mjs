import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {requiredNativeRecipes} from "../../packaging/qa/windows-native-installed-evidence.mjs";
import {hostLibraryFilters,verifyLibraryFilterStatus} from "./library-view.mjs";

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
const hipGeneration="generation-A9z0V1q2KsA6xp7L";
const hipAbsent={id:catalog.components[0].id,status:"notInstalled",location:null,detail:"No managed SDK is selected."};
const findings=[
  {id:"hip-fixture",status:"present",detail:"Found native SDK files, compute was not checked.",location:"C:/Fixture/RustyStack/HIP",managedGeneration:hipGeneration,selectionRevision:"initial"},
  {id:"launcher-fixture",status:"incomplete",detail:"Native launcher files need attention."},
];

async function inspectComponent(page,name) {
  const selector=page.getByRole("list",{name:"Components",exact:true}).getByRole("button",{name,exact:true});
  await selector.click();
  const detail=page.getByRole("region",{name,exact:true});
  await detail.waitFor();
  assert.equal(await detail.getByRole("heading",{name,exact:true}).evaluate(node=>node===document.activeElement),true);
  return detail;
}

export async function verifyNativeWindows({newPage,origin,audit,screenshot,noOverflow}) {
  const route=(page,name)=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  const countCalls=(page,name)=>page.evaluate(name=>window.fixtureCalls.filter(([called])=>called===name).length,name);
  const page=await newPage({viewport:{width:1000,height:700}},{platform:"windows",native:catalog,
    nativeFindings:findings,nativeFindingsAt:{3:[hipAbsent],4:[findings[0]]},
    nativeDiscoverError:true,deferNativeApply:true});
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
    await verifyLibraryFilterStatus(page,{
      searchName:"Search native components",total:2,
      emptyText:"No native components match this search or category.",
      keys:[["s",2],["t",1,["launcher-fixture"]],["x",0,[]],["y",0,[]]],
      categorySteps:[["ArrowDown","Foundation",["hip-fixture"]],
        ["ArrowDown","Gaming",["launcher-fixture"]],["ArrowUp","Foundation",["hip-fixture"]],["ArrowUp",""]],
    });
    await audit(page,"Windows native component inventory");
    await screenshot(page,"windows-native-library");
    await noOverflow(page,"Windows native catalog");
    const sdkDetail=await inspectComponent(page,"Windows HIP SDK fixture");
    await screenshot(page,"library-compact-native");
    await page.setViewportSize({width:1440,height:900});
    await page.waitForFunction(()=>document.querySelector(".library-inspector-dock #library-inspector")?.hidden===false);
    await noOverflow(page,"Windows native wide inspector");
    await audit(page,"Windows native wide inspector");
    await screenshot(page,"library-wide-native");
    await page.setViewportSize({width:1000,height:700});
    const install=sdkDetail.getByRole("button",{name:catalog.components[0].installLabel,exact:true});
    assert.equal(await install.count(),0,"A registered selection cannot be reinstalled in place.");
    const check=page.locator("#library-native-action").getByRole("button",{name:"Check this PC",exact:true});
    await check.press("Enter");
    await sdk.locator(".library-row-status").getByText("Not installed",{exact:true}).waitFor();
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
    await dialog.getByRole("button",{name:"Confirm install",exact:true}).click();
    await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
    await page.evaluate(({generation,location})=>window.finishNativeApply({ok:true,
      summary:"Fixture wrote approved per-user files.",managedGeneration:generation,location}),
      {generation:hipGeneration,location:findings[0].location});
    await page.getByText("Installer reported success",{exact:true}).waitFor();
    await sdk.locator(".library-row-status").getByText("Install reported",{exact:true}).waitFor();
    assert.equal(await sdk.locator(".library-row-status").getByText("Verification passed",{exact:true}).count(),0);
    const hipVerify=sdkDetail.getByRole("button",{name:"Verify Windows HIP SDK fixture"});
    assert.equal(await hipVerify.isDisabled(),true,"Installer status cannot authorize a Verify without discovery.");
    await check.press("Enter");
    await hipVerify.click();
    await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
    await page.evaluate(()=>window.finishNativeApply());
    await sdk.locator(".library-row-status").getByText("Verification passed",{exact:true}).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply")),[
      ["windows_native_apply",{id:"hip-fixture",operation:"install"}],
      ["windows_native_apply",{id:"hip-fixture",operation:"verify",generation:hipGeneration}]
    ]);
    assert.equal(await countCalls(page,"probe_runtime"),0);
    await route(page,"Checks");
    await page.getByRole("heading",{name:"Native verification",exact:true}).waitFor();
    await page.getByRole("button",{name:"Measure frame timing",exact:true}).click();
    await page.getByRole("button",{name:"Start 8-second capture",exact:true}).waitFor();
    await page.getByRole("button",{name:"Back",exact:true}).click();
    await route(page,"Workspace");
    await picker.selectOption("wsl2");
    assert.equal(await countCalls(page,"probe_runtime"),0);
    await page.getByRole("button",{name:"Review WSL connection",exact:true}).click();
    await page.getByRole("button",{name:"CLI detected"}).waitFor();
    assert.equal(await countCalls(page,"probe_runtime"),1);
    await page.setViewportSize({width:600,height:480});
    await route(page,"Components");
    await page.getByLabel("Select ROCm for review").waitFor();
    assert.equal(await page.locator("[data-native-card]").count(),0);
    await verifyLibraryFilterStatus(page,hostLibraryFilters);
  } finally { await page.close(); }

  await verifyRegisteredSelectionAfterLostInstall({newPage,origin});
  await verifyReportedInstallRecheck({newPage,origin});

  const malformed=await newPage({viewport:{width:1000,height:700}},{
    platform:"windows",native:catalog,nativeFindings:findings,malformedNativeDiscoveryAt:1,
  });
  try {
    await malformed.goto(origin+"/#components");
    await malformed.getByRole("button",{name:"Check this PC",exact:true}).click();
    await malformed.getByRole("alert").getByText("Native discovery failed",{exact:true}).waitFor();
    assert.deepEqual(await malformed.locator("[data-native-card]").evaluateAll(rows=>rows.map(row=>row.dataset.nativeCard)),
      ["hip-fixture","launcher-fixture"]);
    assert.equal(await malformed.locator("#catalog-list").getByText("Detected",{exact:true}).count(),0);
    assert.equal(await countCalls(malformed,"windows_native_apply"),0);
  } finally { await malformed.close(); }

  const raced=await newPage({viewport:{width:900,height:650}},
    {platform:"windows",native:catalog,nativeFindings:findings,deferNativeDiscovery:true});
  try {
    await raced.goto(origin+"/");
    await raced.getByRole("button",{name:"Check this PC",exact:true}).click();
    await raced.getByRole("button",{name:"Checking this PC…",exact:true}).first().waitFor();
    await raced.getByLabel("Execution target").selectOption("wsl2");
    await raced.getByRole("button",{name:"Review WSL connection",exact:true}).click();
    await raced.getByRole("button",{name:"CLI detected"}).waitFor();
    await raced.evaluate(()=>window.finishNativeDiscovery());
    await raced.getByLabel("Execution target").selectOption("native");
    await raced.getByRole("button",{name:"Ready to check this PC",exact:true}).waitFor();
    assert.equal(await countCalls(raced,"windows_native_discover"),1);
    assert.equal(await countCalls(raced,"probe_runtime"),1);
  } finally { await raced.close(); }

  const cancel=await newPage({viewport:{width:600,height:500},reducedMotion:"reduce"},
    {platform:"windows",native:catalog,nativeFindings:findings,deferNativeApply:true});
  try {
    await cancel.goto(origin+"/#components");
    await cancel.getByRole("button",{name:"Check this PC",exact:true}).click();
    await inspectComponent(cancel,"Windows HIP SDK fixture");
    await cancel.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).click();
    const cancelButton=cancel.getByRole("button",{name:"Cancel native operation"});
    await cancelButton.focus();
    await cancel.evaluate(()=>window.emitNativeProgress({stage:"Fixture is checking",done:1,total:3}));
    await cancel.getByText(/Fixture is checking/).waitFor();
    assert.equal(await cancelButton.evaluate(node=>node===document.activeElement),true);
    const meter=cancel.getByRole("progressbar",{name:"Native operation progress"});
    assert.equal(await meter.getAttribute("value"),"1");
    assert.equal(await meter.getAttribute("max"),"3");
    // Preferences unmounts the native operation panel. The existing global
    // Checks button still leads to both the running verification and its outcome.
    await route(cancel,"Preferences");
    const preferences=cancel.getByRole("heading",{name:"Preferences",exact:true});
    const checks=cancel.getByRole("heading",{name:"System checks",exact:true});
    await preferences.waitFor();
    assert.equal(await cancelButton.count(),0);
    await noOverflow(cancel,"Windows native background verification");
    await cancel.getByRole("button",{name:"Verifying · Checks",exact:true}).click();
    await checks.waitFor();
    await cancel.getByText("Windows HIP SDK fixture: Fixture is checking",{exact:true}).waitFor();
    await cancelButton.click();
    await cancel.getByText("Native operation canceled",{exact:true}).waitFor();
    await route(cancel,"Preferences");
    await preferences.waitFor();
    const verificationShortcut=cancel.getByRole("button",{name:"Verification result · Checks",exact:true});
    await verificationShortcut.waitFor();
    assert.equal(await verificationShortcut.getAttribute("data-state"),"loading",
      "A shortcut to a canceled operation must not borrow the green discovery tone.");
    await verificationShortcut.click();
    await checks.waitFor();
    await cancel.getByRole("region",{name:"Last native operation",exact:true})
      .getByText("Native operation canceled",{exact:true}).waitFor();
    assert.equal(await countCalls(cancel,"windows_native_apply"),1);
    assert.equal(await countCalls(cancel,"windows_native_discover"),1);
    assert.equal(await countCalls(cancel,"windows_native_cancel"),1);
    assert.equal(await countCalls(cancel,"probe_runtime"),0);
  } finally { await cancel.close(); }


  // The first operation can finish before its separate cancellation IPC
  // reaches the runtime. Two runs of the same recipe/generation are distinct.
  const delayed=await newPage({viewport:{width:1000,height:700}},
    {platform:"windows",native:catalog,nativeFindings:findings,deferNativeApply:true,deferNativeCancel:true});
  try {
    await delayed.goto(origin+"/#components");
    await delayed.getByRole("button",{name:"Check this PC",exact:true}).click();
    const details=await inspectComponent(delayed,"Windows HIP SDK fixture");
    const verify=details.getByRole("button",{name:"Verify Windows HIP SDK fixture"});
    const cancelButton=delayed.getByRole("button",{name:"Cancel native operation"});
    await verify.click();
    await cancelButton.click();
    await delayed.waitForFunction(()=>typeof window.finishNativeCancel==="function");
    await delayed.evaluate(()=>window.finishNativeApply());
    const result=delayed.getByRole("region",{name:"Last native operation",exact:true});
    await result.getByText("Windows HIP SDK fixture: Fixture loaded the native runtime.",{exact:true}).waitFor();
    await verify.click();
    await delayed.waitForFunction(()=>typeof window.finishNativeApply==="function");
    await delayed.evaluate(()=>window.emitNativeProgress({stage:"Second generation check",done:1,total:3}));
    await delayed.getByRole("region",{name:"Native operation",exact:true})
      .getByText("Windows HIP SDK fixture: Second generation check",{exact:true}).waitFor();
    assert.equal(await delayed.evaluate(()=>window.finishNativeCancel()),false,"A's delayed cancellation must not reach B.");
    assert.equal(await cancelButton.isEnabled(),true);
    assert.equal(await result.getByText("Native operation canceled",{exact:true}).count(),0);
    await cancelButton.click();
    await delayed.waitForFunction(()=>typeof window.finishNativeCancel==="function");
    assert.equal(await delayed.evaluate(()=>window.finishNativeCancel()),true);
    await result.getByText("Native operation canceled",{exact:true}).waitFor();
    const jobs=await delayed.evaluate(()=>window.fixtureNativeJobCalls);
    assert.equal(jobs.length,4);
    const [first,second]=[jobs[0][1],jobs[2][1]];
    assert.match(first,/^[0-9a-f]{32}$/);
    assert.match(second,/^[0-9a-f]{32}$/);
    assert.notEqual(first,second);
    assert.deepEqual(jobs,[["windows_native_apply",first],["windows_native_cancel",first],
      ["windows_native_apply",second],["windows_native_cancel",second]]);
  } finally { await delayed.close(); }

  const ambiguousCancel=await newPage({viewport:{width:600,height:500},reducedMotion:"reduce"},{
    platform:"windows",native:catalog,deferNativeApply:true,deferNativeCancel:true,nativeFindings:[
      {id:"hip-fixture",status:"notInstalled",detail:"Fixture: no SDK generation."},
      findings[1],
    ],
  });
  try {
    const page=ambiguousCancel;
    await page.goto(origin+"/#components");
    await page.getByRole("button",{name:"Check this PC",exact:true}).press("Enter");
    const sdk=await inspectComponent(page,"Windows HIP SDK fixture");
    await sdk.getByRole("button",{name:"Install Windows HIP SDK fixture",exact:true}).press("Enter");
    await page.getByRole("dialog",{name:"Review native install",exact:true})
      .getByRole("button",{name:"Confirm install",exact:true}).press("Enter");
    await page.waitForFunction(()=>typeof window.emitNativeProgress==="function");
    const meter=page.getByRole("progressbar",{name:"Native operation progress",exact:true});
    const status=page.locator("#native-job-cancellation"),announcement=page.locator("#announcement");
    const button=page.locator('[data-native-action="cancel"]');
    const result=page.getByRole("region",{name:"Last native operation",exact:true});
    const waiting=async name=>{
      await button.filter({hasText:name}).waitFor();
      await button.press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeCancel==="function");
    };
    await page.evaluate(()=>window.emitNativeProgress({stage:"Fixture is downloading",done:1,total:3}));
    await meter.waitFor();
    assert.equal(await meter.getAttribute("value"),"1");
    await waiting("Cancel native operation");
    assert.equal(await button.getAttribute("aria-disabled"),"true");
    await page.keyboard.press("Enter");
    assert.equal(await countCalls(page,"windows_native_cancel"),1,"A pending Stop is never duplicated.");
    await route(page,"Preferences");
    const motion=page.getByRole("combobox",{name:"Motion",exact:true});
    await motion.focus();
    await page.evaluate(()=>window.finishNativeCancel("lost"));
    await announcement.filter({hasText:/could not confirm/}).waitFor();
    assert.equal(await motion.evaluate(node=>node===document.activeElement),true);
    await page.getByRole("button",{name:"Installing · Checks",exact:true}).click();
    await status.filter({hasText:/could not confirm/}).waitFor();
    assert.equal(await status.getAttribute("role"),"status");
    assert.equal(await meter.getAttribute("value"),"1");
    assert.equal(await meter.getAttribute("max"),"3");
    await page.evaluate(()=>window.emitNativeProgress({stage:"Fixture is still downloading",done:2,total:3}));
    assert.equal(await meter.getAttribute("value"),"2");
    assert.match(await status.textContent(),/could not confirm/);
    const before=await announcement.textContent();
    await waiting("Retry cancellation");
    await page.evaluate(()=>window.finishNativeCancel("refuse"));
    await status.filter({hasText:/earlier cancellation request remains unconfirmed/}).waitFor();
    assert.equal(await announcement.textContent(),before,"An owned local result is not announced globally again.");
    assert.equal(await meter.getAttribute("value"),"2");
    assert.equal(await button.evaluate(node=>node===document.activeElement),true);
    assert.equal(await result.count(),0);
    await waiting("Retry cancellation");
    await page.evaluate(()=>window.finishNativeCancel("acknowledge-only"));
    await status.filter({hasText:/Waiting for the operation to finish/}).waitFor();
    assert.equal(await result.count(),0,"True acknowledges the request, never the operation outcome.");
    assert.equal(await meter.getAttribute("value"),"2");
    await page.evaluate(()=>window.finishNativeApply({ok:false,cancelled:true,location:null,summary:"Native fixture canceled."}));
    await result.getByText("Native operation canceled",{exact:true}).waitFor();
    const jobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
    assert.equal(jobs.length,4);
    assert.deepEqual(jobs.map(([verb])=>verb),["windows_native_apply","windows_native_cancel","windows_native_cancel","windows_native_cancel"]);
    assert.equal(new Set(jobs.map(([,id])=>id)).size,1);
    assert.equal(await countCalls(page,"windows_native_discover"),1);
  } finally { await ambiguousCancel.close(); }

  // Cancel after confirming installation, not just at the consent dialog.
  // Invalidate the affected observation without presenting the remaining
  // records as a complete inventory or dropping unrelated recipe evidence.
  const interruptedInstall=await newPage({viewport:{width:1000,height:700}},{
    platform:"windows",native:catalog,deferNativeApply:true,nativeFindings:[
      {id:"hip-fixture",status:"notInstalled",detail:"Fixture: no SDK generation."},
      {id:"launcher-fixture",status:"present",detail:"Fixture: launcher detected.",
        location:"C:/Fixture/RustyStack/Launcher",managedGeneration:"generation-Q9z0V1q2KsA6xp7L",selectionRevision:"initial"},
    ],
  });
  try {
    const page=interruptedInstall;
    const check=page.getByRole("button",{name:"Check this PC",exact:true});
    const meter=page.locator('meter[aria-label="Detected out of checked items"]');
    await page.goto(origin+"/");
    await check.click();
    await meter.waitFor();
    assert.equal(await meter.getAttribute("aria-valuetext"),"1 of 2 checked items detected");
    await route(page,"Components");
    const sdk=await inspectComponent(page,"Windows HIP SDK fixture");
    await sdk.getByRole("button",{name:"Install Windows HIP SDK fixture",exact:true}).click();
    const review=page.getByRole("dialog",{name:"Review native install",exact:true});
    await review.getByRole("button",{name:"Confirm install",exact:true}).click();
    const activeCancel=page.getByRole("button",{name:"Cancel native operation",exact:true});
    await activeCancel.focus();
    await page.evaluate(()=>window.emitNativeProgress({stage:"Fixture is downloading",done:1,total:3}));
    await page.getByText(/Fixture is downloading/).waitFor();
    await activeCancel.click();
    const report=page.getByRole("region",{name:"Last native operation",exact:true});
    await report.getByText("Native operation canceled",{exact:true}).waitFor();
    assert.equal(await report.evaluate(node=>node===document.activeElement),true);
    await route(page,"Workspace");
    await page.getByRole("heading",{name:"Component inventory",exact:true}).waitFor();
    assert.deepEqual(await page.evaluate(()=>({
      status:document.getElementById("overview-runtime-state").textContent,
      meter:document.querySelector("#overview-inventory-items meter")?.getAttribute("aria-valuetext") ?? null,
    })),{status:"Native inventory needs a refresh",meter:null},
      "An interrupted install must not present the remaining observations as a complete inventory");
    await audit(page,"Windows native inventory after interrupted installation");
    await route(page,"Checks");
    await page.locator("#native-checks-content").getByText("Native inventory needs a refresh",{exact:true}).waitFor();
    await route(page,"Components");
    await inspectComponent(page,"Windows HIP SDK fixture");
    await sdk.getByText("Refresh required",{exact:true}).waitFor();
    assert.equal(await sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).isDisabled(),true);
    const launcher=await inspectComponent(page,"Standalone launcher fixture");
    await launcher.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await launcher.getByRole("button",{name:"Verify Standalone launcher fixture",exact:true}).isEnabled(),true);
    assert.equal(await countCalls(page,"windows_native_discover"),1,"No implicit rescan after cancellation");
    await route(page,"Workspace");
    await check.click();
    await meter.waitFor();
    assert.equal(await meter.getAttribute("aria-valuetext"),"1 of 2 checked items detected");
    await route(page,"Components");
    await inspectComponent(page,"Windows HIP SDK fixture");
    await sdk.getByText("Not installed",{exact:true}).waitFor();
    await sdk.getByRole("button",{name:"Install Windows HIP SDK fixture",exact:true}).click();
    await review.waitFor();
    await page.keyboard.press("Escape");
    await review.waitFor({state:"hidden"});
    assert.deepEqual(await page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply")),[
      ["windows_native_apply",{id:"hip-fixture",operation:"install"}],
    ],"Retry still requires a new review and confirmation");
    assert.equal(await countCalls(page,"windows_native_cancel"),1);
    assert.equal(await countCalls(page,"windows_native_discover"),2);
    assert.equal(await countCalls(page,"probe_runtime"),0);
  } finally { await interruptedInstall.close(); }

  // An admitted install can lose its completion reply. A nonconforming
  // cancellation receipt is not proof of cleanup either. Retry is a new
  // reviewed action only after the exact Windows recipe is checked.
  for (const width of [600,1440]) {
    const previous={id:"launcher-fixture",status:"present",detail:"Fixture: other managed launcher.",
      location:"C:/Fixture/RustyStack/Launcher",managedGeneration:"generation-Q9z0V1q2KsA6xp7L",selectionRevision:"initial"};
    const gone={id:"hip-fixture",status:"notInstalled",location:null,detail:"Fixture: no SDK selection."};
    const present={...findings[0],detail:"Fixture: SDK selection observed, not verified."};
    const clean=width===600?gone:present;
    const page=await newPage({viewport:{width,height:width===600?480:900},reducedMotion:"reduce"},{
      platform:"windows",native:catalog,deferNativeApply:true,nativeFindings:[gone,previous],
      nativeDiscoveryFailureAt:3,malformedNativeDiscoveryAt:5,
      nativeFindingsAt:{
        2:[{id:"hip-fixture",status:"incomplete",location:null,detail:"Fixture: the SDK state is still inconclusive."}],
        4:[{...gone,location:"C:/Fixture/ConflictingSelection"}],5:[clean],6:[clean],
      },
    });
    try {
      await page.goto(origin+"/#components");
      const check=page.getByRole("button",{name:"Check this PC",exact:true});
      await check.press("Enter");
      await page.locator('[data-native-card="hip-fixture"]').getByText("Not installed",{exact:true}).waitFor();
      const sdk=await inspectComponent(page,"Windows HIP SDK fixture");
      const start=sdk.getByRole("button",{name:"Install Windows HIP SDK fixture",exact:true});
      const dialog=page.getByRole("dialog",{name:"Review native install",exact:true});
      await start.press("Enter");
      await dialog.getByRole("button",{name:"Confirm install",exact:true}).press("Enter");
      const stop=page.getByRole("button",{name:"Cancel native operation",exact:true});
      await stop.focus();
      const announcement=page.locator("#announcement");
      if (width===1440) {
        await route(page,"Preferences");
        const motion=page.getByRole("combobox",{name:"Motion",exact:true});
        await motion.focus();
        await page.evaluate(()=>window.finishNativeApply({ok:false,cancelled:true,
          location:"C:/Fixture/Unconfirmed",managedGeneration:"generation-A9z0V1q2KsA6xp7L"}));
        await announcement.filter({hasText:"Install outcome unconfirmed."}).waitFor();
        assert.equal(await motion.evaluate(node=>node===document.activeElement),true,"A late receipt cannot take focus off this route.");
        await page.getByRole("button",{name:"Install result · Checks",exact:true}).click();
      } else {
        await page.evaluate(()=>window.finishNativeApply("lost"));
      }
      const report=page.getByRole("region",{name:"Last native operation",exact:true});
      await report.getByText("Install outcome unconfirmed",{exact:true}).waitFor();
      assert.equal(await report.getByText("Native operation canceled",{exact:true}).count(),0);
      assert.equal(await report.getByRole("alert").count(),0,"The shared status is the only live terminal announcement.");
      if (width===600) assert.equal(await report.evaluate(node=>node===document.activeElement),true);
      await audit(page,"Windows unresolved native install "+width);
      await route(page,"Components");
      await inspectComponent(page,"Windows HIP SDK fixture");
      assert.equal(await start.count(),0);
      assert.equal(await sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).isDisabled(),true);
      const other=await inspectComponent(page,"Standalone launcher fixture");
      assert.equal(await other.getByRole("button",{name:"Verify Standalone launcher fixture",exact:true}).isEnabled(),true);
      assert.equal(await countCalls(page,"windows_native_discover"),1,"No automatic rescan after an unknown outcome.");
      const retry=report.getByRole("button",{name:"Check this PC before retrying",exact:true});
      const stayedBlocked=async()=>{
        await inspectComponent(page,"Windows HIP SDK fixture");
        assert.equal(await start.count(),0);
        assert.equal(await countCalls(page,"windows_native_apply"),1,"Nothing reissued the admitted operation.");
      };
      await retry.press("Enter");
      await announcement.filter({hasText:/could not confirm the affected component/}).waitFor();
      await stayedBlocked();
      await retry.press("Enter");
      await page.getByText("Fixture refresh failed.",{exact:true}).first().waitFor();
      await stayedBlocked();
      await retry.press("Enter");
      await page.getByText("The Windows runtime returned an invalid discovery report.",{exact:true}).first().waitFor(); // conflicting location is not absence
      await stayedBlocked();
      await retry.press("Enter");
      await announcement.filter({hasText:"Native Windows discovery failed."}).waitFor(); // invalid later row
      await stayedBlocked();
      if (width===600) {
        await route(page,"Workspace");
        const target=page.getByLabel("Execution target");
        await target.selectOption("wsl2");
        await announcement.filter({hasText:/Existing WSL 2 selected/}).waitFor();
        assert.equal(await retry.count(),0,"Windows operation evidence is not rendered in WSL.");
        await target.selectOption("native");
        await announcement.filter({hasText:"Windows (this PC) selected."}).waitFor();
        await route(page,"Components");
        await stayedBlocked();
      }
      await check.press("Enter");
      await announcement.filter({hasText:"Native Windows discovery complete."}).waitFor();
      await inspectComponent(page,"Windows HIP SDK fixture");
      assert.equal(await retry.count(),0,"A historical receipt no longer demands a settled recheck.");
      if (width===600) {
        await start.press("Enter");
        await dialog.waitFor(); // actual new consent, not implicit retry
        await page.keyboard.press("Escape");
        await dialog.waitFor({state:"hidden"});
      } else {
        assert.equal(await sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).isEnabled(),true);
      }
      assert.equal(await countCalls(page,"windows_native_apply"),1);
      assert.equal(await countCalls(page,"windows_native_discover"),6);
      assert.equal(await countCalls(page,"probe_runtime"),0);
      assert.equal(await countCalls(page,"wsl_request_connection"),0);
      assert.equal(await countCalls(page,"wsl_disconnect"),width===600?1:0);
    } finally { await page.close(); }
  }

  const cancelOutcomes=[
    {result:{ok:false,summary:"Attachment check refused."},headline:"Verification did not pass",unconfirmed:true},
    {result:{ok:true,summary:"Verification completed before the cancellation took effect.",managedGeneration:hipGeneration},
      headline:"Verification passed",unconfirmed:false},
  ];
  for (const {result,headline,unconfirmed} of cancelOutcomes) {
    const page=await newPage({viewport:{width:980,height:620}},{platform:"windows",native:catalog,nativeFindings:findings,
      deferNativeApply:true,nativeCancelResult:result});
    try {
      await page.goto(origin+"/#components");
      await page.getByRole("button",{name:"Check this PC",exact:true}).click();
      const sdk=await inspectComponent(page,"Windows HIP SDK fixture");
      await sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true}).click();
      await page.getByRole("button",{name:"Cancel native operation",exact:true}).click();
      const report=page.getByRole("region",{name:"Last native operation"});
      await report.getByText(headline,{exact:true}).waitFor();
      assert.equal(await report.getByText(/did not confirm cancellation/).count(),unconfirmed?1:0);
      assert.equal(await report.getByText("Native operation canceled",{exact:true}).count(),0);
    } finally { await page.close(); }
  }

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
      const card=await inspectComponent(installedShape,recipe.name);
      await card.getByText("COMPONENT / "+recipe.category,{exact:true}).waitFor();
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
    const directml=await inspectComponent(installedShape,"ONNX Runtime (DirectML)");
    const unavailable=directml.getByRole("button",{name:"Verify ONNX Runtime (DirectML)",exact:true});
    assert.equal(await unavailable.isDisabled(),true);
  } finally { await installedShape.close(); }

  const directmlGeneration="generation-Q9z0V1q2KsA6xp7L";
  const installedDirectml=await newPage({viewport:{width:980,height:650}},{platform:"windows",
    native:{schema:1,components:[{...reviewedRecipes.at(-1),version:"1",verification:directmlVerification,
      summary:"Fixture.",scope:"Current user managed directory",downloadBytes:99}]},
    nativeFindings:[{id:"onnxruntime-directml",status:"present",detail:"Managed.",location:"C:/Fixture/DirectML",managedGeneration:directmlGeneration,selectionRevision:"initial"}]});
  try {
    await installedDirectml.goto(origin+"/#components");
    await installedDirectml.getByRole("button",{name:"Check this PC",exact:true}).click();
    const directml=await inspectComponent(installedDirectml,"ONNX Runtime (DirectML)");
    const verify=directml.getByRole("button",{name:"Verify ONNX Runtime (DirectML)",exact:true});
    const consent=installedDirectml.getByRole("dialog",{name:"Review DirectML verification"});
    await verify.click();
    await consent.getByText(directmlVerification,{exact:true}).waitFor();
    await consent.getByText(/GPU settings and environment stay unchanged/).waitFor();
    await audit(installedDirectml,"Windows DirectML verification consent");
    await noOverflow(installedDirectml,"Windows DirectML verification consent");
    assert.equal(await consent.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
    await installedDirectml.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.equal(await countCalls(installedDirectml,"windows_native_apply"),0,"Synthetic clicks must not approve DirectML verification");
    await installedDirectml.keyboard.press("Escape");
    await consent.waitFor({state:"hidden"});
    assert.equal(await countCalls(installedDirectml,"windows_native_apply"),0,"Cancel must not start a DirectML workload");
    await verify.click();
    await consent.getByRole("button",{name:"Run DirectML check",exact:true}).click();
    await directml.getByText("Verification passed",{exact:true}).waitFor();
    assert.deepEqual(await installedDirectml.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply")),[
      ["windows_native_apply",{id:"onnxruntime-directml",operation:"verify",generation:directmlGeneration}]
    ]);
  } finally { await installedDirectml.close(); }

  const failedRefresh=await newPage({viewport:{width:950,height:650}},{platform:"windows",native:catalog,nativeFindings:findings,
    nativeDiscoveryFailureAt:2,malformedNativeDiscoveryAt:3});
  try {
    await failedRefresh.goto(origin+"/#components");
    const check=failedRefresh.getByRole("button",{name:"Check this PC",exact:true});
    const sdk=await inspectComponent(failedRefresh,"Windows HIP SDK fixture");
    const verify=sdk.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true});
    const deactivate=sdk.getByRole("button",{name:"Deactivate Windows HIP SDK fixture",exact:true});
    await check.click();
    await verify.click();
    await sdk.getByText("Verification passed",{exact:true}).waitFor();
    await check.click();
    await failedRefresh.getByText("Fixture refresh failed.",{exact:true}).waitFor();
    assert.equal(await verify.isDisabled(),true);
    assert.equal(await sdk.getByText("Verification passed",{exact:true}).count(),0);
    assert.equal(await deactivate.count(),0);
    await sdk.getByText("Last checked; refresh required",{exact:true}).waitFor();
    await check.click();
    await failedRefresh.getByText("The Windows runtime returned an incomplete discovery report.",{exact:true}).waitFor();
    assert.equal(await verify.isDisabled(),true);
    await check.click();
    await sdk.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await verify.isEnabled(),true);
    assert.equal(await sdk.getByText("Verification passed",{exact:true}).count(),0,"A fresh observation cannot replay old proof.");
    assert.equal(await countCalls(failedRefresh,"windows_native_apply"),1);
  } finally { await failedRefresh.close(); }

  // The scan is a real Guide entry point, with a held, inert backend result.
  // Settling it must not replace a focused learner control or change the lesson.
  for (const scenario of ["compact continue","compact skip after failure","wide advance during scan"]) {
    const wide=scenario.startsWith("wide"), malformed=scenario.includes("failure");
    const guide=await newPage({viewport:wide?{width:1000,height:700}:{width:600,height:480},reducedMotion:"reduce"},
      {platform:"windows",native:catalog,nativeFindings:findings,deferNativeDiscovery:true,
        malformedNativeDiscoveryAt:malformed?1:undefined});
    try {
      await guide.goto(origin+"/#guide");
      const lesson=guide.locator(".guide-card");
      await guide.getByLabel("Execution target").waitFor();
      const advance=lesson.getByRole("button",{name:"Continue",exact:true});
      await advance.press("Enter");
      await lesson.getByRole("heading",{name:"Check this PC",exact:true}).waitFor();
      await lesson.getByRole("button",{name:"Check this PC",exact:true}).press("Enter");
      await guide.waitForFunction(()=>typeof window.finishNativeDiscovery==="function");
      const verify=lesson.getByRole("button",{name:"Verify Windows HIP SDK fixture",exact:true});
      if (wide) {
        await guide.getByRole("list",{name:"Native Windows guide steps"}).getByRole("button",{name:/Verify and discover software/}).press("Enter");
        await lesson.getByRole("heading",{name:"Verify and discover software",exact:true}).waitFor();
        assert.equal(await verify.isDisabled(),true,"A held scan must not grant verification early.");
      }
      const control=wide?lesson.getByRole("button",{name:"Back",exact:true})
        :malformed?lesson.getByRole("button",{name:"Skip for now",exact:true}):advance;
      await control.focus();
      const owned=await control.elementHandle();
      assert.ok(owned);
      await guide.evaluate(()=>window.finishNativeDiscovery());
      await guide.waitForFunction(expected=>document.getElementById("announcement").textContent===expected,
        malformed?"Native Windows discovery failed.":"Native Windows discovery complete.");
      assert.equal(await owned.evaluate(node=>node.isConnected && node===document.activeElement),true,scenario);
      await owned.dispose();
      if (wide) {
        assert.equal(await verify.isEnabled(),true,"The completed observation still refreshes verification availability.");
      } else {
        await lesson.getByText(malformed?"The Windows runtime returned an incomplete discovery report.":"Native discovery complete",{exact:true}).waitFor();
      }
      await guide.keyboard.press("Enter");
      if (malformed) {
        const checkpoint=guide.getByRole("region",{name:"Setup checkpoint",exact:true});
        await checkpoint.getByRole("heading",{name:"Check this PC",exact:true}).waitFor();
        const resume=checkpoint.getByRole("link",{name:"Resume guided setup",exact:true});
        assert.equal(await resume.getAttribute("aria-describedby"),"session-guide-position");
        assert.equal(await guide.locator("#session-guide-position").textContent(),"2 of 4 steps");
      } else await lesson.getByRole("heading",{name:"Review native setup",exact:true}).waitFor();
      assert.equal(await countCalls(guide,"windows_native_discover"),1);
      assert.equal(await countCalls(guide,"windows_native_apply"),0);
      assert.equal(await countCalls(guide,"probe_runtime"),0);
    } finally { await guide.close(); }
  }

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
// Each page has its own fixture bridge. The fresh bridge's selected receipt
// represents the same installation having registered before its reply was lost.
async function verifyRegisteredSelectionAfterLostInstall({newPage,origin}) {
  const recipe=catalog.components[0],selected=findings[0];
  const button=(root,name)=>root.getByRole("button",{name,exact:true});
  const check=page=>button(page.locator("#library-native-action"),"Check this PC");
  const nativeCalls=page=>page.evaluate(()=>window.fixtureCalls.filter(([command])=>command.startsWith("windows_native_"))
    .map(([command,args])=>args===undefined?[command]:[command,args]));
  const active=locator=>locator.evaluate(element=>element===document.activeElement);
  const checked=["windows_native_discover"];
  const content=origin+"/#components";
  const bridge={platform:"windows",smoke:false,native:{schema:1,components:[recipe]}};
  for (const width of [600,1440]) {
    const viewport={width,height:width===600?480:900};
    const before=await newPage({viewport,reducedMotion:"reduce"},{...bridge,
      nativeFindings:[hipAbsent],deferNativeApply:true});
    try {
      await before.goto(content);
      await check(before).press("Enter");
      const detail=await inspectComponent(before,recipe.name);
      await detail.getByRole("list",{name:"Verification status",exact:true}).getByText("Not installed",{exact:true}).waitFor();
      await button(detail,recipe.installLabel).press("Enter");
      const review=before.getByRole("dialog",{name:"Review native install",exact:true});
      assert.equal(await active(button(review,"Cancel")),true);
      await button(review,"Confirm install").press("Enter");
      await before.waitForFunction(()=>typeof window.finishNativeApply==="function");
      await before.evaluate(()=>window.finishNativeApply("lost"));
      const report=before.getByRole("region",{name:"Last native operation",exact:true});
      await report.getByText("Install outcome unconfirmed",{exact:true}).waitFor();
      assert.equal(await button(detail,recipe.installLabel).count(),0);
      assert.deepEqual(await nativeCalls(before),[checked,["windows_native_apply",{id:recipe.id,operation:"install"}]]);
    } finally { await before.close(); }

    const after=await newPage({viewport,reducedMotion:"reduce"},{...bridge,nativeFindings:[selected],deferNativeDiscovery:true});
    try {
      const beginCheck=async()=>{
        await check(after).press("Enter");
        await after.waitForFunction(()=>typeof window.finishNativeDiscovery==="function");
      };
      const finishCheck=()=>after.evaluate(()=>{
        const finish=window.finishNativeDiscovery;
        delete window.finishNativeDiscovery;
        finish();
      });
      await after.goto(content);
      await check(after).waitFor();
      assert.deepEqual(await nativeCalls(after),[],"A separate load must not auto-check, verify or retry an install.");
      await beginCheck();
      await finishCheck();
      const detail=await inspectComponent(after,recipe.name);
      const proof=detail.getByRole("list",{name:"Verification status",exact:true});
      const install=button(detail,recipe.installLabel), verify=button(detail,"Verify "+recipe.name);
      const deactivate=button(detail,"Deactivate "+recipe.name);
      await proof.getByText("Detected",{exact:true}).waitFor();
      assert.equal(await install.count(),0,"Do not offer a fresh install for the positive registered receipt.");
      assert.equal(await verify.isEnabled(),true);
      assert.equal(await deactivate.isEnabled(),true);
      await beginCheck();
      await proof.getByText("Last checked; refresh required",{exact:true}).waitFor();
      assert.equal(await install.count(),0,"A pending check cannot re-expose Install for the last known registered selection.");
      assert.equal(await verify.isDisabled(),true);
      assert.equal(await deactivate.count(),0);
      assert.deepEqual(await nativeCalls(after),[checked,checked],"Refresh cannot apply, verify or deactivate while pending.");
      await finishCheck();
      await proof.getByText("Detected",{exact:true}).waitFor();
      assert.equal(await install.count(),0);
      assert.equal(await verify.isEnabled(),true);
      assert.equal(await deactivate.isEnabled(),true);
      await verify.press("Enter");
      await proof.getByText("Verification passed",{exact:true}).waitFor();
      assert.equal(await install.count(),0);
      await deactivate.press("Enter");
      const review=after.getByRole("dialog",{name:"Review native removal",exact:true});
      await review.getByText(selected.location,{exact:true}).waitFor();
      await review.getByText(selected.managedGeneration,{exact:true}).waitFor();
      assert.equal(await active(button(review,"Cancel")),true);
      await after.keyboard.press("Escape");
      await review.waitFor({state:"hidden"});
      assert.equal(await active(deactivate),true);
      await proof.getByText("Verification passed",{exact:true}).waitFor();
      assert.deepEqual(await nativeCalls(after),[checked,checked,["windows_native_apply",
        {id:recipe.id,operation:"verify",generation:selected.managedGeneration}]]);
    } finally { await after.close(); }
  }
}

async function verifyReportedInstallRecheck({newPage,origin}) {
  const [recipe,other]=catalog.components;
  const otherPresent={id:other.id,status:"present",location:"C:/Fixture/launcher/payload",
    managedGeneration:"generation-B9z0V1q2KsA6xp7L",selectionRevision:"initial"};
  const inconclusive={id:recipe.id,status:"incomplete",location:null,detail:"Fixture could not inspect the current registration."};
  const button=(root,name)=>root.getByRole("button",{name,exact:true});
  const readCalls=page=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name!=="startup")
    .map(([name,args])=>args===undefined?[name]:[name,args]));
  const checked=["windows_native_discover"];
  for (const width of [600,1440]) {
    const published=width===600;
    const receipt={ok:true,location:findings[0].location,managedGeneration:hipGeneration,
      summary:published?"Fixture registered the native SDK.":recipe.name+" is already registered.",
      detail:published?"The initial SDK registration completed.":"No download or duplicate installation was started."};
    const eventual=published?hipAbsent:findings[0];
    const viewport={width,height:published?480:900},page=await newPage({viewport,reducedMotion:"reduce"},{
      platform:"windows",smoke:false,native:catalog,nativeFindings:[hipAbsent,otherPresent],deferNativeApply:true,
      nativeFindingsAt:{2:[inconclusive],4:[eventual]},nativeDiscoveryFailureAt:3});
    try {
      await page.goto(origin+"/#components");
      const check=button(page.locator("#library-native-action"),"Check this PC");
      const nav=page.getByRole("navigation",{name:"Workspace",exact:true});
      const visit=async name=>{
        await nav.getByRole("link",{name,exact:true}).press("Enter");
        await page.getByRole("heading",{name:name==="Workspace"?"Control room":"Component library",exact:true,level:1}).waitFor();
      };
      await check.press("Enter");
      const detail=await inspectComponent(page,recipe.name);
      const proof=detail.getByRole("list",{name:"Verification status",exact:true});
      const install=button(detail,recipe.installLabel),verify=button(detail,"Verify "+recipe.name);
      const deactivate=button(detail,"Deactivate "+recipe.name);
      const blocked=async()=>{
        await proof.getByText("Install reported",{exact:true}).waitFor();
        assert.equal(await install.count(),0,"A reported install must not offer duplicate approval.");
        assert.equal(await deactivate.count(),0);
        assert.equal(await verify.isDisabled(),true);
      };
      const review=page.getByRole("dialog",{name:"Review native install",exact:true});
      await proof.getByText("Not installed",{exact:true}).waitFor();
      await install.press("Enter");
      assert.equal(await button(review,"Cancel").evaluate(node=>node===document.activeElement),true);
      await button(review,"Confirm install").press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      await page.evaluate(receipt=>window.finishNativeApply(receipt),receipt);
      const report=page.getByRole("region",{name:"Last native operation",exact:true});
      await report.getByText("Installer reported success",{exact:true}).waitFor();
      assert.equal(await report.getByText("Install outcome unconfirmed",{exact:true}).count(),0);
      await blocked();
      const requested=[checked,["windows_native_apply",{id:recipe.id,operation:"install"}]];
      assert.deepEqual(await readCalls(page),requested);
      await button(report,"Check this PC before verifying").press("Enter");
      await detail.getByText(inconclusive.detail,{exact:true}).waitFor();
      await blocked();
      requested.push(checked);
      assert.deepEqual(await readCalls(page),requested);

      const unrelated=await inspectComponent(page,other.name);
      await button(unrelated,"Verify "+other.name).press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      await page.evaluate(()=>window.finishNativeApply());
      await unrelated.getByText("Verification passed",{exact:true}).waitFor();
      requested.push(["windows_native_apply",{id:other.id,operation:"verify",generation:otherPresent.managedGeneration}]);
      await inspectComponent(page,recipe.name);
      await blocked();
      assert.equal(await report.getByText("Installer reported success",{exact:true}).count(),0);

      await visit("Workspace");
      const target=page.locator("#view").getByRole("combobox",{name:"Execution target",exact:true});
      assert.equal(await target.getAttribute("id"),"windows-execution-target");
      await target.selectOption("wsl2");
      await page.waitForFunction(()=>document.querySelector("#announcement")?.textContent===
        "Existing WSL 2 selected. Review the connection before starting a check.");
      await target.selectOption("native");
      await page.waitForFunction(()=>document.querySelector("#announcement")?.textContent==="Windows (this PC) selected.");
      await visit("Components");
      await inspectComponent(page,recipe.name);
      await blocked();
      const calls=await readCalls(page);
      assert.deepEqual(calls.slice(0,-1),requested);
      assert.equal(calls.at(-1)?.[0],"wsl_disconnect","Switching back does not start or check WSL.");
      requested.push(calls.at(-1));

      await check.press("Enter");
      await page.locator("#library-native-context").getByText("Fixture refresh failed.",{exact:true}).waitFor();
      await blocked();
      requested.push(checked);
      await check.press("Enter");
      await proof.getByText(published?"Not installed":"Detected",{exact:true}).waitFor();
      requested.push(checked);
      if (published) {
        await install.press("Enter");
        assert.equal(await button(review,"Cancel").evaluate(node=>node===document.activeElement),true);
        await page.keyboard.press("Escape");
        assert.equal(await install.evaluate(node=>node===document.activeElement),true);
      } else {
        assert.equal(await install.count(),0);
        assert.equal(await verify.isEnabled(),true);
        assert.equal(await deactivate.isEnabled(),true);
      }
      assert.deepEqual(await readCalls(page),requested,"Every recheck and verification is explicit, and an absent result needs fresh consent.");
    } finally { await page.close(); }
  }
}

const graphicsRecipe = {
  id:"amd-nr-stage",name:"AMD NR offline graphics stage",version:"1.0",category:"Gaming",
  summary:"Processes explicitly selected local PFM files.",source:"Verified component fixture",
  downloadBytes:0,installLabel:"Install local stage",verification:"Run the WARP graphics self-test.",
  scope:"Current user's Rusty Stack native directory"
};
const graphicsFinding = {
  id:graphicsRecipe.id,status:"present",detail:"A managed generation is active.",
  location:"C:/Users/Fixture/AppData/Local/Rusty Stack/components/amd-nr-stage/"+generation,managedGeneration:generation,selectionRevision:"initial"
};
const graphicsCatalog = {...catalog,components:[...catalog.components,graphicsRecipe]};
const graphicsVerifyRequest = (selected,backend) => ({
  id:selected.id,operation:"verify",generation:selected.managedGeneration,
  selectionRevision:selected.selectionRevision,backend,
});

export async function verifyNativeReviewHistory({newPage,origin}) {
  const nativeInstall=catalog.components[0];
  const directml={...nativeInstall,id:"onnxruntime-directml",name:"ONNX Runtime (DirectML)",
    verification:"Run a small, authorized DirectML verification fixture."};
  const cases=[
    {recipe:nativeInstall,dialog:"Review native install",trigger:nativeInstall.installLabel},
    {recipe:directml,dialog:"Review DirectML verification",trigger:"Verify "+directml.name,
      observed:{...findings[0],id:directml.id}},
    {recipe:graphicsRecipe,dialog:"Use native graphics stage",trigger:"Use native graphics stage",
      observed:graphicsFinding,softwareCheck:true}
  ];
  for(const [index,{recipe,dialog,trigger,observed,softwareCheck}] of cases.entries()){
    const page=await newPage({viewport:index===0?{width:600,height:480}:{width:1000,height:700},reducedMotion:"reduce"},{
      platform:"windows",smoke:false,native:{schema:1,components:[recipe]},nativeFindings:observed?[observed]:[]
    });
    try {
      await page.goto(origin+"/#preferences");
      const prefs=page.getByRole("heading",{name:"Preferences",exact:true,level:1});
      const catalogHeading=page.getByRole("heading",{name:"Component library",exact:true,level:1});
      const review=page.getByRole("dialog",{name:dialog,exact:true});
      const nav=page.getByRole("navigation",{name:"Workspace",exact:true});
      const actions=()=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name.startsWith("windows_native_")));
      const open=async getButton=>{
        const button=getButton.getByRole("button",{name:trigger,exact:true});
        await button.press("Enter");
        await review.waitFor();
        assert.equal(await review.getByRole("button",{name:"Cancel",exact:true}).evaluate(node=>node===document.activeElement),true);
        return button;
      };
      await prefs.waitFor();
      await nav.getByRole("link",{name:"Components",exact:true}).press("Enter");
      await catalogHeading.waitFor();
      await page.locator("#library-native-action").getByRole("button",{name:"Check this PC",exact:true}).press("Enter");
      await page.locator("#library-native-context").getByText("Native discovery complete",{exact:true}).waitFor();
      const details=await inspectComponent(page,recipe.name);
      if(softwareCheck) {
        // The bridge is inert. Only a fixture WARP verification is authorized
        // to expose the image review; no file-picker request may be sent.
        await details.getByRole("button",{name:"Verify "+recipe.name,exact:true}).press("Enter");
        await details.getByRole("button",{name:trigger,exact:true}).waitFor();
      }
      const prior=await actions();
      assert.deepEqual(prior.map(([name])=>name),["windows_native_discover",...(softwareCheck?["windows_native_apply"]:[])]);
      if(softwareCheck)assert.deepEqual(prior[1][1],graphicsVerifyRequest(observed,"warp"));

      await open(details);
      await page.goBack();
      await prefs.waitFor();
      await review.waitFor({state:"hidden"});
      assert.equal(await page.locator("#confirmation").evaluate(node=>node.open),false);
      assert.equal(await page.locator("#view").evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await actions(),prior);
      await page.goForward();
      await catalogHeading.waitFor();
      assert.equal(await review.count(),0,"Returning must not revive an unsubmitted review.");
      const current=await open(await inspectComponent(page,recipe.name));
      await page.keyboard.press("Escape");
      await review.waitFor({state:"hidden"});
      assert.equal(await current.evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await actions(),prior);
      assert.equal(await page.evaluate(()=>window.fixtureCalls.some(([name])=>name.startsWith("wsl_"))),false);
    } finally {await page.close();}
  }
}

export async function verifyNativeManagement({newPage,origin,audit,screenshot,noOverflow}) {
  const qualification=JSON.parse(await readFile(new URL("../../packaging/qa/windows-amdnr-qualification-contract.json",import.meta.url),"utf8"));
  const {image:spec,report:proof,removal:retire}=qualification;
  const nativeLabels=(await readFile(new URL("../../engine/src/windows_native/graphics/dialogs.rs",import.meta.url),"utf8")).split("#[cfg(test)]")[0];
  const picker=qualification.picker;
  assert.deepEqual(Object.keys(picker).sort(),["denoised","openButton","output","outputLeaf","reference","saveButton"]);
  for (const title of [picker.reference,picker.denoised,picker.output])
    assert.ok(nativeLabels.includes('w!("'+title+'")'),"Native PFM selector title: "+title);
  for (const caption of [picker.openButton,picker.saveButton])
    assert.ok(nativeLabels.includes('SetOkButtonLabel(w!("'+caption+'"))'),"Native PFM action: "+caption);
  // The default leaf is optional and chosen by the spatial operation, not a
  // window title. The compiled Win32 tests exercise both absent and occupied leaves.
  assert.ok(nativeLabels.includes('ImageKind::Mix => "'+picker.outputLeaf+'"'));
  assert.ok(nativeLabels.includes(".SetFileName(PCWSTR(name.as_ptr()))"));
  const fileContract=await readFile(new URL("../../engine/src/windows_native/graphics/files.rs",import.meta.url),"utf8");
  for (const refusal of [proof.collisionBeforeWrite,proof.collisionAtPublish]) assert.ok(fileContract.includes('"'+refusal+'"'));
  const exact=(region,line)=>region.getByText(line,{exact:true}).waitFor();
  const calls=(page,command)=>page.evaluate(command=>window.fixtureCalls.filter(([name])=>name===command),command);
  const unrelated=findings.map(entry=>entry.id==="hip-fixture"?{id:entry.id,status:"incomplete"}:entry);
  const config={platform:"windows",native:graphicsCatalog,nativeFindings:[...unrelated,graphicsFinding]};
  const cleanupFailure="Could not confirm removal of the private temporary image files. The selected output was not changed.";
  const page=await newPage({viewport:{width:940,height:670}},{
    ...config,nativeWarpFixtureDetail:proof.warpProof,nativeImageResults:[
      {ok:false,cancelled:true,summary:"Windows file selection was dismissed."},
      {error:proof.collisionBeforeWrite},
      {defer:true,ok:true,summary:"New PFM saved.",detail:proof.mixSummary,location:"C:/Fixture/新規 image.pfm"},
      {error:proof.collisionAtPublish},
      {defer:true,error:cleanupFailure}
    ]
  });
  try {
    await page.goto(origin+"/#components");
    const stage=await inspectComponent(page,graphicsRecipe.name);
    const verify=stage.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true});
    const verifyHardware=stage.getByRole("button",{name:"Verify Direct3D GPU",exact:true});
    const use=stage.getByRole("button",{name:spec.use,exact:true});
    const remove=stage.getByRole("button",{name:"Deactivate "+graphicsRecipe.name,exact:true});
    const report=page.getByRole("region",{name:proof.scope,exact:true});
    const removal=page.getByRole("dialog",{name:retire.title,exact:true});
    const image=page.getByRole("dialog",{name:spec.use,exact:true});
    const choose=image.getByRole("button",{name:spec.approve,exact:true});
    const acknowledgeImageCancellation=async()=>{
      const progress=page.getByRole("region",{name:"Native operation",exact:true});
      await progress.getByRole("button",{name:"Cancel native operation",exact:true}).click();
      const acknowledged=progress.getByRole("button",{name:"Cancellation requested",exact:true});
      await acknowledged.waitFor();
      assert.equal(await acknowledged.isDisabled(),true);
      assert.equal(await report.count(),0,"An acknowledged request is not an operation receipt.");
    };
    await stage.waitFor();
    assert.equal(await verify.isDisabled(),true);
    assert.equal(await verifyHardware.isDisabled(),true);
    assert.equal(await use.count(),0);
    assert.equal(await remove.count(),0);
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await stage.getByText("Detected",{exact:true}).waitFor();
    assert.equal(await use.count(),0,"Detected is not verified");
    const launcher=await inspectComponent(page,"Standalone launcher fixture");
    await launcher.getByText("Needs attention",{exact:true}).waitFor();
    assert.equal(await launcher.getByRole("button",{name:/^Deactivate /}).count(),0,
      "An incomplete recipe cannot acquire a generation-bound deactivation action.");
    assert.equal(await launcher.getByRole("button",{name:"Verify Standalone launcher fixture",exact:true}).isDisabled(),true);
    await inspectComponent(page,graphicsRecipe.name);

    await remove.focus();
    await page.keyboard.press("Enter");
    for (const clause of [retire.componentLabel,retire.generationLabel,retire.locationLabel,generation,graphicsFinding.location,retire.body,retire.scope]) {
      await exact(removal,clause);
    }
    assert.equal(await removal.getByRole("button",{name:qualification.cancel,exact:true}).evaluate(node=>node===document.activeElement),true);
    await audit(page,"Windows remove managed generation review");
    await screenshot(page,"windows-native-removal-review");
    await page.keyboard.press("Escape");
    await removal.waitFor({state:"hidden"});
    assert.equal(await remove.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"windows_native_apply"),[]);

    await verify.focus();
    await page.keyboard.press("Enter");
    await use.waitFor();
    await exact(report,proof.verified);
    await exact(report,proof.warpProof);
    await exact(stage,proof.warpOnlyBadge);
    assert.equal(await stage.getByText(proof.hardwareBadge,{exact:true}).count(),0);
    assert.deepEqual(await calls(page,"windows_native_apply"),[
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"warp")]
    ]);
    assert.equal(await page.getByRole("button",{name:spec.use,exact:true}).count(),1);

    await use.focus();
    await page.keyboard.press("Enter");
    assert.equal(await image.locator("#dialog-body").textContent(),spec.body);
    for (const clause of [spec.body,spec.mixPlan,spec.scope,spec.deviceProof]) await exact(image,clause);
    const operation=image.getByRole("combobox",{name:spec.operationLabel,exact:true});
    const device=image.getByRole("combobox",{name:spec.deviceLabel,exact:true});
    const selection = field => field.evaluate(node=>node.selectedOptions[0].textContent);
    assert.equal(await selection(operation),spec.mixLabel);
    assert.equal(await selection(device),spec.warpLabel);
    assert.equal(await image.getByRole("button",{name:qualification.cancel,exact:true}).evaluate(node=>node===document.activeElement),true);
    assert.equal(await image.getByRole("option",{name:"Reconstruct correction",exact:true}).count(),0,
      "Previously approved stage without a capability declaration must not advertise residual reconstruction");
    assert.equal(await image.getByLabel("Processing device").inputValue(),"warp");
    assert.equal(await image.getByRole("option",{name:spec.unverifiedHardware,exact:true}).isDisabled(),true);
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
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"warp")],
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"hardware")],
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
    await exact(report,proof.imageFailed);
    await exact(report,graphicsRecipe.name+": "+proof.collisionBeforeWrite);
    assert.equal(await report.getByText(/New output/).count(),0);
    await use.click();
    await choose.click();
    const workspaceNav=page.getByRole("navigation",{name:"Workspace",exact:true});
    const preferencesLink=workspaceNav.getByRole("link",{name:"Preferences",exact:true});
    const preferencesHeading=page.getByRole("heading",{name:"Preferences",exact:true});
    const checksHeading=page.getByRole("heading",{name:"System checks",exact:true});
    const header=page.locator("header.chrome");
    const pendingShortcut=header.getByRole("button",{name:"Image operation · Checks",exact:true});
    const resultShortcut=header.getByRole("button",{name:"Image result · Checks",exact:true});
    const progress=page.getByRole("region",{name:"Native operation",exact:true});
    const handoffImages=await calls(page,"windows_native_image");
    const handoffScans=await calls(page,"windows_native_discover");
    assert.equal(handoffImages.length,3);

    await preferencesLink.click();
    await preferencesHeading.waitFor();
    assert.equal(await progress.count(),0,"Preferences does not mount the native operation panel.");
    await pendingShortcut.click();
    await checksHeading.waitFor();
    await acknowledgeImageCancellation();

    await preferencesLink.click();
    await preferencesHeading.waitFor();
    assert.equal(await report.count(),0);
    const motion=page.getByRole("combobox",{name:"Motion",exact:true});
    await motion.focus();
    await page.evaluate(()=>window.finishNativeImage());
    await resultShortcut.waitFor();
    assert.equal(new URL(page.url()).hash,"#preferences","A background result must not navigate away.");
    assert.equal(await motion.evaluate(node=>node===document.activeElement),true,"A background result must not steal focus.");
    await resultShortcut.click();
    await checksHeading.waitFor();
    await exact(report,proof.saved);
    assert.equal(await report.getByText(/did not confirm cancellation/).count(),0,
      "A real completed save remains success after a late cancellation request.");
    await exact(report,graphicsRecipe.name+": New PFM saved.");
    await exact(report,proof.mixSummary);
    await report.getByText("C:/Fixture/新規 image.pfm",{exact:true}).waitFor();
    assert.deepEqual(await calls(page,"windows_native_image"),handoffImages);
    assert.deepEqual(await calls(page,"windows_native_discover"),handoffScans);
    assert.equal((await calls(page,"windows_native_cancel")).length,1);
    await workspaceNav.getByRole("link",{name:"Components",exact:true}).click();
    await inspectComponent(page,graphicsRecipe.name);
    const imageCalls=[
      ["windows_native_image",{generation,selectionRevision:"initial",kind:"mix",backend:"warp",settings:{detail:0.65,colour:0.25}}],
      ["windows_native_image",{generation,selectionRevision:"initial",kind:"transfer",backend:"hardware",settings:{curve:"gamma22-decode"}}],
      ["windows_native_image",{generation,selectionRevision:"initial",kind:"mix",backend:"warp",settings:{detail:0.65,colour:0.25}}],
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

    await use.click();
    await choose.click();
    await exact(report,proof.imageFailed);
    await exact(report,graphicsRecipe.name+": "+proof.collisionAtPublish);
    assert.equal(await report.getByText(/New output/).count(),0);
    assert.deepEqual(await calls(page,"windows_native_image"),[...imageCalls,imageCalls[0]]);

    await use.click();
    await choose.click();
    await acknowledgeImageCancellation();
    await page.evaluate(()=>window.finishNativeImage());
    await exact(report,proof.imageFailed);
    await exact(report,graphicsRecipe.name+": "+cleanupFailure);
    await report.getByText(/did not confirm cancellation/).waitFor();
    assert.equal(await report.getByText("Image operation canceled",{exact:true}).count(),0);
    assert.equal(await report.getByText(/New output/).count(),0);
    assert.equal((await calls(page,"windows_native_cancel")).length,2);
    assert.deepEqual(await calls(page,"windows_native_image"),[...imageCalls,imageCalls[0],imageCalls[0]]);

    await remove.click();
    await page.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
    assert.equal((await calls(page,"windows_native_apply")).length,2,"Synthetic clicks must not confirm removal");
    await removal.getByRole("button",{name:retire.approve,exact:true}).click();
    await exact(report,proof.removed);
    await report.getByText(/Retained files:/).waitFor();
    await report.getByText(/removed-J9z0V1q2KsA6xp7L/).waitFor();
    await exact(report,proof.retained);
    await stage.getByText("Inactive",{exact:true}).waitFor();
    assert.equal(await use.count(),0);
    assert.equal(await remove.count(),0);
    assert.deepEqual(await calls(page,"windows_native_apply"),[
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"warp")],
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"hardware")],
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"remove",generation,selectionRevision:"initial"}],
    ]);
    assert.equal((await calls(page,"probe_runtime")).length,0);
  } finally { await page.close(); }

  const stale=await newPage({viewport:{width:300,height:650},forcedColors:"active",reducedMotion:"reduce"},{
    ...config,nativeVerifyGenerationByBackend:{hardware:"generation-X9z0V1q2KsA6xp7L"}
  });
  try {
    await stale.goto(origin+"/#components");
    await stale.getByRole("button",{name:"Check this PC",exact:true}).click();
    const stage=await inspectComponent(stale,graphicsRecipe.name);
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
    await stage.getByRole("button",{name:"Deactivate "+graphicsRecipe.name,exact:true}).click();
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
  await verifyCanceledGraphicsDeactivation({newPage,origin});
}

async function verifyCanceledGraphicsDeactivation({newPage,origin}) {
  const unresolved={id:graphicsRecipe.id,status:"incomplete",location:null,detail:"The active selection could not be checked."};
  const replacement={...graphicsFinding,selectionRevision:"4a".repeat(16),detail:"The same files have a new selection."};
  const page=await newPage({viewport:{width:1000,height:700},reducedMotion:"reduce"},{
    platform:"windows",smoke:false,native:graphicsCatalog,nativeFindings:[...findings,graphicsFinding],
    nativeFindingsAt:{2:[unresolved],3:[replacement]},deferNativeApply:true,deferNativeCancel:true
  });
  try {
    await page.goto(origin+"/#components");
    const button=(root,name)=>root.getByRole("button",{name,exact:true});
    const calls=()=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name.startsWith("windows_native_")));
    const moment=async ()=>{
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      await page.evaluate(()=>window.finishNativeApply());
    };
    await button(page,"Check this PC").press("Enter");
    const sdk=await inspectComponent(page,catalog.components[0].name);
    await button(sdk,"Verify "+catalog.components[0].name).press("Enter");
    await moment();
    await sdk.getByText("Verification passed",{exact:true}).waitFor();
    const stage=await inspectComponent(page,graphicsRecipe.name);
    const verify=button(stage,"Verify "+graphicsRecipe.name),verifyHardware=button(stage,"Verify Direct3D GPU");
    const use=button(stage,"Use native graphics stage"),remove=button(stage,"Deactivate "+graphicsRecipe.name);
    const install=button(stage,graphicsRecipe.installLabel);
    const warpProof=stage.getByText("WARP (software) verified",{exact:true});
    const gpuProof=stage.getByText("Direct3D GPU verified",{exact:true});
    await verify.press("Enter");
    await moment();
    await warpProof.waitFor();
    await verifyHardware.press("Enter");
    await moment();
    await gpuProof.waitFor();
    await use.waitFor();

    const dialog=page.getByRole("dialog",{name:"Review native removal",exact:true});
    await remove.press("Enter");
    await dialog.waitFor();
    assert.equal(await button(dialog,"Cancel").evaluate(node=>node===document.activeElement),true);
    await dialog.getByText(graphicsFinding.location,{exact:true}).waitFor();
    await button(dialog,"Deactivate and keep files").press("Enter");
    await requestSelectionStop(page);
    await page.evaluate(()=>window.finishNativeApply({ok:false,cancelled:true,location:null,summary:"This request made no changes."}));
    const report=page.getByRole("region",{name:"Last native operation",exact:true});
    const recheck=button(report,"Check this PC before taking another action");
    await report.getByText("Native operation canceled",{exact:true}).waitFor();
    assert.equal(await report.evaluate(node=>node===document.activeElement),true);
    assert.equal(await page.locator("#announcement").textContent(),
      "Native operation canceled. Check this PC to see whether this installation is still selected.");
    assert.equal(await report.getByRole("alert").count(),0);
    const expected=[
      ["windows_native_discover",undefined],
      ["windows_native_apply",{id:catalog.components[0].id,operation:"verify",generation:hipGeneration}],
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"warp")],
      ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"hardware")],
      ["windows_native_apply",{id:graphicsRecipe.id,operation:"remove",generation,selectionRevision:"initial"}],
    ];
    const jobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
    const removalId=jobs[3][1];
    assert.match(removalId,/^[a-f0-9]{32}$/);
    assert.equal(new Set(jobs.slice(0,4).map(([,id])=>id)).size,4);
    assert.deepEqual(jobs.map(([command])=>command),[
      "windows_native_apply","windows_native_apply","windows_native_apply","windows_native_apply","windows_native_cancel"]);
    assert.equal(jobs[4][1],removalId);
    expected.push(["windows_native_cancel",{jobId:removalId}]);
    assert.deepEqual((await calls()).map(([command,request])=>[command,request??undefined]),expected);
    const blocked=async ()=>{
      assert.equal(await install.count(),0);
      assert.equal(await remove.count(),0);
      assert.equal(await verify.isDisabled(),true);
      assert.equal(await verifyHardware.isDisabled(),true);
      assert.equal(await use.count(),0);
      assert.equal(await warpProof.count(),0);
      assert.equal(await gpuProof.count(),0);
      assert.equal(await stage.getByText(graphicsFinding.location,{exact:true}).count(),0);
    };
    await blocked();
    await inspectComponent(page,catalog.components[0].name);
    await sdk.getByText("Verification passed",{exact:true}).waitFor();
    assert.equal(await button(sdk,"Deactivate "+catalog.components[0].name).isEnabled(),true);
    await inspectComponent(page,graphicsRecipe.name);
    await recheck.press("Enter");
    await stage.getByText(unresolved.detail,{exact:true}).waitFor();
    await blocked();
    await recheck.press("Enter");
    await stage.getByText(replacement.detail,{exact:true}).waitFor();
    assert.equal(await recheck.count(),0);
    assert.equal(await verify.isEnabled(),true);
    assert.equal(await verifyHardware.isEnabled(),true);
    assert.equal(await use.count(),0,"New selection evidence is not a graphics verification.");
    assert.equal(await warpProof.count(),0);
    assert.equal(await gpuProof.count(),0);
    expected.push(["windows_native_discover",undefined],["windows_native_discover",undefined]);
    assert.deepEqual((await calls()).map(([command,request])=>[command,request??undefined]),expected);
    await verify.press("Enter");
    await moment();
    await warpProof.waitFor();
    await use.waitFor();
    assert.equal(await gpuProof.count(),0,"Only the explicitly reverified backend is trusted.");
    expected.push(["windows_native_apply",graphicsVerifyRequest(replacement,"warp")]);
    assert.deepEqual((await calls()).map(([command,request])=>[command,request??undefined]),expected);
  } finally { await page.close(); }
}

async function requestSelectionStop(page,mode="acknowledge-only") {
  const progress=page.getByRole("region",{name:"Native operation",exact:true});
  await progress.getByRole("button",{name:"Cancel native operation",exact:true}).press("Enter");
  await page.waitForFunction(()=>typeof window.finishNativeCancel==="function");
  assert.equal(await page.getByRole("region",{name:"Last native operation",exact:true}).count(),0,
    "A Stop request is not a settled operation.");
  assert.equal(await page.evaluate(mode=>window.finishNativeCancel(mode),mode),true);
  if (mode==="acknowledge-only") {
    const accepted=progress.getByRole("button",{name:"Cancellation requested",exact:true});
    await accepted.waitFor();
    assert.equal(await accepted.isDisabled(),true);
    assert.equal(await page.getByRole("region",{name:"Last native operation",exact:true}).count(),0,
      "A Stop acknowledgement is not a settled operation.");
  }
}

// Exact desktop IPC and trusted browser input against a deliberately inert backend.
export async function verifyNativeRemovalCompletion({newPage,origin,audit,noOverflow}) {
  const recipe=catalog.components[0],generation=hipGeneration,selectionRevision="3e".repeat(16);
  const localBase="C:/Fixture/RustyStack/"+Array(7).fill("long-owned-path-component-".repeat(4)).join("/")+"/HIP/";
  const location=localBase+generation+"/payload",retained=localBase+"removed-"+generation.slice("generation-".length);
  assert.ok(retained.length>600,"Keep the valid path outside bounded explanatory text.");
  const finding={id:recipe.id,status:"recoveryNeeded",recoveryGeneration:generation,selectionRevision,location,
    detail:"The previously reviewed removal kept this inactive generation in its original location."};
  const completed={ok:true,summary:"Fixture removal confirmed.",location:retained,managedGeneration:generation,selectionRevision};
  const canceled={ok:false,cancelled:true,location:null,summary:"This request did not move any files."};
  const unavailable={id:recipe.id,status:"incomplete",location:null,detail:"This recovery could not be checked."};
  const newer={...finding,selectionRevision:"2e".repeat(16),detail:"A different removal attempt now needs review."};
  const outcomes={
    completed,
    receiptIncomplete:{...completed,ok:false,summary:"Files moved, but the removal receipt did not finish."},
    mismatch:{...completed,selectionRevision:"3f".repeat(16)},
    canceledSame:canceled,
    canceledSuperseded:canceled,
  };
  for (const [outcome,receipt] of Object.entries(outcomes)) {
    const superseded=outcome==="canceledSuperseded";
    const page=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce",
      ...(outcome==="receiptIncomplete"?{forcedColors:"active"}:{})},{platform:"windows",smoke:false,
      native:{schema:1,components:[recipe]},nativeFindings:[finding],nativeFinishRemoval:receipt,
      nativeFindingsAt:superseded?{2:[unavailable],3:[newer]}:undefined,deferNativeCancel:receipt.cancelled===true});
    try {
      await page.goto(origin+"/#components");
      const button=(root,name)=>root.getByRole("button",{name,exact:true});
      const check=button(page.locator("#library-native-action"),"Check this PC");
      await check.press("Enter");
      const detail=await inspectComponent(page,recipe.name);
      const open=button(detail,"Review selection recovery"),verify=button(detail,"Verify "+recipe.name);
      const install=button(detail,recipe.installLabel);
      const modal=page.getByRole("dialog",{name:"Review Windows selection recovery",exact:true});
      const cancel=button(modal,"Cancel"),restore=button(modal,"Restore selection");
      const finish=button(modal,"Finish removal and keep files");
      const command=name=>page.evaluate(name=>window.fixtureCalls.filter(([command])=>command===name),name);
      const status=page.locator("#announcement");
      const active=node=>node.evaluate(element=>document.activeElement===element);
      await open.press("Enter");
      await modal.waitFor();
      assert.equal(await active(cancel),true,"Neither resolution is the default action.");
      await modal.getByText(location,{exact:true}).waitFor();
      await modal.getByText(generation,{exact:true}).waitFor();
      await modal.getByText(/Nothing is deleted/).waitFor();
      await modal.getByText(/without moving its files/).waitFor();
      await finish.evaluate(node=>node.click());
      assert.deepEqual(await command("windows_native_apply"),[],"Synthetic clicks cannot complete removal.");
      if (outcome==="completed") {
        await noOverflow(page,"Windows interrupted removal choice at 600 CSS px");
        await audit(page,"Windows interrupted removal choice at 600 CSS px");
        await page.evaluate(()=>{location.hash="#preferences";});
        await page.getByRole("heading",{name:"Preferences",level:1,exact:true}).waitFor();
        await modal.waitFor({state:"hidden"});
        assert.deepEqual(await command("windows_native_apply"),[],"A departed review cannot run either resolution.");
        await page.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name:"Components",exact:true}).press("Enter");
        await inspectComponent(page,recipe.name);
        await open.press("Enter");
        await modal.waitFor();
      }
      assert.equal(await active(cancel),true);
      await page.keyboard.press("Tab");
      assert.equal(await active(restore),true);
      await page.keyboard.press("Tab");
      assert.equal(await active(finish),true);
      await page.keyboard.press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      const progress=page.getByRole("region",{name:"Native operation",exact:true});
      const report=page.getByRole("region",{name:"Last native operation",exact:true});
      await progress.waitFor();
      assert.equal(await report.count(),0);
      assert.equal(await verify.isDisabled(),true);
      assert.equal(await install.count(),0);
      const expected=[["windows_native_apply",{id:recipe.id,operation:"finishRemoval",generation,selectionRevision}]];
      assert.deepEqual(await command("windows_native_apply"),expected);
      if (receipt.cancelled) {
        await requestSelectionStop(page);
        await button(progress,"Cancellation requested").waitFor();
        assert.equal(await report.count(),0,"An accepted request doesn't confirm that nothing moved.");
      }
      await page.evaluate(()=>window.finishNativeApply());
      if(outcome==="completed") {
        await report.getByText("Removal finished",{exact:true}).waitFor();
        await report.getByText(retained,{exact:true}).waitFor();
        assert.equal(await report.getByText(location,{exact:true}).count(),0);
        assert.equal(await open.count(),0);
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        await button(report,"Check this PC before installing again").press("Enter");
        await install.waitFor();
        assert.equal(await install.isEnabled(),true);
        assert.equal(await verify.isDisabled(),true,"Completion is never a selected or verified generation.");
      } else if (outcome==="receiptIncomplete") {
        await report.getByText("Files retained, removal receipt incomplete",{exact:true}).waitFor();
        await report.getByText(retained,{exact:true}).waitFor();
        assert.equal(await report.getByText("Removal finished",{exact:true}).count(),0);
        assert.equal(await report.getByRole("alert").count(),0,"The shared status announces once.");
        await status.filter({hasText:"Files retained, removal receipt incomplete."}).waitFor();
        await noOverflow(page,"Windows retained long path at 600 CSS px in forced colours");
        await audit(page,"Windows retained long path at 600 CSS px in forced colours");
        assert.equal(await open.count(),0);
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        await button(report,"Check this PC before taking another action").press("Enter");
        await button(detail,"Review removal receipt").waitFor();
        assert.equal(await open.count(),0,"A moved payload cannot offer original-selection recovery.");
        assert.equal(await install.count(),0,"An unconfirmed retained receipt is not a clean install state.");
      } else if (outcome==="mismatch") {
        await report.getByText("Removal completion could not be confirmed",{exact:true}).waitFor();
        assert.equal(await report.getByText(retained,{exact:true}).count(),0,"A different attempt cannot claim a retained location.");
        assert.equal(await report.getByRole("alert").count(),0,"The shared status announces once.");
        await status.filter({hasText:"Removal completion could not be confirmed."}).waitFor();
        assert.equal(await open.count(),0);
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        await button(report,"Check this PC before retrying").press("Enter");
        await open.waitFor();
      } else {
        await report.getByText("Native operation canceled",{exact:true}).waitFor();
        await status.filter({hasText:"Native operation canceled. Check this PC to see whether this recovery is still current."}).waitFor();
        assert.equal(await open.count(),0,"A confirmed cancel is not a fresh observation of the reviewed attempt.");
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        assert.equal((await command("windows_native_discover")).length,1,"Cancel must not start discovery.");
        const jobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
        assert.deepEqual(jobs.map(([command])=>command),["windows_native_apply","windows_native_cancel"]);
        assert.match(jobs[0][1],/^[a-f0-9]{32}$/);
        assert.equal(jobs[0][1],jobs[1][1]);
        const recheck=button(report,"Check this PC before taking another action");
        await recheck.press("Enter");
        if (superseded) {
          await detail.getByText(unavailable.detail,{exact:true}).waitFor();
          assert.equal(await open.count(),0,"An inconclusive scan cannot reopen recovery.");
          assert.equal(await install.count(),0);
          assert.equal(await verify.isDisabled(),true);
          await recheck.press("Enter");
          await detail.getByText(newer.detail,{exact:true}).waitFor();
        }
        await open.waitFor();
        assert.equal(await open.isEnabled(),true,"Fresh evidence allows a new deliberate review.");
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        assert.equal(await recheck.count(),0);
        assert.deepEqual(await command("windows_native_apply"),expected,"Discovery cannot reapply the old review.");
        await open.press("Enter");
        await modal.waitFor();
        assert.equal(await active(cancel),true,"The new review must still default to Cancel.");
        if (superseded) {
          await finish.press("Enter");
          await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
          expected.push(["windows_native_apply",{id:recipe.id,operation:"finishRemoval",generation,
            selectionRevision:newer.selectionRevision}]);
          await requestSelectionStop(page);
          await page.evaluate(()=>window.finishNativeApply());
          await report.getByText("Native operation canceled",{exact:true}).waitFor();
          const nextJobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
          const newerId=nextJobs[2][1];
          assert.match(newerId,/^[a-f0-9]{32}$/);
          assert.notEqual(newerId,jobs[0][1]);
          assert.deepEqual(nextJobs,[...jobs,["windows_native_apply",newerId],["windows_native_cancel",newerId]]);
          assert.equal(await open.count(),0);
        } else {
          await page.keyboard.press("Escape");
          await modal.waitFor({state:"hidden"});
        }
      }
      assert.deepEqual(await command("windows_native_apply"),expected,"Only explicitly confirmed operations may run.");
      assert.equal((await command("windows_native_discover")).length,superseded?3:2,
        "Only explicitly requested discovery may run.");
      assert.equal(await page.evaluate(()=>window.fixtureCalls.some(([name])=>name.startsWith("wsl_"))),false);
    } finally {await page.close();}
  }
}

// A fresh renderer has only the durable native discovery outcome, not a
// previous removal dialog or operation promise.
export async function verifyNativeRetainedReceipt({newPage,origin,audit,noOverflow}) {
  const recipe=catalog.components[0],generation=hipGeneration,selectionRevision="4e".repeat(16);
  const retained="C:/Fixture/"+Array(7).fill("long-owned-retention-prefix-".repeat(4)).join("/")+
    "/HIP/removed-"+generation.slice("generation-".length);
  assert.ok(retained.length>600);
  const finding={id:recipe.id,status:"recoveryReceiptPending",recoveryGeneration:generation,
    selectionRevision,location:retained,detail:"Files are already retained; only the removal receipt remains."};
  const result={ok:true,summary:"Fixture receipt finalized.",location:retained,managedGeneration:generation,selectionRevision};
  for (const [width,outcome] of [[600,"completed"],[1440,"mismatch"],[600,"canceledGone"]]) {
    const canceled=outcome==="canceledGone", missing={id:recipe.id,status:"notInstalled",location:null};
    const page=await newPage({viewport:{width,height:width===600?480:900},reducedMotion:"reduce",
      ...(width===600?{forcedColors:"active"}:{})},{platform:"windows",smoke:false,native:{schema:1,components:[recipe]},
      nativeFindings:[finding],nativeFindingsAt:canceled?{2:[missing]}:undefined,deferNativeCancel:canceled,
      nativeReceiptFinalization:canceled?{ok:false,cancelled:true,location:null}:
        outcome==="completed"?result:{...result,location:"C:/Fixture/WrongFolder"}});
    try {
      await page.goto(origin+"/#components");
      const button=(root,name)=>root.getByRole("button",{name,exact:true});
      const command=name=>page.evaluate(name=>window.fixtureCalls.filter(([cmd])=>cmd===name),name);
      assert.equal((await command("windows_native_apply")).length,0);
      assert.equal((await command("windows_native_discover")).length,0);
      await button(page.locator("#library-native-action"),"Check this PC").press("Enter");
      const detail=await inspectComponent(page,recipe.name);
      const review=button(detail,"Review removal receipt"),install=button(detail,recipe.installLabel);
      const verify=button(detail,"Verify "+recipe.name);
      await detail.getByText(retained,{exact:true}).waitFor();
      assert.equal(await install.count(),0);
      assert.equal(await verify.isDisabled(),true);
      assert.equal(await button(detail,"Review selection recovery").count(),0);
      const dialog=page.getByRole("dialog",{name:"Review removal receipt",exact:true});
      const cancel=button(dialog,"Cancel"),finalize=button(dialog,"Finalize removal receipt");
      await review.press("Enter");
      await dialog.waitFor();
      assert.equal(await cancel.evaluate(node=>node===document.activeElement),true);
      await dialog.getByText(retained,{exact:true}).waitFor();
      await dialog.getByText(/does not move or restore them/).waitFor();
      assert.equal(await button(dialog,"Restore selection").count(),0);
      assert.equal(await button(dialog,"Finish removal and keep files").count(),0);
      await finalize.evaluate(node=>node.click());
      assert.deepEqual(await command("windows_native_apply"),[]);
      if (outcome==="completed") {
        await noOverflow(page,"Windows receipt-only recovery review at 600 CSS px");
        await audit(page,"Windows receipt-only recovery review in forced colours");
      }
      await finalize.press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      assert.deepEqual(await command("windows_native_apply"),[
        ["windows_native_apply",{id:recipe.id,operation:"finalizeRemovalReceipt",generation,selectionRevision}]
      ],"The reviewed request carries exact generation and attempt identity only, never a path.");
      const stop=button(page.getByRole("region",{name:"Native operation",exact:true}),"Cancel native operation");
      if (canceled) await requestSelectionStop(page);
      else await stop.focus();
      await page.evaluate(()=>window.finishNativeApply());
      const report=page.getByRole("region",{name:"Last native operation",exact:true});
      if (outcome==="completed") {
        await report.getByText("Removal receipt finalized",{exact:true}).waitFor();
        await report.getByText(retained,{exact:true}).waitFor();
        assert.equal(await report.evaluate(node=>node===document.activeElement),true);
        assert.equal(await install.count(),0);
        await button(report,"Check this PC before installing again").press("Enter");
        await install.waitFor();
      } else if (canceled) {
        await report.getByText("Native operation canceled",{exact:true}).waitFor();
        assert.equal(await report.evaluate(node=>node===document.activeElement),true);
        assert.equal(await report.getByText("Removal receipt finalized",{exact:true}).count(),0);
        assert.equal(await review.count(),0);
        assert.equal(await install.count(),0);
        assert.equal(await verify.isDisabled(),true);
        assert.equal((await command("windows_native_discover")).length,1);
        const jobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
        assert.match(jobs[0][1],/^[a-f0-9]{32}$/);
        assert.deepEqual(jobs,[["windows_native_apply",jobs[0][1]],["windows_native_cancel",jobs[0][1]]]);
        await button(report,"Check this PC before taking another action").press("Enter");
        await install.waitFor();
        assert.equal(await install.isEnabled(),true,"An explicit clean read, not cancel, permits an install review.");
        assert.equal(await review.count(),0,"Do not offer a receipt that is no longer pending.");
      } else {
        await report.getByText("Removal receipt could not be finalized",{exact:true}).waitFor();
        assert.equal(await report.getByText("C:/Fixture/WrongFolder",{exact:true}).count(),0);
        assert.equal(await report.getByText("Removal receipt finalized",{exact:true}).count(),0);
        await button(report,"Check this PC before retrying").press("Enter");
        await review.waitFor();
        assert.equal(await install.count(),0);
      }
      assert.equal(await verify.isDisabled(),true);
      assert.equal((await command("windows_native_apply")).length,1);
      assert.equal((await command("windows_native_discover")).length,2);
    } finally {await page.close();}
  }
}

export async function verifyNativeSelectionRecovery({newPage,origin,audit,noOverflow}) {
  const source=catalog.components[0],unavailable="No pinned download is offered for this fixture.";
  const generation=hipGeneration,location="C:/Fixture/RustyStack/HIP/"+generation+"/payload";
  const staleGeneration="generation-X9z0V1q2KsA6xp7L";
  const selectionRevision="9d7a3b6e1204f391a707cdeb81725604",staleRevision="ae8b4c7f2315a4a2b818defc92836715";
  const retained={id:source.id,status:"recoveryNeeded",recoveryGeneration:generation,location,
    detail:"An interrupted removal retained the original generation; it is not selected."};
  const finding={...retained,selectionRevision};
  const busy={id:source.id,status:"incomplete",detail:"This component has another active operation; wait before retrying."};
  const readCalls=page=>page.evaluate(()=>window.fixtureCalls);
  const applies=async page=>(await readCalls(page)).filter(([command])=>command==="windows_native_apply");
  const assertUnavailable=async control=>{
    const count=await control.count();
    assert.ok(count<=1 && (count===0 || await control.isDisabled()),"Recovery cannot grant unrelated component actions.");
  };
  const action=(scope,name)=>scope.getByRole("button",{name,exact:true});
  const restoredElsewhere={id:source.id,status:"present",location,managedGeneration:generation,
    selectionRevision:staleRevision,detail:"A separate owner already restored the selection."};
  for(const outcome of ["restore","canceled","wrong-generation","wrong-revision","legacy","malformed-discovery"]) {
    // A retained generation can be restored even with no current install
    // offer. The other cases retain a real fresh-install affordance to gate.
    const recipe=outcome==="restore"?{...source,installAvailability:{state:"unavailable",reason:unavailable}}:source;
    const page=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{
      platform:"windows",smoke:false,native:{schema:1,components:[recipe]},
      nativeFindings:[outcome==="malformed-discovery"?{...finding,selectionRevision:"initial"}:
        outcome==="legacy"?{...retained,status:"recoveryUnbound"}:finding],
      nativeFindingsAt:outcome==="wrong-revision"?{2:[busy],3:[finding]}:
        outcome==="canceled"?{2:[restoredElsewhere]}:undefined,
      deferNativeCancel:outcome==="canceled",
      nativeRestoreSelectionMismatch:outcome==="wrong-generation"?staleGeneration:undefined,
      nativeRestoreRevisionMismatch:outcome==="wrong-revision"?staleRevision:undefined
    });
    try {
      await page.goto(origin+"/#components");
      const check=action(page.locator("#library-native-action"),"Check this PC");
      await check.press("Enter");
      const detail=await inspectComponent(page,recipe.name);
      const recover=action(detail,"Review selection recovery"),verify=action(detail,"Verify "+recipe.name);
      const install=action(detail,recipe.installLabel),deactivate=action(detail,"Deactivate "+recipe.name);
      const proof=detail.getByRole("list",{name:"Verification status",exact:true});
      if(outcome==="malformed-discovery") {
        await page.locator("#library-native-context").getByText("Native discovery failed",{exact:true}).waitFor();
        assert.equal(await proof.getByText("Recovery needed",{exact:true}).count(),0);
        await assertUnavailable(recover);
        await assertUnavailable(verify);
        await assertUnavailable(deactivate);
        await assertUnavailable(install);
        assert.deepEqual((await readCalls(page)).map(([name])=>name),["startup","windows_native_discover"]);
        continue;
      }
      if(outcome==="legacy") {
        await proof.getByText("Older recovery needs attention",{exact:true}).waitFor();
        await detail.getByText(location,{exact:true}).waitFor();
        await detail.getByText(/cannot restore this older selection or install over it/).waitFor();
        for (const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
        assert.deepEqual((await readCalls(page)).map(([name])=>name),["startup","windows_native_discover"]);
        continue;
      }
      await proof.getByText("Recovery needed",{exact:true}).waitFor();
      await detail.getByText(location,{exact:true}).waitFor();
      if(outcome==="restore")await detail.getByText(unavailable,{exact:true}).waitFor();
      await assertUnavailable(install);
      await assertUnavailable(verify);
      await assertUnavailable(deactivate);
      const dialog=page.getByRole("dialog",{name:"Review Windows selection recovery",exact:true});
      const focused=node=>node.evaluate(el=>el===document.activeElement);
      const confirm=action(dialog,"Restore selection"),cancel=action(dialog,"Cancel");
      await recover.press("Enter");
      await dialog.waitFor();
      assert.equal(await focused(cancel),true);
      await dialog.getByText(location,{exact:true}).waitFor();
      await dialog.getByText(generation,{exact:true}).waitFor();
      await confirm.evaluate(node=>node.click());
      assert.deepEqual(await applies(page),[],"An untrusted click cannot restore a selection.");
      assert.equal(await focused(cancel),true);
      await page.keyboard.press("Escape");
      await dialog.waitFor({state:"hidden"});
      assert.equal(await focused(recover),true);
      assert.deepEqual(await applies(page),[]);

      if(outcome==="restore") {
        await recover.press("Enter");
        await dialog.waitFor();
        assert.equal(await focused(cancel),true);
        await page.evaluate(()=>{location.hash="#preferences";});
        await page.getByRole("heading",{name:"Preferences",exact:true,level:1}).waitFor();
        await dialog.waitFor({state:"hidden"});
        assert.equal(await page.locator("#confirmation").evaluate(node=>node.open),false);
        assert.equal(await page.locator("#view").evaluate(node=>
          node===document.activeElement&&node.getAttribute("aria-label")==="Preferences"),true);
        assert.deepEqual((await readCalls(page)).map(([name])=>name),["startup","windows_native_discover"]);
        await page.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name:"Components",exact:true}).press("Enter");
        await inspectComponent(page,recipe.name);
        assert.equal(await dialog.count(),0,"Returning to the library must not resurrect a retired review.");
      }

      await recover.press("Enter");
      await dialog.waitFor();
      assert.equal(await focused(cancel),true);
      await page.keyboard.press("Tab");
      assert.equal(await focused(confirm),true);
      await page.keyboard.press("Enter");
      await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
      await page.getByRole("region",{name:"Native operation",exact:true}).waitFor();
      const report=page.getByRole("region",{name:"Last native operation",exact:true});
      assert.equal(await report.getByText("Selection restored",{exact:true}).count(),0,"A pending operation is not a restoration.");
      const expected=[["windows_native_apply",{id:source.id,operation:"restoreSelection",generation,selectionRevision}]];
      assert.deepEqual(await applies(page),expected);
      const jobCalls=await page.evaluate(()=>window.fixtureNativeJobCalls);
      assert.equal(jobCalls.length,1);
      assert.equal(jobCalls[0][0],"windows_native_apply");
      assert.match(jobCalls[0][1],/^[0-9a-f]{32}$/);

      if(outcome==="canceled") {
        await requestSelectionStop(page,"deliver");
        await report.getByText("Native operation canceled",{exact:true}).waitFor();
        assert.equal(await focused(report),true);
        assert.equal(await detail.getByText(location,{exact:true}).count(),0);
        for(const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
        assert.deepEqual(await page.evaluate(()=>window.fixtureNativeJobCalls),
          [...jobCalls,["windows_native_cancel",jobCalls[0][1]]]);
        assert.deepEqual((await readCalls(page)).map(([name])=>name),
          ["startup","windows_native_discover","windows_native_apply","windows_native_cancel"]);
        await action(report,"Check this PC before taking another action").press("Enter");
        await detail.getByText(restoredElsewhere.detail,{exact:true}).waitFor();
        assert.equal(await verify.isEnabled(),true);
        assert.equal(await deactivate.isEnabled(),true);
        assert.equal(await recover.count(),0);
        assert.equal(await proof.getByText("Verification passed",{exact:true}).count(),0);
        assert.deepEqual(await applies(page),expected,"Rediscovery does not repeat Restore or run Verify.");
        continue;
      }
      await page.evaluate(()=>window.finishNativeApply());
      if(outcome==="restore") {
        await report.getByText("Selection restored",{exact:true}).waitFor();
        await report.getByText(location,{exact:true}).waitFor();
        await proof.getByText("Detected",{exact:true}).waitFor();
        assert.equal(await proof.getByText("Verification passed",{exact:true}).count(),0);
        await detail.getByText(generation,{exact:true}).waitFor();
        await detail.getByText(location,{exact:true}).waitFor();
        assert.equal(await verify.isEnabled(),true,"A separate verification can now be explicitly requested.");
        assert.equal(await recover.count(),0);
        await assertUnavailable(install);
      } else {
        await report.getByText("Selection recovery could not be confirmed",{exact:true}).waitFor();
        assert.match(await report.textContent(),/Check this PC/);
        assert.equal(await report.getByText("Selection restored",{exact:true}).count(),0);
        await assertUnavailable(recover);
        await assertUnavailable(verify);
        await assertUnavailable(install);
      }
      assert.deepEqual(await applies(page),expected,"No automatic verification or repeated restore.");
      assert.deepEqual((await readCalls(page)).map(([name])=>name),
        ["startup","windows_native_discover","windows_native_apply"],"No automatic rescan, installer or WSL operation.");
      if(outcome==="wrong-generation" || outcome==="wrong-revision") {
        await check.press("Enter");
        const commands=["startup","windows_native_discover","windows_native_apply","windows_native_discover"];
        if(outcome==="wrong-revision") {
          await detail.getByText(busy.detail,{exact:true}).waitFor();
          for (const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
          assert.deepEqual((await readCalls(page)).map(([name])=>name),commands);
          await check.press("Enter");
          commands.push("windows_native_discover");
        }
        await proof.getByText("Recovery needed",{exact:true}).waitFor();
        assert.equal(await recover.isEnabled(),true,"Only a fresh valid discovery permits another review.");
        await assertUnavailable(install);
        assert.deepEqual(await applies(page),expected);
        assert.deepEqual((await readCalls(page)).map(([name])=>name),commands);
      } else {
        await verify.press("Enter");
        await proof.getByText("Verification passed",{exact:true}).waitFor();
        assert.deepEqual(await applies(page),[...expected,["windows_native_apply",{id:source.id,operation:"verify",generation}]]);
        const verifiedJobs=await page.evaluate(()=>window.fixtureNativeJobCalls);
        assert.equal(verifiedJobs.length,2);
        assert.match(verifiedJobs[1][1],/^[a-f0-9]{32}$/);
        assert.notEqual(verifiedJobs[0][1],verifiedJobs[1][1]);
      }
    } finally {await page.close();}
  }

  // A cold Windows discovery can find unresolved removal history without
  // having previously offered recovery. Do not open a mutation review from
  // that evidence, including after another route or an inconclusive recheck.
  const blocked={id:source.id,status:"recoveryBlocked",location:null,
    detail:"Rusty Stack could not confirm the local removal history. Check this PC before installing or restoring this component."};
  const missing={id:source.id,status:"notInstalled",detail:"No selected component remains."};
  const historical={...retained,status:"recoveryUnbound",detail:"This older removal has no attempt identity."};
  for (const final of [missing,finding,historical]) {
    const page=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{
      platform:"windows",smoke:false,native:{schema:1,components:[source]},
      nativeFindings:[blocked],nativeFindingsAt:{2:[busy],3:[final]}
    });
    try {
      await page.goto(origin+"/#components");
      const check=action(page.locator("#library-native-action"),"Check this PC");
      await check.press("Enter");
      const detail=await inspectComponent(page,source.name);
      const proof=detail.getByRole("list",{name:"Verification status",exact:true});
      const recover=action(detail,"Review selection recovery"),verify=action(detail,"Verify "+source.name);
      const install=action(detail,source.installLabel),deactivate=action(detail,"Deactivate "+source.name);
      const dialog=page.locator("#confirmation");
      const assertBlocked=async ()=>{
        for (const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
        assert.equal(await dialog.evaluate(node=>node.open),false);
        assert.deepEqual(await applies(page),[]);
      };
      await proof.getByText("Recovery needs a fresh check",{exact:true}).waitFor();
      await detail.getByText(blocked.detail,{exact:true}).waitFor();
      assert.equal(await detail.getByText("Observed location",{exact:true}).count(),0);
      assert.equal(await detail.getByText("Previous managed generation",{exact:true}).count(),0);
      assert.equal(await page.locator("#announcement").textContent(),
        "Native Windows discovery complete. Selection recovery still needs a check.");
      await assertBlocked();
      if (final===missing) {
        await noOverflow(page,"Fresh blocked Windows recovery at 600 CSS px");
        await audit(page,"Fresh blocked Windows recovery at 600 CSS px");
      }

      const nav=page.getByRole("navigation",{name:"Workspace",exact:true});
      await nav.getByRole("link",{name:"Preferences",exact:true}).press("Enter");
      await page.getByRole("heading",{name:"Preferences",exact:true,level:1}).waitFor();
      await nav.getByRole("link",{name:"Components",exact:true}).press("Enter");
      await inspectComponent(page,source.name);
      await proof.getByText("Recovery needs a fresh check",{exact:true}).waitFor();
      await assertBlocked();
      assert.deepEqual((await readCalls(page)).map(([name])=>name),["startup","windows_native_discover"]);

      // Returning to the same Windows PC after viewing WSL must retain only
      // the need to recheck, not any old observations or implicit connection.
      await nav.getByRole("link",{name:"Workspace",exact:true}).press("Enter");
      const view=page.locator("#view");
      await view.getByRole("heading",{name:"Control room",exact:true,level:1}).waitFor();
      // Match the accessible name, not the label DOM text with both options.
      const target=view.getByRole("combobox",{name:"Execution target",exact:true});
      await target.waitFor();
      assert.equal(await target.count(),1);
      assert.equal(await target.getAttribute("id"),"windows-execution-target");
      assert.equal(await target.inputValue(),"native");
      await target.selectOption("wsl2");
      await page.waitForFunction(()=>document.querySelector("#announcement")?.textContent===
        "Existing WSL 2 selected. Review the connection before starting a check.");
      assert.equal(await target.inputValue(),"wsl2");
      assert.equal(await view.locator("[data-native-action]").count(),0,"WSL has no Windows component actions.");
      await target.selectOption("native");
      await page.waitForFunction(()=>document.querySelector("#announcement")?.textContent==="Windows (this PC) selected.");
      assert.equal(await target.inputValue(),"native");
      await nav.getByRole("link",{name:"Components",exact:true}).press("Enter");
      await inspectComponent(page,source.name);
      await proof.getByText("Check this PC before taking another action",{exact:true}).waitFor();
      assert.equal(await detail.getByText(blocked.detail,{exact:true}).count(),0);
      await assertBlocked();

      await check.press("Enter");
      await detail.getByText(busy.detail,{exact:true}).waitFor();
      await proof.getByText("Check this PC before taking another action",{exact:true}).waitFor();
      await assertBlocked();

      await check.press("Enter");
      if (final===historical) {
        await proof.getByText("Older recovery needs attention",{exact:true}).waitFor();
        await detail.getByText(historical.detail,{exact:true}).waitFor();
        assert.equal(await page.locator("#announcement").textContent(),"Native Windows discovery complete.",
          "A recognized legacy receipt stays blocked without falsely announcing another check as a cure.");
        await assertBlocked();
        assert.deepEqual((await readCalls(page)).map(([name])=>name),
          ["startup","windows_native_discover","wsl_disconnect","windows_native_discover","windows_native_discover"]);
        continue;
      }
      const eligible=final===missing?install:recover;
      await eligible.waitFor();
      assert.equal(await eligible.isEnabled(),true);
      for (const control of [final===missing?recover:install,verify,deactivate]) await assertUnavailable(control);
      await eligible.press("Enter");
      const review=page.getByRole("dialog",{name:final===missing?"Review native install":"Review Windows selection recovery",exact:true});
      await review.waitFor();
      assert.equal(await action(review,"Cancel").evaluate(node=>node===document.activeElement),true);
      await page.keyboard.press("Escape");
      await review.waitFor({state:"hidden"});
      assert.equal(await eligible.evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await applies(page),[]);
      assert.deepEqual((await readCalls(page)).map(([name])=>name),
        ["startup","windows_native_discover","wsl_disconnect","windows_native_discover","windows_native_discover"]);
    } finally {await page.close();}
  }

  // Another kind of incomplete check is not evidence of removal custody;
  // keep its ordinary review available, without sending an installer request.
  const ordinary=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{
    platform:"windows",smoke:false,native:{schema:1,components:[source]},nativeFindings:[busy]
  });
  try {
    await ordinary.goto(origin+"/#components");
    await action(ordinary.locator("#library-native-action"),"Check this PC").press("Enter");
    const details=await inspectComponent(ordinary,source.name);
    await details.getByText(busy.detail,{exact:true}).waitFor();
    await assertUnavailable(action(details,"Review selection recovery"));
    await assertUnavailable(action(details,"Verify "+source.name));
    const install=action(details,source.installLabel);
    assert.equal(await install.isEnabled(),true);
    await install.press("Enter");
    const review=ordinary.getByRole("dialog",{name:"Review native install",exact:true});
    await review.waitFor();
    assert.equal(await action(review,"Cancel").evaluate(node=>node===document.activeElement),true);
    await ordinary.keyboard.press("Escape");
    await review.waitFor({state:"hidden"});
    assert.equal(await install.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual((await readCalls(ordinary)).map(([name])=>name),["startup","windows_native_discover"]);
  } finally {await ordinary.close();}

  const page=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{
    platform:"windows",smoke:false,native:{schema:1,components:[source]},nativeRemoveFailure:true,
    nativeFindings:[{id:source.id,status:"present",location,managedGeneration:generation,selectionRevision}],
    nativeFindingsAt:{2:[busy],3:[{id:source.id,status:"notInstalled",detail:"No selected component remains."}]}
  });
  try {
    await page.goto(origin+"/#components");
    const check=action(page.locator("#library-native-action"),"Check this PC");
    await check.press("Enter");
    const detail=await inspectComponent(page,source.name);
    const deactivate=action(detail,"Deactivate "+source.name),install=action(detail,source.installLabel);
    const verify=action(detail,"Verify "+source.name),recover=action(detail,"Review selection recovery");
    const review=page.getByRole("dialog",{name:"Review native removal",exact:true});
    await deactivate.press("Enter");
    await review.getByText(/not after a completed removal/).waitFor();
    await page.evaluate(()=>{location.hash="#preferences";});
    await page.getByRole("heading",{name:"Preferences",exact:true,level:1}).waitFor();
    await review.waitFor({state:"hidden"});
    assert.deepEqual(await applies(page),[],"A departed removal review never grants a mutation.");
    await page.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name:"Components",exact:true}).press("Enter");
    await inspectComponent(page,source.name);
    await deactivate.press("Enter");
    assert.equal(await action(review,"Cancel").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Tab");
    assert.equal(await action(review,"Deactivate and keep files").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter");
    const report=page.getByRole("region",{name:"Last native operation",exact:true});
    await report.getByText("Deactivation did not finish",{exact:true}).waitFor();
    await report.getByRole("button",{name:"Check this PC before retrying",exact:true}).waitFor();
    const removalRequest=[["windows_native_apply",{id:source.id,operation:"remove",generation,selectionRevision}]];
    assert.deepEqual(await applies(page),removalRequest);
    for (const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
    await check.press("Enter");
    await detail.getByText(busy.detail,{exact:true}).waitFor();
    for (const control of [recover,verify,deactivate,install]) await assertUnavailable(control);
    await check.press("Enter");
    await detail.getByText("No selected component remains.",{exact:true}).waitFor();
    assert.equal(await install.isEnabled(),true);
    assert.deepEqual(await applies(page),removalRequest,"Only a new explicit review could request installation.");
    assert.deepEqual((await readCalls(page)).map(([name])=>name),
      ["startup","windows_native_discover","windows_native_apply","windows_native_discover","windows_native_discover"]);
  } finally {await page.close();}
}

async function verifyDepartingDirectNativeVerification({newPage,origin}) {
  const cases=[
    {width:600,height:480,route:"components",title:"Component library",link:"Components",
      id:"mpi4py",name:"mpi4py (Microsoft MPI)",installLabel:"Install Windows mpi4py",verification:"Checks two local ranks."},
    {width:1440,height:900,route:"checks",title:"System checks",link:"Checks",
      id:"wandb",name:"Weights & Biases",installLabel:"Install Windows W&B",verification:"Checks a local offline run."},
  ];
  for (const {width,height,route,title,link,id,name,installLabel,verification} of cases) {
    const recipe={...catalog.components[0],id,name,installLabel,verification};
    const selected={...findings[0],id,location:"C:/Fixture/owned/"+id+"/payload"};
    const page=await newPage({viewport:{width,height},reducedMotion:"reduce"},{
      platform:"windows",smoke:false,native:{schema:1,components:[recipe]},nativeFindings:[selected]
    });
    try {
      await page.goto(origin+"/#"+route);
      const main=page.getByRole("main",{name:title,exact:true});
      const checkScope=main.locator(route==="components"?"#library-native-action":"#native-checks-content");
      const notice=main.locator(route==="components"?"#library-native-context":"#native-checks-content");
      const check=checkScope.getByRole("button",{name:"Check this PC",exact:true});
      const nativeCalls=()=>page.evaluate(()=>window.fixtureCalls
        .filter(([command])=>command.startsWith("windows_native_"))
        .map(([command,args])=>args===undefined?[command]:[command,args]));
      const openVerify=async()=>{
        let scope=main;
        if (route==="components") {
          const row=main.getByRole("list",{name:"Components",exact:true}).getByRole("button",{name,exact:true});
          await row.press("Enter");
          scope=main.getByRole("region",{name,exact:true});
          const heading=scope.getByRole("heading",{name,exact:true});
          await heading.waitFor();
          assert.equal(await heading.evaluate(node=>node===document.activeElement),true);
        }
        const verify=scope.getByRole("button",{name:"Verify "+name,exact:true});
        await verify.waitFor();
        assert.equal(await verify.isEnabled(),true);
        return verify;
      };
      await main.getByRole("heading",{name:title,exact:true,level:1}).waitFor();
      await check.press("Enter");
      await notice.getByText("Native discovery complete",{exact:true}).waitFor();
      const old=await openVerify();
      const discover=[["windows_native_discover"]];
      assert.deepEqual(await nativeCalls(),discover);
      await old.evaluate(button=>{
        document.addEventListener("click",event=>{
          if (!button.contains(event.target)) return;
          window.departingDirectNativeVerify={trusted:event.isTrusted,source:location.hash,
            owned:document.getElementById("view").contains(button)};
          location.hash="#preferences";
        },{capture:true,once:true});
      });
      await old.press("Enter");
      const preferences=page.getByRole("main",{name:"Preferences",exact:true});
      await preferences.getByRole("heading",{name:"Preferences",exact:true,level:1}).waitFor();
      assert.deepEqual(await page.evaluate(()=>window.departingDirectNativeVerify),
        {trusted:true,source:"#"+route,owned:true});
      assert.equal(await preferences.evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await nativeCalls(),discover,"The old control cannot dispatch a native Verify after route departure.");
      assert.equal(await page.locator("#confirmation").evaluate(node=>node.open),false);

      await page.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name:link,exact:true}).press("Enter");
      await main.getByRole("heading",{name:title,exact:true,level:1}).waitFor();
      assert.equal(await main.evaluate(node=>node===document.activeElement),true);
      const verify=await openVerify();
      assert.deepEqual(await nativeCalls(),discover,"Returning does not replay the previous Verify.");
      await verify.press("Enter");
      await main.getByRole("region",{name:"Last native operation",exact:true}).getByText("Verification passed",{exact:true}).waitFor();
      assert.deepEqual(await nativeCalls(),[...discover,["windows_native_apply",
        {id,operation:"verify",generation:selected.managedGeneration}]]);
      assert.equal(await page.locator("#confirmation").evaluate(node=>node.open),false);
    } finally { await page.close(); }
  }
}

export async function verifyManagedVerificationRediscovery({newPage,origin}) {
  const recipe=catalog.components[0], previous=findings[0];
  const replacement={...previous,managedGeneration:"generation-B9z0V1q2KsA6xp7L",location:"C:/Fixture/RustyStack/Replacement",
    detail:"A different reviewed generation was detected."};
  const page=await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{
    platform:"windows",smoke:false,native:{schema:1,components:[recipe]},nativeFindings:[previous],
    replacementManagedSelection:replacement
  });
  const action=(scope,name)=>scope.getByRole("button",{name,exact:true});
  const calls=()=>page.evaluate(()=>window.fixtureCalls);
  try {
    await page.goto(origin+"/#components");
    await action(page.locator("#library-native-action"),"Check this PC").press("Enter");
    const detail=await inspectComponent(page,recipe.name);
    const verify=action(detail,"Verify "+recipe.name);
    await verify.waitFor();
    await page.evaluate(()=>window.replaceManagedSelectionForFixture());
    await verify.press("Enter");
    const report=page.getByRole("region",{name:"Last native operation",exact:true});
    await report.getByText("Component selection changed",{exact:true}).waitFor();
    await detail.getByText("Check this PC before taking another action",{exact:true}).waitFor();
    for (const control of [verify,action(detail,recipe.installLabel),action(detail,"Deactivate "+recipe.name)]) {
      const count=await control.count();
      assert.ok(count===0 || (count===1 && await control.isDisabled()),"A known-stale selection cannot grant an action.");
    }
    assert.equal(await detail.getByText(previous.location,{exact:true}).count(),0,"The old location no longer describes this component.");
    const initialRequest=["windows_native_apply",{id:recipe.id,operation:"verify",generation:previous.managedGeneration}];
    const afterRefusal=(await calls()).filter(([name])=>name.startsWith("windows_native_"));
    assert.deepEqual(afterRefusal.map(([name])=>name),["windows_native_discover","windows_native_apply"],
      "A stale reply does not trigger another check or operation.");
    assert.deepEqual(afterRefusal[1],initialRequest);
    assert.equal(await page.locator("#announcement").textContent(),
      "Component selection changed. Check this PC before taking another action.");
    assert.equal(await report.getByRole("alert").count(),0,"The shared announcement is not duplicated by the report.");
    await action(report,"Check this PC before retrying").press("Enter");
    await detail.getByText(replacement.detail,{exact:true}).waitFor();
    await verify.press("Enter");
    await report.getByText("Verification passed",{exact:true}).waitFor();
    assert.deepEqual((await calls()).filter(([name])=>name==="windows_native_apply"),[initialRequest,
      ["windows_native_apply",{id:recipe.id,operation:"verify",generation:replacement.managedGeneration}]]);
  } finally {await page.close();}
  await verifyDepartingDirectNativeVerification({newPage,origin});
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
    const stage=await inspectComponent(page,graphicsRecipe.name);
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
      generation,selectionRevision:"initial",kind:"residual",backend:"warp",settings:{strength:0.6375,limit:0.82,fade:0.09},
    }]]);
  } finally { await page.close(); }
}

// Same payload and generation, different installed selection after an
// unobserved restore. The injected bridge is inert even on its positive path.
export async function verifyGraphicsSelectionOccurrence({newPage,origin}) {
  const next="8".repeat(32), location="C:/Fixture/selected-result.pfm";
  const page=await newPage({viewport:{width:600,height:560},reducedMotion:"reduce"},{
    platform:"windows",native:{schema:1,components:[graphicsRecipe]},nativeFindings:[graphicsFinding],
    rotatedGraphicsSelection:next,graphicsRecoveryAfterRefusal:true,nativeImageResults:[
      {ok:true,summary:"Inert fixture, stale outcome.",location,selectionRevision:"initial"},
      {ok:true,summary:"Inert fixture, matching outcome.",location}
    ]
  });
  const calls=()=>page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_image"));
  try {
    await page.goto(origin+"/#components");
    const card=await inspectComponent(page,graphicsRecipe.name);
    const scan=page.getByRole("button",{name:"Check this PC",exact:true});
    const verify=card.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true});
    const use=card.getByRole("button",{name:"Use native graphics stage",exact:true});
    const dialog=page.getByRole("dialog",{name:"Use native graphics stage",exact:true});
    const apply=dialog.getByRole("button",{name:"Choose PFM files",exact:true});
    const result=page.getByRole("region",{name:"Last native operation",exact:true});
    await scan.press("Enter");
    await verify.press("Enter");
    await use.press("Enter");
    await page.evaluate(()=>window.restoreSameGraphicsInFixture());
    await apply.press("Enter");
    await result.getByText("No result was published. Check this PC, then verify a backend for the current installation.",{exact:true}).waitFor();
    assert.equal(await use.count(),0,"A typed selection refusal retires the stale WARP proof immediately.");
    assert.equal(await result.getByText(location,{exact:true}).count(),0);
    await scan.press("Enter");
    await card.getByRole("button",{name:"Review selection recovery",exact:true}).press("Enter");
    const recovery=page.getByRole("dialog",{name:"Review Windows selection recovery",exact:true});
    await recovery.getByRole("button",{name:"Restore selection",exact:true}).press("Enter");
    await page.waitForFunction(()=>typeof window.finishNativeApply==="function");
    await page.evaluate(()=>window.finishNativeApply());
    await result.getByText("Selection restored",{exact:true}).waitFor();
    assert.equal(await use.count(),0,"Restoring the occurrence is not a Verify receipt.");
    assert.equal(await card.getByText("Check this PC before verifying the graphics selection",{exact:true}).count(),0);
    await verify.press("Enter");
    await use.press("Enter");
    await apply.press("Enter");
    await result.getByText(/runtime did not confirm the reviewed graphics selection/).waitFor();
    assert.equal(await result.getByText(location,{exact:true}).count(),0,"Wrong occurrence cannot claim an output.");
    assert.equal(await use.count(),0,"A mismatched success does not leave the old verification actionable.");
    await scan.press("Enter");
    await card.getByText("Detected",{exact:true}).waitFor();
    await verify.press("Enter");
    await use.press("Enter");
    await apply.press("Enter");
    await result.getByText(location,{exact:true}).waitFor();
    const image = selectionRevision => ["windows_native_image",{
      generation,selectionRevision,kind:"mix",backend:"warp",settings:{detail:0.65,colour:0.25},
    }];
    assert.deepEqual(await calls(),[image("initial"),image(next),image(next)]);
  } finally {await page.close();}
}

export async function verifyGraphicsVerificationOccurrence({newPage,origin}) {
  const next="8".repeat(32);
  const native={schema:1,components:[graphicsRecipe]};
  const cases=[{selectionRevision:undefined},{selectionRevision:"A".repeat(32)},{}];
  for (const overrides of cases) {
    const malformed=Object.hasOwn(overrides,"selectionRevision");
    const page=await newPage({viewport:{width:1000,height:700}},{
      platform:"windows",native,nativeFindings:[{...graphicsFinding,...overrides}],
      rotatedGraphicsSelection:next,smoke:false,
    });
    try {
      await page.goto(origin+"/#components");
      const scan=page.locator("#library-native-action").getByRole("button",{name:"Check this PC",exact:true});
      await scan.press("Enter");
      const card=await inspectComponent(page,graphicsRecipe.name);
      const verify=card.getByRole("button",{name:"Verify "+graphicsRecipe.name,exact:true});
      const use=card.getByRole("button",{name:"Use native graphics stage",exact:true});
      const nativeCalls=()=>page.evaluate(()=>window.fixtureCalls.filter(([command])=>command.startsWith("windows_native_")));
      if (malformed) {
        await page.locator("#library-native-context").getByText("Native discovery failed",{exact:true}).waitFor();
        assert.equal(await verify.isDisabled(),true);
        assert.equal(await use.count(),0);
        assert.deepEqual((await nativeCalls()).map(([command])=>command),["windows_native_discover"]);
        continue;
      }
      await verify.press("Enter");
      await card.getByText("WARP (software) verified",{exact:true}).waitFor();
      await page.evaluate(()=>window.restoreSameGraphicsInFixture());
      await card.getByRole("button",{name:"Verify Direct3D GPU",exact:true}).press("Enter");
      await page.getByRole("region",{name:"Last native operation",exact:true})
        .getByText("No result was published. Check this PC, then verify a backend for the current installation.",{exact:true}).waitFor();
      assert.equal(await use.count(),0,"A stale Verify must revoke the old WARP action too.");
      assert.equal(await card.getByText("WARP (software) verified",{exact:true}).count(),0);
      assert.equal(await verify.isDisabled(),true);
      await scan.press("Enter");
      await card.getByText("Detected",{exact:true}).waitFor();
      assert.equal(await use.count(),0,"Discovery alone is not a fresh Verify.");
      await verify.press("Enter");
      await card.getByText("WARP (software) verified",{exact:true}).waitFor();
      assert.equal(await use.isEnabled(),true);
      const requests=await nativeCalls();
      assert.deepEqual(requests.map(([command])=>command),[
        "windows_native_discover","windows_native_apply","windows_native_apply","windows_native_discover","windows_native_apply",
      ]);
      assert.deepEqual(requests.filter(([command])=>command==="windows_native_apply"),[
        ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"warp")],
        ["windows_native_apply",graphicsVerifyRequest(graphicsFinding,"hardware")],
        ["windows_native_apply",graphicsVerifyRequest({...graphicsFinding,selectionRevision:next},"warp")],
      ]);
    } finally {await page.close();}
  }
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
    const stage=await inspectComponent(page,qualified.name);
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
    await inspectComponent(ordinary,"Standalone launcher fixture");
    assert.equal(await ordinary.getByText("Source and credits",{exact:true}).count(),0);
    assert.equal(await ordinary.locator("#native-stage-credit-text").count(),0);
    assert.equal(await ordinary.locator("body").textContent().then(text=>text.includes(leak)),false);
  } finally { await ordinary.close(); }
}
