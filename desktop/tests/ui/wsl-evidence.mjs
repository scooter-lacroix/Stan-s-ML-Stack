import assert from "node:assert/strict";

// Production entrypoint, UI state and scoped receipts; only WSL transport,
// listing and the native Windows approval prompt are deterministic fixtures.
export async function verifyWslEvidence({newPage,origin}) {
  const page=await newPage({}, {platform:"windows",deferTerminalReceipt:true,native:{schema:1,components:[]}});
  const A="Research A",B="Studio β",stamp=page.locator("#signal-target");
  const button=name=>page.getByRole("button",{name,exact:true});
  const set=values=>page.evaluate(v=>Object.assign(window.wslEvidence,v),values);
  const calls=()=>page.evaluate(()=>window.wslEvidence.calls);
  const seen=name=>page.getByRole("list",{name:"Observed tool states"}).getByText(name+" tool",{exact:true}).waitFor();
  const status=value=>page.locator("#overview-inventory-reading").getByText(value,{exact:true}).waitFor();
  const named=name=>stamp.getByText("WSL 2 / "+name,{exact:true}).waitFor();
  const review=()=>button("Review WSL connection").click();
  const refresh=()=>button("Refresh connection").click();
  const run=()=>button("Check installed components").click();
  const goto=name=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  async function observe(name) {
    await run();await status("1 detected");
    const list=page.locator("#overview-inventory-items details");
    if (!await list.evaluate(e=>e.open)) await list.locator("summary").click();
    await seen(name);
  }
  try {
    await page.goto(origin+"/");
    const picker=page.locator("#windows-execution-target");await picker.waitFor();
    await page.evaluate(({A})=>{
      const core=window.__TAURI__.core,original=core.invoke;
      const c=window.wslEvidence={view:23,name:A,approved:null,consent:false,cli:true,check:"pass",deferred:false,calls:[]};
      core.invoke=async(command,args)=>{
        if (["wsl_request_connection","wsl_disconnect","probe_runtime","run_check","run_host_check","preview_host_action","open_host_terminal"].includes(command))
          if (args?.wslView!==c.view) throw Error("The WSL request did not bind the current renderer generation.");
        if(command==="wsl_request_connection") {
          if (c.holdReview) {
            c.holdReview=false;
            await new Promise(resolve=>{c.finishReview=resolve;});
          }
          c.approved=c.consent ? c.name : null;
          if(c.driftOnApproval) {c.name=c.driftOnApproval;c.driftOnApproval=null;}
          c.calls.push({command,approved:c.approved});
          return {view:++c.view,approved:Boolean(c.approved)};
        }
        if(command==="wsl_disconnect") {
          c.calls.push({command});
          if(c.disconnectFails) return null;
          c.approved=null;return ++c.view;
        }
        if (!["probe_runtime","run_check","run_host_check","preview_host_action","open_host_terminal"].includes(command)) return original(command,args);
        const name=c.name,target={kind:"wsl2",distribution:name},dispatched=Boolean(name&&name===c.approved);
        c.calls.push({command,name,dispatched});
        if (!dispatched) {
          const detail="The default WSL distribution changed. No guest command was started. Review a new WSL connection.";
          if(command==="probe_runtime") return {target:null,runtime:{available:false,detail},capabilities:{terminal:false,cargo:false}};
          if (command==="preview_host_action"||command==="open_host_terminal") throw {kind:"wslReview",message:detail};
          throw {kind:"host",message:detail,target:null};
        }
        if (command==="preview_host_action") {
          const plan=await original(command,args);
          return plan.disposition==="manualOnly" ? plan : {...plan,target};
        }
        if (command==="open_host_terminal") return original(command,args);
        if (command==="probe_runtime") return {target,runtime:{available:c.cli,detail:c.cli?"Fixture CLI present":"Fixture CLI missing"},capabilities:{terminal:c.cli,cargo:c.cli}};
        const effect=c.check;
        if (c.deferred) {c.deferred=false;await new Promise(resolve=>{c.finishCheck=resolve;});}
        if (effect==="reject") throw {kind:"host",message:"Fixture host could not start the CLI.",target};
        return {target,ok:true,exitCode:0,output:JSON.stringify({mode:args.request?.mode??"full",passed:1,failed:0,total:1,all_passed:true,
          items:[{component_id:"fixture-tool",label:name+" tool",installed:true}]})};
      };
    },{A});

    await picker.selectOption("wsl2");
    await button("Review WSL connection").waitFor();
    assert.deepEqual(await calls(),[],"Selecting the view must not start or review the guest.");
    await button("Review WSL connection").evaluate(element=>element.click());
    assert.deepEqual(await calls(),[],"An untrusted UI event must not request a desktop prompt.");
    await goto("Checks");
    assert.ok(await button("Review install plan").isDisabled());
    await set({holdReview:true});await review();
    await page.waitForFunction(()=>Boolean(window.wslEvidence.finishReview));
    assert.ok(await button("Review install plan").isDisabled(),"No competing terminal review while native WSL consent is pending.");
    await page.evaluate(()=>{const c=window.wslEvidence;c.finishReview();delete c.finishReview;});
    await page.getByText("The WSL connection was not approved. Nothing was started.",{exact:false}).waitFor();
    assert.deepEqual(await calls(),[{command:"wsl_request_connection",approved:null}]);

    await goto("Workspace");
    await set({consent:true});await review();await named(A);await observe(A);
    await set({check:"reject"});await run();await page.locator("#overview-activity-detail").getByText(/did not pass/).waitFor();
    await seen(A);
    await set({name:B,check:"pass"});
    await run();
    await status("Not checked yet");await button("Review WSL connection").waitFor();
    assert.equal(await page.getByRole("meter").count(),0,"A previous distro must not label the new target.");
    assert.deepEqual((await calls()).filter(x=>x.name===B),[{command:"run_check",name:B,dispatched:false}]);

    await set({consent:false});await review();await page.getByText(/was not approved/).waitFor();
    assert.deepEqual((await calls()).filter(x=>x.name===B&&x.dispatched),[]);
    await set({consent:true,cli:false});await review();await named(B);
    await page.locator("#overview-runtime-state").getByText("CLI not detected",{exact:true}).waitFor();
    assert.ok(await button("Check installed components").isDisabled());
    await set({cli:true});await refresh();await observe(B);

    // An owned result from B completing after a recheck finds drift cannot
    // restore B inventory; A also cannot run without a new OS review.
    await goto("Checks");await set({deferred:true});await button("Run verification").click();
    await page.waitForFunction(()=>!!window.wslEvidence.finishCheck);
    await goto("Workspace");await set({name:A});await refresh();
    await button("Review WSL connection").waitFor();await status("Not checked yet");
    await page.evaluate(()=>{const c=window.wslEvidence;c.finishCheck();delete c.finishCheck;});
    await goto("Checks");
    assert.ok(await page.locator("#host-op-result").isHidden());
    await review();await goto("Workspace");await named(A);
    await observe(A);

    // Install review itself can probe a CLI. Drift must not direct that probe
    // or a terminal handoff into the replacement distribution.
    await goto("Checks");await set({name:B});await button("Review install plan").click();
    await page.getByRole("dialog").getByText(/default WSL distribution changed/).waitFor();
    assert.equal((await calls()).filter(x=>x.command==="open_host_terminal").length,0);
    assert.ok((await calls()).some(x=>x.command==="preview_host_action"&&x.name===B&&!x.dispatched));
    await page.keyboard.press("Escape");
    await goto("Workspace");await button("Review WSL connection").waitFor();

    // A failed first probe after an accepted native review still needs
    // acknowledged revocation. Never present the native view when it fails.
    await set({name:A,driftOnApproval:B});
    await review();await button("Review WSL connection").waitFor();
    await page.waitForFunction(()=>window.wslEvidence.approved===null);
    await set({disconnectFails:true});
    await picker.selectOption("native");
    await page.getByText(/The WSL connection did not close/).waitFor();
    assert.equal(await picker.inputValue(),"wsl2");
    await set({disconnectFails:false});
    await picker.selectOption("native");
    await page.waitForFunction(()=>document.getElementById("windows-execution-target")?.value==="native");
    await picker.selectOption("wsl2");
    await button("Review WSL connection").waitFor();

    // A persisted Windows tab choice never authorizes a connection on reload.
    await page.reload();
    await button("Review WSL connection").waitFor();
    assert.equal(await picker.inputValue(),"wsl2");
    assert.deepEqual(await page.evaluate(()=>window.fixtureCalls.filter(([command])=>
      command==="probe_runtime"||command==="wsl_request_connection")),[]);
  } finally {await page.close();}
}
