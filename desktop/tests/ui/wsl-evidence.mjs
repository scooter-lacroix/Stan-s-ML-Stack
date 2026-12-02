import assert from "node:assert/strict";

// Exercise the actual product state machines; the native WSL dispatcher is substituted.
export async function verifyWslEvidence({newPage,origin}) {
  const page=await newPage({}, {platform:"windows",deferTerminalReceipt:true,native:{schema:1,components:[]}});
  const A="Research A",B="Studio β",stamp=page.locator("#signal-target");
  const button=name=>page.getByRole("button",{name,exact:true});
  const set=values=>page.evaluate(v=>Object.assign(window.wslEvidence,v),values);
  const seen=name=>page.getByRole("list",{name:"Observed tool states"}).getByText(name+" tool",{exact:true}).waitFor();
  const status=value=>page.locator("#overview-inventory-reading").getByText(value,{exact:true}).waitFor();
  const refresh=()=>button("Refresh connection").click();
  const run=()=>button("Check installed components").click();
  const goto=name=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  async function observe(name) {
    await run(); await status("1 detected");
    const list=page.locator("#overview-inventory-items details");
    if (!await list.evaluate(e=>e.open)) await list.locator("summary").click();
    await seen(name);
  }
  try {
    await page.goto(origin+"/");
    const target=page.locator("#windows-execution-target");await target.waitFor();
    await page.evaluate(({A})=>{
      const core=window.__TAURI__.core, original=core.invoke;
      const c=window.wslEvidence={name:A,cli:true,check:"pass",hold:false,deferred:false,calls:[]};
      core.invoke=async(command,args)=>{
        if (command==="preview_host_action") {
          const plan=await original(command,args);
          if(c.manual) return {...plan,disposition:"manualOnly",commands:["rusty-stack install --global"],target:null};
          return {...plan,target:{kind:"wsl2",distribution:c.name}};
        }
        if (!["probe_runtime","run_check","run_host_check"].includes(command)) return original(command,args);
        const name=c.name,target=name?{kind:"wsl2",distribution:name}:null;
        const record={command,name};c.calls.push(record);
        if (command==="probe_runtime") {
          const available=c.cli;
          if(c.hold){c.hold=false;await new Promise(resolve=>{c.finishProbe=resolve;});}
          return {target,runtime:{available,detail:available?"Fixture CLI present":"Fixture CLI missing"},capabilities:{terminal:available,cargo:available}};
        }
        const effect=c.check;
        if (c.deferred) {c.deferred=false;await new Promise(resolve=>{c.finishCheck=resolve;});}
        if (effect==="reject") throw {kind:"host",message:"Fixture host could not start the CLI.",target};
        if (effect==="fail") return {ok:false,exitCode:127,output:"",diagnostics:"Missing fixture tool",target};
        const mode=args.request?.mode==="enhanced"?"enhanced":"full";
        return {target,ok:true,exitCode:0,output:JSON.stringify({mode,passed:1,failed:0,total:1,all_passed:true,
          items:[{component_id:"fixture-tool",label:name+" tool",installed:true}]})};
      };
    },{A});
    await target.selectOption("wsl2");await stamp.getByText("WSL 2 / "+A,{exact:true}).waitFor();
    await observe(A);
    // Same concrete host failed: its last complete inventory is still identified as such.
    await set({check:"reject"});await run();await page.locator("#overview-activity-detail").getByText(/did not pass/).waitFor();
    await seen(A);
    // No refresh: the new check itself discovers B. A must not survive the missing CLI or its raw view.
    await set({name:B,cli:false,check:"fail"});await run();await stamp.getByText("WSL 2 / "+B,{exact:true}).waitFor();
    await status("Not checked yet");assert.equal(await page.getByRole("meter").count(),0);
    await refresh();await page.locator("#overview-runtime-state").getByText("CLI not detected",{exact:true}).waitFor();
    assert.ok(await button("Check installed components").isDisabled());
    await set({cli:true,check:"pass"});await refresh();await observe(B);
    // A quick result started on B must not reappear after a fresh unresolved probe.
    await set({deferred:true});await run();await page.waitForFunction(()=>!!window.wslEvidence.finishCheck);
    await set({name:null,cli:false,hold:true});await refresh();await status("Checking execution target…");
    assert.equal(await page.getByRole("meter").count(),0);
    await page.evaluate(()=>{const c=window.wslEvidence;c.finishProbe();delete c.finishProbe;});
    await status("Not checked yet");
    await page.evaluate(()=>{const c=window.wslEvidence;c.finishCheck();delete c.finishCheck;});
    await page.waitForFunction(()=>document.querySelector("#overview-cancel-check").hidden);
    assert.equal(await page.getByRole("meter").count(),0);
    // The advanced route has its own state machine. An old A result is still stale after A → B → A.
    await set({name:A,cli:true});await refresh();await observe(A);
    await goto("Checks");await set({deferred:true});await button("Run verification").click();
    await page.waitForFunction(()=>!!window.wslEvidence.finishCheck);
    await goto("Workspace");await set({name:B,cli:false});await refresh();
    await stamp.getByText("WSL 2 / "+B,{exact:true}).waitFor();await status("Not checked yet");
    await set({name:A,cli:true});await refresh();await stamp.getByText("WSL 2 / "+A,{exact:true}).waitFor();
    await page.evaluate(()=>{const c=window.wslEvidence;c.finishCheck();delete c.finishCheck;});
    await button("Check installed components").waitFor();await page.waitForFunction(()=>!document.querySelector('.signal-console [data-check="verify"]').disabled);
    await status("Not checked yet");await goto("Checks");
    assert.ok(await page.locator("#host-op-result").isHidden(),"Late advanced A report must not return under the later generation of A.");
    await button("Run verification").click();await page.locator("#host-op-result").getByText(A+" tool",{exact:true}).waitFor();
    await goto("Workspace");await status("1 detected");
    // An externally changed B seen at review cannot use cached A capabilities or authorize A's terminal.
    await set({name:B});await goto("Checks");await button("Review install plan").click();
    await page.getByRole("dialog").getByText(/default WSL distribution changed to Studio β/).waitFor();
    assert.ok(await page.locator('[data-host-op="launch"]').isHidden());await page.keyboard.press("Escape");
    await goto("Workspace");await stamp.getByText("WSL 2 / "+B,{exact:true}).waitFor();await status("Not checked yet");
    await refresh();await goto("Checks");await set({manual:true});await button("Review install plan").click();
    await page.getByRole("dialog").getByText(/Manual WSL guidance. Select and verify the distribution yourself/).waitFor();
    await page.keyboard.press("Escape");await set({manual:false});
    await button("Review install plan").click();await page.locator('[data-host-op="launch"]').click();
    await goto("Workspace");await set({name:A});await refresh();await stamp.getByText("WSL 2 / "+A,{exact:true}).waitFor();
    await set({name:B});await refresh();await stamp.getByText("WSL 2 / "+B,{exact:true}).waitFor();
    await page.evaluate(()=>window.finishTerminalReceipt("Earlier advanced B receipt."));await goto("Checks");
    assert.equal(await page.getByText("Earlier advanced B receipt.").count(),0);
    // Guided-setup shortcuts use a separate review/receipt implementation; apply the same epoch rule.
    await goto("Guided setup");await button("Continue").click();await set({name:A});await button("Set up the CLI").click();
    await page.getByRole("dialog").getByText(/default WSL distribution changed to Research A/).waitFor();
    assert.ok(await page.locator('[data-dialog="launch"]').isHidden());await page.keyboard.press("Escape");
    await goto("Workspace");await refresh();await stamp.getByText("WSL 2 / "+A,{exact:true}).waitFor();
    await goto("Guided setup");await button("Set up the CLI").click();await button("Open terminal").click();
    await goto("Workspace");await set({name:B});await refresh();await stamp.getByText("WSL 2 / "+B,{exact:true}).waitFor();
    await set({name:A});await refresh();await stamp.getByText("WSL 2 / "+A,{exact:true}).waitFor();
    await page.evaluate(()=>window.finishTerminalReceipt("Earlier shortcut A receipt."));
    assert.equal(await page.getByText("Earlier shortcut A receipt.").count(),0);
    const calls=await page.evaluate(()=>window.wslEvidence.calls);
    assert.deepEqual(calls.filter(x=>x.command==="run_host_check").map(x=>x.name),[A,A]);
    assert.deepEqual(calls.filter(x=>x.command==="run_check").map(x=>x.name),[A,A,B,B,B,A]);
  } finally {await page.close();}
}
