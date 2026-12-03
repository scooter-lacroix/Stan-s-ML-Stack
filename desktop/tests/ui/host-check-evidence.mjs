import assert from "node:assert/strict";

// Actual workspace controllers on a disposable Windows/WSL IPC fixture.
export async function verifyHostCheckEvidence({newPage,origin}) {
  const page=await newPage({}, {platform:"windows",native:{schema:1,components:[]}});
  const button=name=>page.getByRole("button",{name,exact:true});
  const go=name=>page.getByRole("navigation").getByRole("link",{name,exact:true}).click();
  const picker=page.locator("#windows-execution-target");
  const quick=page.locator("#operation"), advanced=page.locator("#host-op-result");
  const target={kind:"wsl2",distribution:"Fixture known WSL target"};
  const valid=JSON.stringify({mode:"full",passed:1,failed:0,total:1,all_passed:true,
    items:[{component_id:"rocm",label:"Known result",installed:true}]});
  const raw=" \n"+valid+"\n ";
  const finish=outcome=>page.evaluate(outcome=>window.hostEvidenceFixture.complete(outcome),outcome);
  const staged=command=>page.waitForFunction(command=>window.hostEvidenceFixture.active===command,command);
  async function provesRaw(section,output) {
    await section.getByText("Raw CLI output",{exact:true}).click();
    const raw=section.locator('[data-report-stream="output"] pre');
    await raw.waitFor();
    assert.equal(await raw.textContent(),output,"Leave contradictory CLI text available unchanged.");
  }
  try {
    await page.goto(origin+"/");
    await picker.waitFor();
    await page.evaluate(target=>{
      const core=window.__TAURI__.core,original=core.invoke;
      let resolveJob=null,resolveCancel=null;
      const fixture=window.hostEvidenceFixture={
        active:null, cancelWaiting:false,calls:[],
        complete(result) {
          if(!resolveJob) throw new Error("No owned test job");
          const send=resolveJob; resolveJob=null; fixture.active=null; send({target,...result});
        },
        settleCancellation() {
          if(!resolveCancel) throw new Error("No test cancellation");
          const send=resolveCancel; resolveCancel=null; fixture.cancelWaiting=false; send(false);
        }
      };
      core.invoke=async(command,args)=>{
        fixture.calls.push(command);
        if(command==="probe_runtime") return {target,runtime:{available:true,detail:"Fixture CLI present"},capabilities:{terminal:true,cargo:true}};
        if(command==="cancel_check") {
          if(!resolveJob||resolveCancel) throw new Error("Bad cancellation admission");
          fixture.cancelWaiting=true;
          return new Promise(resolve=>{resolveCancel=resolve;});
        }
        if(command==="run_check"||command==="run_host_check") {
          if(resolveJob||resolveCancel) throw new Error("Check admitted ahead of previous cancellation");
          fixture.active=command;
          return new Promise(resolve=>{resolveJob=resolve;});
        }
        return original(command,args);
      };
    },target);
    await picker.selectOption("wsl2");
    await button("Review WSL connection").click();
    await page.locator("#signal-target").getByText("WSL 2 / "+target.distribution,{exact:true}).waitFor();
    await go("Checks");

    await button("Run installation verification").click();await staged("run_check");
    await finish({ok:false,exitCode:7,output:raw});
    await quick.getByText("Check failed",{exact:true}).waitFor();
    assert.equal(await quick.getByRole("list",{name:"Verified components"}).count(),0);
    await provesRaw(quick,raw);

    await button("Run verification").click();await staged("run_host_check");
    await finish({ok:false,exitCode:7,output:raw});
    await advanced.getByText("Check failed",{exact:true}).waitFor();
    assert.equal(await advanced.getByRole("list",{name:"Verified components"}).count(),0);
    await provesRaw(advanced,raw);

    const benchmark=JSON.stringify({name:"gpu-capability",success:false,execution_time_ms:12,results:{},
      errors:["Fixture has no compatible device."]});
    await button("Run benchmark").click();await staged("run_host_check");
    await finish({ok:false,exitCode:1,output:benchmark});
    await advanced.getByText("Benchmark did not complete",{exact:true}).waitFor();
    await advanced.getByText("Fixture has no compatible device.",{exact:true}).waitFor();
    await button("Run benchmark").click();await staged("run_host_check");
    await finish({ok:false,exitCode:127,output:benchmark});
    await advanced.getByText("Check failed",{exact:true}).waitFor();
    assert.equal(await advanced.getByText("Fixture has no compatible device.",{exact:true}).count(),0);
    await provesRaw(advanced,benchmark);

    for(const from of ["quick","advanced"]) {
      await go("Checks"); // Same route is safe; waits below still gate all actions.
      const originButton=button(from==="quick"?"Run installation verification":"Run verification");
      const originSection=from==="quick"?quick:advanced;
      await originButton.click();await staged(from==="quick"?"run_check":"run_host_check");
      await originSection.getByRole("button",{name:"Cancel check",exact:true}).click();
      await page.waitForFunction(()=>window.hostEvidenceFixture.cancelWaiting===true);
      await finish({ok:true,exitCode:0,output:valid});
      await originSection.getByText("Command finished",{exact:true}).waitFor();
      assert.equal(await button("Run installation verification").isDisabled(),true);
      assert.equal(await button("Run verification").isDisabled(),true);
      assert.equal(await button("Review install plan").isDisabled(),true);
      await go("Workspace");
      await page.locator("#overview-activity-label").getByText("Finishing a cancellation request",{exact:true}).waitFor();
      assert.equal(await picker.isDisabled(),true);
      assert.equal(await button("Check installed components").isDisabled(),true);
      await go("Components");
      await page.getByRole("checkbox",{name:"Select ROCm for review",exact:true}).check();
      assert.equal(await button("Review updates").isDisabled(),true);
      await go("Workspace");
      await picker.waitFor();
      await page.evaluate(()=>window.hostEvidenceFixture.settleCancellation());
      await page.waitForFunction(()=>document.getElementById("windows-execution-target")?.disabled===false);
      assert.equal(await button("Check installed components").isDisabled(),false);
      await go("Checks");
      assert.equal(await button("Run verification").isDisabled(),false);
      assert.equal(await button("Review install plan").isDisabled(),false);
    }
    const calls=await page.evaluate(()=>window.hostEvidenceFixture.calls);
    assert.equal(calls.filter(command=>command==="cancel_check").length,2);
    assert.equal(calls.filter(command=>command==="run_check").length,2);
    assert.equal(calls.filter(command=>command==="run_host_check").length,4);
    assert.equal(calls.filter(command=>["preview_host_action","open_host_terminal"].includes(command)).length,0);
  } finally {await page.close();}
}
