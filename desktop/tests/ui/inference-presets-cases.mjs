import assert from "node:assert/strict";

export async function testSavedPresets({test,open,choose,role,text,model,calls,layout,snap,origin,selectedID,verifiedName}) {
  await test("saved-presets-across-fresh-contexts",{route:"services",width:600,height:660,presetFixture:true},async ({page})=>{
    const key="rusty-stack.inference-presets.v1";
    await text(page,"Files found, not checked").waitFor();
    assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
    await role(page,"Next model page").press("Enter");
    await model(page).locator("option").filter({hasText:verifiedName}).waitFor({state:"attached"});
    await model(page).press("End");
    await text(page,"Advanced service settings").press("Enter");
    await role(page,"Context size","spinbutton").fill("2048");
    await role(page,"Review service launch").press("Enter");
    const review=page.getByRole("dialog");
    await text(review,"CPU threads (applied profile)").waitFor();
    await text(review,"Save these launch choices as a preset").press("Enter");
    await role(review,"Preset name","textbox").fill("Quiet context");
    assert.equal(await page.evaluate(key=>localStorage.getItem(key),key),null,"Opening and filling Save do not persist anything");
    await role(review,"Save preset").press("Enter");
    await text(review,"Saved “Quiet context” on this device. Nothing was started.").waitFor();
    const data=await page.evaluate(key=>JSON.parse(localStorage.getItem(key)),key);
    assert.deepEqual(data.presets[0].settings,{contextSize:2048});
    assert.deepEqual(data.presets[0].model,{repo:verifiedName,revision:"4".repeat(40),variantId:"variant-"+selectedID.slice(5)});
    assert.equal((await calls(page,"inference_runtime_verify")).length,1);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    const savedState=await page.context().storageState();

    const save=role(review,"Save preset"),name=role(review,"Preset name","textbox");
    const saveStatus=review.locator("#inference-preset-save-status");
    await name.fill("quiet CONTEXT");
    await save.press("Enter");
    await saveStatus.filter({hasText:"That preset name is already used. Choose a different name."}).waitFor();
    assert.equal(await save.evaluate(node=>node===document.activeElement),true);
    assert.equal(await name.inputValue(),"quiet CONTEXT");
    assert.equal((await calls(page,"inference_runtime_verify")).length,1,"A known duplicate cannot run a second file check.");
    await page.evaluate(key=>localStorage.setItem(key,"corrupt fixture preferences"),key);
    await name.fill("Another name");
    await save.press("Enter");
    await saveStatus.filter({hasText:"Saved presets could not be read. The existing data was not overwritten."}).waitFor();
    assert.equal(await page.evaluate(key=>localStorage.getItem(key),key),"corrupt fixture preferences");
    const recheck=role(review,"Recheck preset storage");
    await recheck.press("Enter");
    assert.equal(await recheck.evaluate(node=>node===document.activeElement),true);
    assert.equal(await save.isDisabled(),true);
    await page.evaluate(({key,data})=>localStorage.setItem(key,JSON.stringify(data)),{key,data});
    await recheck.press("Enter");
    await saveStatus.filter({hasText:"Preset storage is available. Choose Save preset to continue."}).waitFor();
    await recheck.press("Enter");
    assert.equal(await recheck.evaluate(node=>node===document.activeElement),true);
    assert.equal(await save.isEnabled(),true);
    assert.equal(await name.inputValue(),"Another name");
    assert.deepEqual(await page.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),data);
    assert.equal((await calls(page,"inference_runtime_verify")).length,1,"Storage recovery must not start a file check or save.");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);

    const nextContext=await open({route:"services",width:300,height:520,forced:"active",dpr:2,presetFixture:true,storageState:savedState});
    let removedState;
    try {
      const fresh=nextContext.page;
      await text(fresh,"Saved launch presets").press("Enter");
      await text(fresh,"1 of 12 presets saved on this device.").waitFor();
      assert.deepEqual(await calls(fresh,"inference_preset_model_lookup"),[]);
      assert.deepEqual(await calls(fresh,"inference_runtime_verify"),[]);
      const picker=role(fresh,"Saved preset","combobox");
      await picker.press("End");
      await role(fresh,"Load preset").press("Enter");
      await fresh.getByText(/Loaded “Quiet context” into the form/).waitFor();
      assert.equal(await model(fresh).inputValue(),selectedID);
      assert.equal((await calls(fresh,"inference_runtime_verify")).length,1);
      assert.equal(await text(fresh,"Verified on this target").count(),0,"An explicit receipt never rewrites passive inventory");

      assert.equal(await fresh.locator("#inference-tune-contextSize").inputValue(),"2048");
      assert.deepEqual(await calls(fresh,"inference_preset_model_lookup"),[["inference_preset_model_lookup",{request:data.presets[0].model}]]);
      for(const action of ["inference_service_review","inference_service_start","model_download","inference_tuning_profile_apply"])
        assert.deepEqual(await calls(fresh,action),[]);
      const format=role(fresh,"Conversation format","combobox");
      await text(fresh,"Advanced prompt format").press("Enter");
      await format.press("End");
      assert.equal(await format.inputValue(),"llama3");
      await choose(fresh,"playground");
      await role(fresh,"Playground","heading").waitFor();
      await choose(fresh,"services");
      await text(fresh,"Advanced prompt format").waitFor();
      assert.notEqual(await fresh.locator("#inference-prompt-format-details").getAttribute("open"),null);
      assert.equal(await format.inputValue(),"llama3","Do not turn a retained same-form manual choice into automatic.");
      assert.equal(await model(fresh).inputValue(),selectedID);
      assert.equal(await fresh.locator("#inference-tune-contextSize").inputValue(),"2048");

      // Cancel requested is not a completed native verification; inventory can
      // temporarily have no usable runtime after a same-target route return.
      await fresh.evaluate(()=>{
        window.inferenceQa.holdPresetCheck=true;window.inferenceQa.reportBusyRuntime=true;
      });
      await role(fresh,"Verify runtime files").press("Enter");
      await fresh.waitForFunction(()=>!!window.inferenceQa.presetFilePending);
      const checkingId=await fresh.evaluate(()=>{
        const work=window.inferenceQa.presetFilePending;work.sendId();return work.id;
      });
      await choose(fresh,"playground");
      await role(fresh,"Playground","heading").waitFor();
      await fresh.waitForFunction(id=>window.inferenceQa.calls.some(([name,args])=>
        name==="inference_runtime_cancel"&&args.id===id),checkingId);
      await choose(fresh,"services");
      await text(fresh,"Rusty Llama files are already being checked. Try again when that check finishes.").waitFor();
      assert.equal(await fresh.locator("#inference-prompt-format").inputValue(),"");
      assert.equal(await role(fresh,"Review service launch").isDisabled(),true);
      assert.deepEqual(await calls(fresh,"inference_service_review"),[]);
      await fresh.evaluate(()=>{
        window.inferenceQa.holdPresetCheck=false;window.inferenceQa.presetFilePending.finish();
      });
      await role(fresh,"Refresh inventory").press("Enter");
      await text(fresh,"Files found, not checked").waitFor();
      assert.equal(await format.inputValue(),"llama3","A temporary file check cannot erase the exact manual format.");
      assert.equal(await model(fresh).inputValue(),selectedID);
      await role(fresh,"Review service launch").press("Enter");
      const manualReview=fresh.getByRole("dialog");
      await text(manualReview,"Llama 3 · manually selected; compatibility is not proved").waitFor();
      const acknowledge=manualReview.getByRole("checkbox",{name:/checked the publisher/});
      const start=role(manualReview,"Start local service");
      assert.equal(await acknowledge.isChecked(),false);
      assert.equal(await start.isDisabled(),true);
      const [checked]=await calls(fresh,"inference_service_review");
      assert.deepEqual(checked[1].request.promptFormat,{kind:"explicitBuiltIn",format:"llama3",acknowledged:false});
      await acknowledge.check();
      assert.equal(await start.isEnabled(),true);
      await fresh.keyboard.press("Escape");
      await role(fresh,"Review service launch").press("Enter");
      await text(manualReview,"Llama 3 · manually selected; compatibility is not proved").waitFor();
      assert.equal(await acknowledge.isChecked(),false,"A reopened review requires its own acknowledgement.");
      assert.equal(await start.isDisabled(),true);
      await fresh.keyboard.press("Escape");
      assert.deepEqual(await calls(fresh,"inference_service_start"),[]);

      await format.press("Home");
      assert.equal(await format.inputValue(),"");
      await choose(fresh,"playground");
      await role(fresh,"Playground","heading").waitFor();
      await choose(fresh,"services");
      await text(fresh,"Advanced prompt format").waitFor();
      assert.equal(await fresh.locator("#inference-prompt-format-details").getAttribute("open"),null);
      await text(fresh,"Advanced prompt format").press("Enter");
      assert.equal(await format.inputValue(),"","A deliberate return to automatic must remain automatic.");
      await format.press("End");
      assert.equal(await format.inputValue(),"llama3");

      // Reloading even the same preset does not give it a prompt format field.
      const presets=fresh.locator("#inference-presets");
      if (await presets.getAttribute("open")===null)
        await text(fresh,"Saved launch presets").press("Enter");
      await picker.press("End");
      await role(fresh,"Load preset").press("Enter");
      await role(fresh,"Load preset").waitFor();
      assert.equal(await format.inputValue(),"");
      assert.deepEqual(await fresh.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),data);
      await role(fresh,"Review preset deletion").press("Enter");
      assert.equal(await role(fresh,"Keep preset").evaluate(el=>el===document.activeElement),true);
      await role(fresh,"Keep preset").press("Enter");
      assert.deepEqual(await fresh.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),data);
      await role(fresh,"Review preset deletion").press("Enter");
      await layout(fresh,"300 CSS forced saved-preset delete review");
      await snap(fresh,"preset-delete-300");
      await role(fresh,"Delete preset").press("Enter");
      await text(fresh,"0 of 12 presets saved on this device.").waitFor();
      removedState=await fresh.context().storageState();
      assert.deepEqual(nextContext.errors,[]);
      assert.deepEqual(nextContext.external,[]);
    } finally {await nextContext.page.close();}

    for(const [route,width] of [["overview",600],["services",1440]]) {
      const blocked=await open({route,width,height:620,presetFixture:true,storageState:savedState});
      const target=blocked.page, contextSize=role(target,"Context size","spinbutton");
      const load=role(target,"Load preset"),refresh=role(target,"Refresh inventory");
      const presetPicker=role(target,"Saved preset","combobox"),deleteReview=role(target,"Review preset deletion");
      const notice=target.locator("#inference-preset-inventory-notice");
      let previousModel="";
      try {
        if(route==="services") {
          await text(target,"Files found, not checked").waitFor();
          await model(target).locator("option").nth(1).waitFor({state:"attached"});
          await model(target).press("Home");
          await model(target).press("ArrowDown");
          previousModel=await model(target).inputValue();
          assert.match(previousModel,/^gguf-[a-f0-9]{64}$/);
          assert.notEqual(previousModel,selectedID);
        }
        await target.evaluate(()=>{window.inferenceQa.failServiceModelCollection=true;});
        if(route==="overview")await choose(target,"services");
        else await refresh.press("Enter");
        await notice.waitFor({state:"attached"});
        await text(target,"Files found, not checked").waitFor();
        await text(target,"Advanced service settings").press("Enter");
        await contextSize.fill("8192");
        await text(target,"Saved launch presets").press("Enter");
        await presetPicker.press("End");
        await notice.waitFor({state:"visible"});
        assert.equal(await presetPicker.evaluate(node=>node===document.activeElement),true);
        await target.keyboard.press("Tab");
        assert.equal(await deleteReview.evaluate(node=>node===document.activeElement),true,
          "Keyboard skips the unavailable Load without disabling independent preset deletion.");
        assert.equal(await notice.getAttribute("role"),"status");
        assert.match(await notice.textContent(),/Refresh inventory, then choose Load preset again/);
        assert.equal(await load.isDisabled(),true);
        assert.equal(await role(target,"Review service launch").isDisabled(),true);
        assert.equal(await deleteReview.isEnabled(),true);
        for(const name of ["inference_runtime_verify","inference_preset_model_lookup","inference_service_review","inference_service_start"])
          assert.deepEqual(await calls(target,name),[]);
        await target.evaluate(()=>{
          window.inferenceQa.failServiceModelCollection=false;
          window.inferenceQa.holdServiceModelPage=true;
        });
        await refresh.press("Enter");
        await target.waitForFunction(()=>typeof window.inferenceQa.finishServiceModelPage==="function");
        await notice.waitFor({state:"hidden"});
        assert.equal(await load.isDisabled(),true,"Pending inventory is not yet an eligible preset Load.");
        assert.deepEqual(await calls(target,"inference_runtime_verify"),[]);
        assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[]);
        await target.evaluate(()=>window.inferenceQa.finishServiceModelPage("healthy"));
        await model(target).locator("option").nth(1).waitFor({state:"attached"});
        assert.equal(await model(target).inputValue(),previousModel);
        assert.equal(await contextSize.inputValue(),"8192");
        assert.deepEqual(await calls(target,"inference_runtime_verify"),[]);
        assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[]);
        await target.waitForFunction(()=>document.getElementById("inference-preset-load")?.disabled===false);
        await load.press("Enter");
        await text(target,"Loaded “Quiet context” into the form. Choose a prompt format and review before starting.").waitFor();
        assert.equal(await load.evaluate(node=>node===document.activeElement),true,"A completed Load does not steal its origin's focus.");
        assert.equal(await model(target).inputValue(),selectedID);
        assert.equal(await contextSize.inputValue(),"2048");
        assert.equal((await calls(target,"inference_runtime_verify")).length,1);
        assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[["inference_preset_model_lookup",{request:data.presets[0].model}]]);
        for(const name of ["inference_service_review","inference_service_start","model_download"])
          assert.deepEqual(await calls(target,name),[]);
        assert.deepEqual(await target.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),data);
        assert.deepEqual(blocked.errors,[]);
        assert.deepEqual(blocked.external,[]);
      } finally {await target.close();}
    }

    for(const [phase,width] of [["runtime",600],["lookup",1440]]) {
      const pending=await open({route:"services",width,height:620,presetFixture:true,storageState:savedState});
      const target=pending.page, contextSize=role(target,"Context size","spinbutton");
      const load=role(target,"Load preset");
      const format=role(target,"Conversation format","combobox");
      const prepare=async()=>{
        await text(target,"Saved launch presets").press("Enter");
        await role(target,"Saved preset","combobox").press("End");
        await target.waitForFunction(()=>document.getElementById("inference-preset-load")?.disabled===false);
      };
      try {
        await text(target,"Files found, not checked").waitFor();
        await model(target).locator("option").nth(1).waitFor({state:"attached"});
        await model(target).press("End");
        const previousModel=await model(target).inputValue();
        assert.match(previousModel,/^gguf-[a-f0-9]{64}$/);
        assert.notEqual(previousModel,selectedID);
        await text(target,"Advanced service settings").press("Enter");
        await contextSize.fill("8192");
        await text(target,"Advanced prompt format").press("Enter");
        await format.press("End");
        assert.equal(await format.inputValue(),"llama3");
        await prepare();
        await target.evaluate(phase=>{
          const api=window.inferenceQa;
          if(phase==="runtime"){api.holdPresetCheck=true;return;}
          // Hold only the already validated typed fixture reply for this exact lookup.
          const core=window.__TAURI__.core, invoke=core.invoke;
          core.invoke=(name,args)=>{
            const response=invoke(name,args);
            if(name!=="inference_preset_model_lookup")return response;
            core.invoke=invoke;
            return response.then(result=>new Promise(resolve=>{
              api.finishPresetLookup=()=>{api.finishPresetLookup=null;resolve(result);};
            }));
          };
        },phase);
        await load.press("Enter");
        await target.waitForFunction(phase=>phase==="runtime"?
          typeof window.inferenceQa.presetFilePending?.finish==="function":
          typeof window.inferenceQa.finishPresetLookup==="function",phase);
        await target.evaluate(phase=>{
          const api=window.inferenceQa;
          location.hash="#playground";
          if(!document.getElementById("inference-preset-load")||location.hash!=="#playground")
            throw Error("The obsolete Services view must still be mounted before queued hashchange.");
          // Resolve in the same browser task; its reactions can precede hashchange.
          if(phase==="runtime"){api.holdPresetCheck=false;api.presetFilePending.finish();}
          else api.finishPresetLookup();
        },phase);
        await target.locator("#inference-preset-load").waitFor({state:"detached"});
        await role(target,"Local conversation","heading").waitFor();
        await choose(target,"services");
        await text(target,"Files found, not checked").waitFor();
        await model(target).locator("option").nth(1).waitFor({state:"attached"});
        assert.equal(await model(target).inputValue(),previousModel);
        assert.equal(await target.locator("#inference-tune-contextSize").inputValue(),"8192");
        assert.equal(await format.inputValue(),"llama3");
        assert.equal(await text(target,"Loaded “Quiet context” into the form. Choose a prompt format and review before starting.").count(),0);
        assert.equal((await calls(target,"inference_runtime_verify")).length,1);
        const expectedLookup=["inference_preset_model_lookup",{request:data.presets[0].model}];
        assert.deepEqual(await calls(target,"inference_preset_model_lookup"),phase==="runtime"?[]:[expectedLookup]);
        await prepare();
        await load.press("Enter");
        await text(target,"Loaded “Quiet context” into the form. Choose a prompt format and review before starting.").waitFor();
        assert.equal(await model(target).inputValue(),selectedID);
        assert.equal(await target.locator("#inference-tune-contextSize").inputValue(),"2048");
        assert.equal(await format.inputValue(),"");
        assert.equal((await calls(target,"inference_runtime_verify")).length,2);
        assert.deepEqual(await calls(target,"inference_preset_model_lookup"),phase==="runtime"?[expectedLookup]:[expectedLookup,expectedLookup]);
        for(const name of ["inference_service_review","inference_service_start","model_download"])
          assert.deepEqual(await calls(target,name),[]);
        assert.deepEqual(await target.evaluate(key=>JSON.parse(localStorage.getItem(key)),key),data);
        assert.deepEqual(pending.errors,[]);
        assert.deepEqual(pending.external,[]);
      } finally {await target.close();}
    }

    const saving=await open({route:"services",width:600,height:620,presetFixture:true,storageState:savedState});
    try {
      const target=saving.page, dialog=target.locator("#inference-launch-dialog");
      const storage=()=>target.evaluate(key=>JSON.parse(localStorage.getItem(key)),key);
      const openSave=async()=>{
        await target.waitForFunction(()=>document.getElementById("inference-launch-review")?.disabled===false);
        await role(target,"Review service launch").press("Enter");
        await text(dialog,"Save these launch choices as a preset").press("Enter");
        await role(dialog,"Preset name","textbox").fill("New explicit save");
      };
      await model(target).locator("option").nth(1).waitFor({state:"attached"});
      await model(target).press("End");
      assert.match(await model(target).inputValue(),/^gguf-[a-f0-9]{64}$/);
      await openSave();
      await target.evaluate(()=>{window.inferenceQa.holdPresetCheck=true;});
      await role(dialog,"Save preset").press("Enter");
      await target.waitForFunction(()=>typeof window.inferenceQa.presetFilePending?.finish==="function");
      assert.deepEqual(await storage(),data);
      await target.evaluate(()=>{
        const api=window.inferenceQa, review=document.getElementById("inference-launch-dialog");
        location.hash="#playground";
        if(location.hash!=="#playground"||!review?.isConnected||!review.open)
          throw Error("The old review must still be mounted before hashchange.");
        api.holdPresetCheck=false;
        api.presetFilePending.finish();
      });
      await dialog.waitFor({state:"detached"});
      await role(target,"Local conversation","heading").waitFor();
      await choose(target,"services");
      await model(target).locator("option").nth(1).waitFor({state:"attached"});
      assert.deepEqual(await storage(),data,"A late result from the old review must not publish preset settings.");
      assert.equal((await calls(target,"inference_runtime_verify")).length,1);
      await openSave();
      await role(dialog,"Save preset").press("Enter");
      await text(dialog,"Saved “New explicit save” on this device. Nothing was started.").waitFor();
      const savedAgain=await storage();
      assert.deepEqual(savedAgain.presets.map(item=>item.name),["Quiet context","New explicit save"]);
      assert.deepEqual(savedAgain.presets[0],data.presets[0]);
      assert.equal((await calls(target,"inference_runtime_verify")).length,2);
      assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[]);
      assert.deepEqual(await calls(target,"inference_service_start"),[]);
      assert.deepEqual(saving.errors,[]);
      assert.deepEqual(saving.external,[]);
    } finally {await saving.page.close();}

    const reopened=await open({route:"services",width:600,height:480,presetFixture:true,storageState:removedState});
    try {
      await text(reopened.page,"Saved launch presets").press("Enter");
      await text(reopened.page,"0 of 12 presets saved on this device.").waitFor();
      assert.equal(await role(reopened.page,"Load preset").isDisabled(),true);
      assert.deepEqual(await calls(reopened.page,"inference_preset_model_lookup"),[]);
    } finally {await reopened.page.close();}

    const stale=await open({route:"services",width:600,height:480,presetFixture:true,storageState:savedState});
    try {
      const target=stale.page;
      await text(target,"Saved launch presets").press("Enter");
      await role(target,"Saved preset","combobox").press("End");
      await text(target,"Advanced service settings").press("Enter");
      const draft=role(target,"Context size","spinbutton");
      await draft.fill("1536");
      const load=role(target,"Load preset");
      const lookup="inference_preset_model_lookup";
      const unchangedDraft=async()=>{
        assert.equal(await draft.inputValue(),"1536");
        assert.equal(await draft.isEnabled(),true);
        assert.equal(await load.evaluate(node=>node===document.activeElement),true);
      };
      const status=target.locator("#inference-preset-message");
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeUnavailable=true;});
      await load.press("Enter");
      await status.filter({hasText:/The test runtime files are no longer available/}).waitFor();
      assert.deepEqual(await calls(target,lookup),[]);
      await unchangedDraft();
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeUnavailable=false;window.inferenceQa.presetRuntimeDigest="f".repeat(64);});
      await load.press("Enter");
      await status.filter({hasText:/The exact saved runtime is not verified/}).waitFor();
      assert.deepEqual(await calls(target,lookup),[],"A mismatched pinned runtime cannot trigger a model receipt lookup.");
      await unchangedDraft();
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeDigest=null;window.inferenceQa.presetMissing=true;});
      await load.press("Enter");
      await status.filter({hasText:/The exact saved model revision and variant is not owned/}).waitFor();
      const modelLookup=[[lookup,{request:data.presets[0].model}]];
      assert.deepEqual(await calls(target,lookup),modelLookup,"A matching runtime still requires the exact owned model.");
      await unchangedDraft();
      await target.evaluate(key=>{
        const data=JSON.parse(localStorage.getItem(key));data.presets[0].settings.cpuThreads=8;
        localStorage.setItem(key,JSON.stringify(data));
        window.inferenceQa.presetMissing=false;window.inferenceQa.presetOptionMax=2;
      },key);
      await load.press("Enter");
      await status.filter({hasText:/The saved CPU thread count is not available now/}).waitFor();
      assert.deepEqual(await calls(target,lookup),modelLookup,"A saved count outside the fresh runtime limit cannot trigger a lookup.");
      await unchangedDraft();
      assert.deepEqual(await calls(target,"inference_service_review"),[]);
      assert.deepEqual(await calls(target,"inference_service_start"),[]);
    } finally {await stale.page.close();}

    const canceled=await open({route:"services",width:600,height:480,presetFixture:true,storageState:savedState});
    try {
      const target=canceled.page;
      await text(target,"Saved launch presets").press("Enter");
      await role(target,"Saved preset","combobox").press("End");
      await target.evaluate(()=>{window.inferenceQa.holdPresetCheck=true;});
      await role(target,"Load preset").press("Enter");
      await target.waitForFunction(()=>!!window.inferenceQa.presetFilePending);
      await role(target,"Cancel preset load").press("Enter");
      await text(target,"Preset load canceled. No settings were changed.").waitFor();
      assert.deepEqual(await calls(target,"inference_runtime_cancel"),[],"Cannot cancel before receiving its native ID");
      const id=await target.evaluate(()=>{const work=window.inferenceQa.presetFilePending;work.sendId();return work.id;});
      await target.waitForFunction(id=>window.inferenceQa.calls.some(([name,args])=>name==="inference_runtime_cancel"&&args.id===id),id);
      await target.evaluate(()=>window.inferenceQa.presetFilePending.finish());
      await role(target,"Load preset").waitFor();
      assert.equal(await model(target).inputValue(),"");
      assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[]);
      assert.deepEqual(await calls(target,"inference_service_start"),[]);
    } finally {await canceled.page.close();}

    const corrupted=structuredClone(savedState);
    corrupted.origins.find(item=>item.origin===origin).localStorage.find(item=>item.name===key).value="{saved!";
    const bad=await open({route:"services",width:600,height:480,presetFixture:true,storageState:corrupted});
    try {
      await text(bad.page,"Saved launch presets").press("Enter");
      await bad.page.getByText(/Saved presets could not be read/).waitFor();
      assert.equal(await role(bad.page,"Load preset").isDisabled(),true);
      assert.equal(await bad.page.evaluate(key=>localStorage.getItem(key),key),"{saved!");
      assert.deepEqual(await calls(bad.page,"inference_preset_model_lookup"),[]);
    } finally {await bad.page.close();}
  });

  await test("one-shot-cpu-review-cannot-save-a-preset",
    {route:"services",width:600,height:660,presetFixture:true,cpuLaunchFixture:true},async ({page})=>{
      const key="rusty-stack.inference-presets.v1",storage=()=>page.evaluate(key=>localStorage.getItem(key),key);
      const ordinary=role(page,"Review service launch"),cpu=role(page,"Review CPU-only launch");
      const dialog=role(page,"Review service launch","dialog"),approved=dialog.locator("#inference-review-start:enabled");
      const save=dialog.locator("#inference-preset-save"),gpu=role(page,"GPU layers","spinbutton");
      const context=role(page,"Context size","spinbutton");
      await text(page,"Files found, not checked").waitFor();
      await role(page,"Next model page").press("Enter");
      await model(page).locator("option").filter({hasText:verifiedName}).waitFor({state:"attached"});
      await model(page).press("End");
      await text(page,"Advanced service settings").press("Enter");
      await gpu.fill("8");
      await context.fill("2048");

      // A late normal review must not turn a one-shot CPU review into a
      // persistent preset, even though both use the same reviewed model.
      await page.evaluate(()=>{window.inferenceQa.holdNextServiceReview=true;});
      await ordinary.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishHeldServiceReview==="function");
      await page.keyboard.press("Escape");
      await cpu.press("Enter");
      await approved.waitFor();
      await text(dialog,"CPU only. This Rusty Llama build still needs its ROCm libraries to start.").waitFor();
      assert.equal(await save.isVisible(),false,"A temporary CPU override cannot expose Save preset.");
      await page.evaluate(()=>window.inferenceQa.finishHeldServiceReview());
      assert.equal(await save.isVisible(),false,"A late ordinary review cannot expose Save preset on the current CPU review.");
      assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
      assert.equal(await storage(),null);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      const reviewed=(await calls(page,"inference_service_review")).map(([,args])=>args.request.settings);
      assert.deepEqual(reviewed,[{contextSize:2048,gpuLayers:8},{contextSize:2048,gpuLayers:0}]);
      await page.keyboard.press("Escape");
      assert.equal(await gpu.inputValue(),"8");
      assert.equal(await context.inputValue(),"2048");

      // Explicitly choosing zero in the ordinary form remains persistable.
      await gpu.fill("0");
      await ordinary.press("Enter");
      await approved.waitFor();
      assert.equal(await save.isVisible(),true);
      await text(dialog,"Save these launch choices as a preset").press("Enter");
      await role(dialog,"Preset name","textbox").fill("Explicit CPU");
      await role(dialog,"Save preset").press("Enter");
      await text(dialog,"Saved “Explicit CPU” on this device. Nothing was started.").waitFor();
      const persisted=await storage();
      assert.deepEqual(JSON.parse(persisted).presets[0].settings,{contextSize:2048,gpuLayers:0});
      assert.equal((await calls(page,"inference_runtime_verify")).length,1);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await page.keyboard.press("Escape");

      // Existing local presets do not change eligibility of a one-shot
      // launch. The override still starts only after deliberate confirmation.
      await gpu.fill("8");
      await cpu.press("Enter");
      await approved.waitFor();
      assert.equal(await save.isVisible(),false);
      assert.equal(await storage(),persisted);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await role(dialog,"Start local service").press("Enter");
      await page.waitForFunction(()=>window.inferenceQa.calls.some(([name])=>name==="inference_service_start"));
      const [[,start]]=await calls(page,"inference_service_start");
      assert.deepEqual(start.request.settings,{contextSize:2048,gpuLayers:0});
      assert.equal(start.consent.confirmed,true);
      assert.equal(await storage(),persisted);
      assert.equal((await calls(page,"inference_runtime_verify")).length,1);
      await page.evaluate(()=>window.inferenceQa.resolveLaunch());
      await text(page,"Ready for requests").waitFor();
    });
}
