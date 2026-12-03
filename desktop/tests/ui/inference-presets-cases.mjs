import assert from "node:assert/strict";

export async function testSavedPresets({test,open,role,text,model,calls,layout,snap,origin,selectedID,verifiedName}) {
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
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeUnavailable=true;});
      await role(target,"Load preset").press("Enter");
      await target.getByText(/The test runtime files are no longer available/).first().waitFor();
      assert.deepEqual(await calls(target,"inference_preset_model_lookup"),[]);
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeUnavailable=false;window.inferenceQa.presetRuntimeDigest="f".repeat(64);});
      await role(target,"Load preset").press("Enter");
      await target.getByText(/The exact saved runtime is not verified/).waitFor();
      await target.evaluate(()=>{window.inferenceQa.presetRuntimeDigest=null;window.inferenceQa.presetMissing=true;});
      await role(target,"Load preset").press("Enter");
      await target.getByText(/The exact saved model revision and variant is not owned/).waitFor();
      await target.evaluate(key=>{
        const data=JSON.parse(localStorage.getItem(key));data.presets[0].settings.cpuThreads=8;
        localStorage.setItem(key,JSON.stringify(data));
        window.inferenceQa.presetMissing=false;window.inferenceQa.presetOptionMax=2;
      },key);
      await role(target,"Load preset").press("Enter");
      await target.getByText(/The saved CPU thread count is not available now/).waitFor();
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
}
