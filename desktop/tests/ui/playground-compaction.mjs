// Production App/Playground, trusted browser input, inert typed IPC only.
// Rust transport tests independently check the actual payload and tokenizer.
import assert from "node:assert/strict";

export async function testPlaygroundCompaction({test,role,text,calls,fire,expectCalls,settle}) {
  const initial={route:"playground",ready:true,compactionFixture:true};
  const send="inference_chat_begin", stream="inference_chat_stream", cancel="inference_chat_cancel";
  const panel=page=>role(page,"Compact conversation","dialog");
  const prompt=page=>role(page,"Prompt","textbox");
  const messages=page=>page.locator("#inference-chat-transcript li");
  const submit=page=>role(page,"Send prompt");
  const trigger=page=>role(page,"Compact conversation");
  const undo=page=>role(page,"Undo compaction");
  const out=page=>page.locator("#inference-chat-status");
  const measured=page=>panel(page).locator("#inference-chat-compact-result");
  const problem=page=>panel(page).locator("#inference-chat-compact-error");
  const apply=page=>role(panel(page),"Apply compaction");
  const note=page=>role(panel(page),"What should the model remember?","textbox");
  const measure=page=>role(panel(page),"Measure with local runtime");
  const focused=locator=>locator.evaluate(node=>node===document.activeElement);
  async function reviewGeometry(page){
    const proof=await panel(page).evaluate(node=>{
      const box=node.getBoundingClientRect(), viewport=node.ownerDocument.documentElement;
      return {horizontal:node.scrollWidth-node.clientWidth,within:box.left>=0&&box.right<=viewport.clientWidth+1&&
        box.top>=0&&box.bottom<=viewport.clientHeight+1,focus:node.contains(document.activeElement)};
    });
    assert.ok(proof.within&&proof.focus&&proof.horizontal<=1,JSON.stringify(proof));
    if(process.env.AXE_CORE){
      const violations=await page.evaluate(async()=>(await axe.run("#inference-chat-compact-dialog")).violations.map(row=>row.id));
      assert.deepEqual(violations,[],"The real dialog has no automated Axe violations.");
    }
  }
  const entries=async page=>(await calls(page,send)).map(([,args])=>args);
  const response=(overrides={})=>({inputBefore:941,inputAfter:83,contextTokens:512,responseTokens:64,
    bytesBefore:328,bytesAfter:186,framedNoteBytes:108,fits:true,...overrides});
  async function exchange(page,ordinal,content,reply){
    await prompt(page).fill(content);
    await submit(page).press("Enter");
    await expectCalls(page,stream,ordinal);
    await fire(page,"chat","start");
    await fire(page,"chat","delta",reply);
    await fire(page,"chat","done",undefined,"stop");
    await out(page).filter({hasText:"Response finished."}).waitFor();
  }
  async function review(page,content,ordinal){
    await trigger(page).press("Enter");
    await panel(page).waitFor();
    await note(page).fill(content);
    await measure(page).press("Enter");
    await expectCalls(page,stream,ordinal);
  }
  async function settings(page){
    await text(page,"Response settings for this request").press("Enter");
    await role(page,"Maximum response tokens","spinbutton").fill("64");
    await role(page,"Temperature","spinbutton").fill("0.75");
  }

  await test("compact-review-measures-exact-context-and-preserves-draft-on-refusal-and-undo",
    {...initial,width:600,height:480,forced:"active"},async ({page})=>{
    const old="Use plain language.",oldReply="I will explain carefully.";
    const recent="Tell me the next step.",recentReply="Open the verified local workbench.";
    const draft="Keep my unsent setup question.";
    const summary="Plain language. Currently at local setup.";
    const changed="Keep the plain-language rule.";
    await exchange(page,1,old,oldReply);
    await exchange(page,2,recent,recentReply);
    await settings(page);
    await prompt(page).fill(draft);
    await trigger(page).press("Enter");
    await panel(page).waitFor();
    assert.equal(await focused(note(page)),true);
    await reviewGeometry(page);
    assert.equal(await role(panel(page),"Recent exchanges to keep","spinbutton").inputValue(),"1");
    const inspection=panel(page).locator("#inference-chat-compact-inspect summary");
    const inspectionSelect=panel(page).locator("#inference-chat-compact-original");
    assert.deepEqual(await inspectionSelect.evaluate(node=>Array.from(node.options,option=>option.value)),["","0"],
      "The review must have its choices ready even before the disclosure opens.");
    assert.equal(await panel(page).locator("#inference-chat-compact-old-user").textContent(),"");
    await inspection.press("Enter");
    const originalPicker=role(panel(page),"Select an exchange to read","combobox");
    await originalPicker.press("End");
    assert.equal(await originalPicker.inputValue(),"0","The first trusted selection must reach the oldest exchange.");
    await text(panel(page),old).waitFor();
    await text(panel(page),oldReply).waitFor();
    assert.equal(await text(panel(page),recent).count(),0);
    await inspection.press("Enter");
    await note(page).fill(summary);
    await measure(page).press("Enter");
    await expectCalls(page,stream,3);
    assert.equal(await messages(page).count(),4);
    assert.equal(await apply(page).count(),0);
    await fire(page,"finishContext",response(),true);
    await settle(page);
    assert.equal(await apply(page).count(),0,"The IPC return alone is not a measurement receipt.");
    await fire(page,"deliverContext");
    await measured(page).filter({hasText:"Original: 941 input tokens."}).waitFor();
    assert.equal(await focused(measure(page)),true);
    assert.equal(await messages(page).count(),4);
    await note(page).fill(changed);
    assert.equal(await apply(page).count(),0,"Editing a measured note invalidates Apply.");
    await measure(page).press("Enter");
    await expectCalls(page,stream,4);
    const original=[{role:"user",content:old},{role:"assistant",content:oldReply},
      {role:"user",content:recent},{role:"assistant",content:recentReply},{role:"user",content:draft}];
    const [first,second]=(await entries(page)).slice(2);
    const request={serviceId:first.request.serviceId,messages:original,settings:{maxTokens:64,temperature:0.75}};
    assert.deepEqual(first,{request,context:{kind:"measure",priorNote:null,replacementNote:summary,keepExchanges:1}});
    assert.deepEqual(second,{request,context:{kind:"measure",priorNote:null,replacementNote:changed,keepExchanges:1}});
    await fire(page,"finishContext",response());
    await apply(page).press("Enter");
    assert.equal(await panel(page).count(),0);
    assert.equal(await focused(prompt(page)),true);
    assert.equal(await messages(page).count(),2);
    assert.equal(await messages(page).first().locator("p").first().textContent(),recent);
    assert.equal(await prompt(page).inputValue(),draft);
    const archive=page.locator("#inference-chat-archive");
    await archive.locator("summary").press("Enter");
    const originals=role(archive,"Earlier conversation messages","list");
    // The native details toggle callback publishes the page asynchronously.
    await text(originals,oldReply).waitFor();
    assert.equal(await originals.locator("li").count(),2);
    assert.equal(await originals.locator("li").first().locator("p").first().textContent(),old);
    await text(page,"Note sent with future prompts").press("Enter");
    await text(page,changed).waitFor();
    await submit(page).press("Enter");
    await expectCalls(page,stream,5);
    const reviewed=(await entries(page)).at(-1);
    assert.deepEqual(reviewed,{request:{...request,messages:original.slice(2)},context:{kind:"sendReviewed",note:changed}});
    await fire(page,"chat","start");
    await fire(page,"chat","failed");
    await page.locator("#inference-chat-error").filter({hasText:"Fixture transport stopped."}).waitFor();
    assert.equal(await messages(page).count(),2,"Refused preflight leaves no artificial transcript exchange.");
    assert.equal(await prompt(page).inputValue(),draft);
    assert.equal(await undo(page).isEnabled(),true);
    await undo(page).press("Enter");
    assert.equal(await focused(prompt(page)),true);
    assert.equal(await messages(page).count(),4);
    assert.equal(await messages(page).first().locator("p").first().textContent(),old);
    assert.equal(await prompt(page).inputValue(),draft);
    assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"64");
    assert.equal(await role(page,"Temperature","spinbutton").inputValue(),"0.75");
    assert.equal(await (await entries(page)).length,5,"Undo never calls the backend.");
  });

  await test("compact-one-exchange-without-draft-distinguishes-size-limit-fit-and-real-generation",
    {...initial,width:1040,height:720},async ({page})=>{
    await exchange(page,1,"Long original exchange.","Long original answer.");
    await settings(page);
    const summary="Prior result: remember one step.";
    await review(page,summary,2);
    assert.equal(await role(panel(page),"Recent exchanges to keep","spinbutton").inputValue(),"0");
    await text(panel(page),/No draft is entered/).waitFor();
    const pending=(await entries(page)).at(-1);
    assert.equal(pending.request.messages.at(-1).content,"Continue.");
    assert.equal(pending.context.keepExchanges,0);
    await fire(page,"finishContext",response({inputBefore:null,inputAfter:448,fits:false}));
    await measured(page).filter({hasText:"This proposal does not fit."}).waitFor();
    assert.equal(await apply(page).count(),0);
    await measure(page).press("Enter");
    await expectCalls(page,stream,3);
    await fire(page,"finishContext",response({inputBefore:null}));
    await measured(page).filter({hasText:"its token count was not measured."}).waitFor();
    await apply(page).press("Enter");
    await text(page,"No uncompressed messages remain. The note carries earlier context.").waitFor();
    assert.equal(await prompt(page).inputValue(),"");
    await prompt(page).fill("Actually continue with a fresh question.");
    await submit(page).press("Enter");
    await expectCalls(page,stream,4);
    const reviewed=(await entries(page)).at(-1);
    assert.deepEqual(reviewed.request.messages,[{role:"user",content:"Actually continue with a fresh question."}]);
    assert.deepEqual(reviewed.context,{kind:"sendReviewed",note:summary});
    await fire(page,"chat","start");
    assert.equal(await undo(page).count(),1,"A stream reservation alone does not end Undo.");
    await fire(page,"chat","delta","First actual reply text.");
    await undo(page).waitFor({state:"hidden"});
    await fire(page,"chat","done",undefined,"stop");
    await out(page).filter({hasText:"Response finished."}).waitFor();
    assert.equal(await messages(page).count(),2);
  });

  await test("archive-reader-pages-originals-and-explicit-clear-keeps-model-context",
    {...initial,width:600,height:480},async ({page})=>{
    for(let i=1;i<=4;i++)await exchange(page,i,"Instruction "+i,"Reply "+i);
    await settings(page);
    await prompt(page).fill("Keep this separate draft.");
    await trigger(page).press("Enter");
    await role(panel(page),"Recent exchanges to keep","spinbutton").fill("1");
    await note(page).fill("Summarize only prior context.");
    await measure(page).press("Enter");
    await expectCalls(page,stream,5);
    await fire(page,"finishContext",response());
    await apply(page).press("Enter");
    const archive=page.locator("#inference-chat-archive");
    await archive.locator("summary").press("Enter");
    const earlier=role(archive,"Earlier conversation messages","list");
    await text(earlier,"Instruction 1").waitFor();
    await text(earlier,"Reply 2").waitFor();
    assert.equal(await text(earlier,"Instruction 3").count(),0);
    const next=role(archive,"Next earlier messages");
    await next.press("Enter");
    await text(earlier,"Reply 3").waitFor();
    assert.equal(await focused(next),true);
    assert.equal(await next.getAttribute("aria-disabled"),"true");
    assert.equal(await text(earlier,"Reply 1").count(),0);
    assert.equal(await messages(page).count(),2);
    async function returnFromServices(){
      await role(page,"Open Inference services","link").press("Enter");
      await page.getByRole("heading",{name:"Inference services",exact:true,level:1}).waitFor();
      await archive.waitFor({state:"detached"});
      const nav=page.locator("#inference-nav");
      if(!(await nav.evaluate(node=>node.open)))await nav.locator("summary").press("Enter");
      await nav.locator('a[data-route="playground"]').press("Enter");
      await prompt(page).waitFor();
    }
    await returnFromServices();
    await text(earlier,"Reply 3").waitFor();
    assert.equal(await archive.evaluate(node=>node.open),true);
    assert.equal(await page.locator("#view").evaluate(node=>node===document.activeElement),true,
      "The route landmark retains keyboard focus; reopening reading details cannot take it.");
    assert.equal(await archive.locator("#inference-chat-archive-page").textContent(),"Messages 5 to 6 of 6.");
    assert.equal(await prompt(page).inputValue(),"Keep this separate draft.");
    await archive.locator("summary").press("Enter");
    await page.waitForFunction(()=>document.querySelector("#inference-chat-archive-items").childElementCount===0);
    await returnFromServices();
    assert.equal(await archive.evaluate(node=>node.open),false);
    assert.equal(await earlier.locator("li").count(),0);
    await archive.locator("summary").press("Enter");
    await text(earlier,"Reply 3").waitFor();
    assert.equal(await archive.locator("#inference-chat-archive-page").textContent(),"Messages 5 to 6 of 6.");
    await role(page,"Clear conversation").press("Enter");
    const clear=role(page,"Clear this conversation?","dialog");
    await role(clear,"Clear earlier originals only").press("Enter");
    assert.equal(await archive.isHidden(),true);
    assert.equal(await undo(page).count(),0);
    assert.equal(await focused(prompt(page)),true);
    assert.equal(await prompt(page).inputValue(),"Keep this separate draft.");
    assert.equal(await messages(page).count(),2);
    assert.equal((await entries(page)).length,5,"Reading and clearing originals do not call the runtime.");
    await submit(page).press("Enter");
    await expectCalls(page,stream,6);
    const reviewed=(await entries(page)).at(-1);
    assert.deepEqual(reviewed.context,{kind:"sendReviewed",note:"Summarize only prior context."});
    assert.deepEqual(reviewed.request.messages,[
      {role:"user",content:"Instruction 4"},
      {role:"assistant",content:"Reply 4"},
      {role:"user",content:"Keep this separate draft."},
    ]);
    await fire(page,"chat","start");
    await fire(page,"chat","cancelled");
  });

  const capacityRefusal="The complete prompt and requested reply do not fit this runtime. No response was generated.";

  await test("ordinary-capacity-refusal-restores-unedited-draft-and-allows-explicit-smaller-retry",
    {...initial,width:600,height:480},async ({page})=>{
    const older="Earlier choice.";
    const prior="Earlier exact response.";
    const original="First line of my draft.\nRemember the Unicode café.";
    const target=role(page,"Maximum response tokens","spinbutton");
    const issue=page.locator("#inference-chat-error");
    await exchange(page,1,older,prior);
    await settings(page);
    await prompt(page).fill(original);
    await submit(page).press("Enter");
    await expectCalls(page,stream,2);
    await fire(page,"chat","start");
    await out(page).filter({hasText:"Preparing the local response…"}).waitFor();
    await fire(page,"chat","contextRefused",capacityRefusal);
    await issue.filter({hasText:capacityRefusal}).waitFor();
    assert.equal(await messages(page).count(),2,"Only the pair without a generated response is retracted.");
    assert.equal(await prompt(page).inputValue(),original);
    assert.equal(await target.inputValue(),"64");
    assert.equal(await role(page,"Temperature","spinbutton").inputValue(),"0.75");
    await target.fill("32");
    await submit(page).press("Enter");
    await expectCalls(page,stream,3);
    const requests=await entries(page);
    const request={serviceId:requests[1].request.serviceId,messages:[
      {role:"user",content:older},{role:"assistant",content:prior},{role:"user",content:original}
    ],settings:{maxTokens:64,temperature:0.75}};
    assert.deepEqual(requests[1],{request});
    assert.deepEqual(requests[2],{request:{...request,settings:{...request.settings,maxTokens:32}}});
    await fire(page,"chat","start");
    await fire(page,"chat","delta","Reply only after the explicit smaller setting.");
    await fire(page,"chat","done",undefined,"stop");
    await out(page).filter({hasText:"Response finished."}).waitFor();
    assert.equal(await messages(page).count(),4);
  });

  await test("capacity-refusal-preserves-a-newer-or-deliberately-empty-draft-and-excludes-rejected-text",
    initial,async ({page})=>{
    await exchange(page,1,"Original choice.","Original response.");
    await settings(page);
    for(const [index,replacement] of ["A newer draft.",""].entries()){
      const rejected="Refused original "+index+".\nDo not lose this text.";
      await prompt(page).fill(rejected);
      await submit(page).press("Enter");
      await expectCalls(page,stream,index+2);
      await fire(page,"chat","start");
      // Editing and then erasing is an intentional empty draft, not the
      // provisional blank left by the original Send action.
      await prompt(page).fill(replacement||"Erase this draft next.");
      if(!replacement)await prompt(page).fill("");
      await fire(page,"chat","contextRefused",capacityRefusal);
      await page.locator("#inference-chat-error").filter({hasText:capacityRefusal}).waitFor();
      assert.equal(await prompt(page).inputValue(),replacement);
      assert.equal(await focused(prompt(page)),true);
      await text(page,rejected.replace("\n"," ")).waitFor();
      assert.equal(await messages(page).count(),4+2*index);
    }
    await prompt(page).fill("Safe separate request.");
    await submit(page).press("Enter");
    await expectCalls(page,stream,4);
    assert.deepEqual((await entries(page)).at(-1).request.messages,[
      {role:"user",content:"Original choice."},{role:"assistant",content:"Original response."},
      {role:"user",content:"Safe separate request."},
    ]);
    await fire(page,"chat","start");
    await fire(page,"chat","cancelled");
  });

  await test("a-contradictory-fit-refusal-after-real-fragments-keeps-partial-and-refuses-history",
    initial,async ({page})=>{
    const fragment="A partial answer was already received.";
    const issue=page.locator("#inference-chat-error");
    await prompt(page).fill("The original prompt.");
    await submit(page).press("Enter");
    await expectCalls(page,stream,1);
    const [[,{requestId}]]=await calls(page,stream);
    await fire(page,"chat","start");
    await fire(page,"chat","delta",fragment);
    await fire(page,"chat","contextRefused",capacityRefusal);
    await issue.filter({hasText:"could not verify that it refused before generation"}).waitFor();
    await text(page,fragment).waitFor();
    await text(page,"Partial response. It will not be sent as conversation history.").waitFor();
    assert.doesNotMatch(await issue.textContent(),/No response was generated/);
    await expectCalls(page,cancel,1);
    assert.deepEqual(await calls(page,cancel),[[cancel,{requestId}]]);
    await prompt(page).fill("Only this next question.");
    await page.waitForFunction(()=>document.querySelector("#inference-chat-send")?.getAttribute("aria-disabled")==="false");
    await submit(page).press("Enter");
    await expectCalls(page,stream,2);
    assert.deepEqual((await entries(page)).at(-1).request.messages,[{role:"user",content:"Only this next question."}]);
    await fire(page,"chat","start");
    await fire(page,"chat","cancelled");
  });

  await test("a-review-honors-immutable-framing-and-refuses-a-late-receipt-after-native-stop",
    initial,async ({page})=>{
    await exchange(page,1,"Keep my conversation.","An earlier answer.");
    await settings(page);
    await prompt(page).fill("Keep this draft.");
    await review(page,"This proposal used the proved framing.",2);
    await fire(page,"finishContext",response(),true);
    await settle(page);
    assert.equal(await apply(page).count(),0);
    await fire(page,"conflictingChatFormat");
    await settle(page);
    assert.equal(await panel(page).isVisible(),true,"Conflicting same-service metadata cannot retire a valid review.");
    assert.match(await page.locator("#inference-chat-template").textContent(),/ChatML.*matched verified model metadata/);
    assert.equal(await apply(page).count(),0);
    await fire(page,"deliverContext");
    await apply(page).waitFor();
    await page.keyboard.press("Escape");
    assert.equal(await focused(trigger(page)),true);

    await review(page,"The next review is revoked by a real phase change.",3);
    await fire(page,"finishContext",response(),true);
    await settle(page);
    await fire(page,"service","stopping",4);
    await panel(page).waitFor({state:"hidden"});
    await fire(page,"deliverContext");
    await settle(page);
    assert.equal(await apply(page).count(),0);
    assert.equal(await undo(page).count(),0);
    assert.equal(await messages(page).count(),2);
    assert.equal(await prompt(page).inputValue(),"Keep this draft.");
    assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"64");
    assert.equal(await focused(role(page,"Open Inference services","link")),true);
  });

  await test("compact-stop-trusts-exact-unclaimed-reservation-release-in-both-orders",
    initial,async ({page})=>{
    await exchange(page,1,"Keep the earlier instruction.","Keep it in the local review.");
    await prompt(page).fill("Preserve my unsent draft.");
    await settings(page);
    const previous=await messages(page).allTextContents();
    for(const [ordinal,first] of [[2,"receipt"],[3,"stream rejection"]]){
      await fire(page,"holdUnclaimedMeasure");
      await review(page,"Keep this explicit note.",ordinal);
      await role(panel(page),"Stop measurement").press("Enter");
      await expectCalls(page,cancel,ordinal-1);
      assert.deepEqual((await calls(page,cancel)).at(-1),[cancel,{requestId:"chat-"+String(ordinal).padStart(32,"0")}]);
      if(first==="receipt"){
        await fire(page,"releaseUnclaimedCancel");
        await measured(page).filter({hasText:"Measurement canceled. No messages were changed."}).waitFor();
        await fire(page,"rejectUnclaimedMeasure");
      } else {
        await fire(page,"rejectUnclaimedMeasure");
        await settle(page);
        assert.equal(await problem(page).textContent(),"");
        assert.equal(await role(panel(page),"Stop requested…").getAttribute("aria-disabled"),"true");
        await fire(page,"releaseUnclaimedCancel");
      }
      await measured(page).filter({hasText:"Measurement canceled. No messages were changed."}).waitFor();
      assert.equal(await problem(page).textContent(),"");
      assert.equal(await apply(page).count(),0);
      assert.equal(await undo(page).count(),0);
      assert.equal(await focused(measure(page)),true);
      await page.keyboard.press("Escape");
      assert.equal(await focused(trigger(page)),true);
      assert.deepEqual(await messages(page).allTextContents(),previous);
      assert.equal(await prompt(page).inputValue(),"Preserve my unsent draft.");
      assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"64");
    }
  });

  for(const isMeasurement of [false,true]){
    await test(isMeasurement?"compact-explicit-stop-can-retry-the-same-unclaimed-measurement":
      "playground-explicit-stop-can-retry-the-same-unclaimed-prompt",initial,async ({page})=>{
      await exchange(page,1,"An earlier instruction.","The exact earlier reply.");
      await settings(page);
      const draft="Keep the unsent draft.";
      await prompt(page).fill(draft);
      const before=await messages(page).allTextContents();
      const stop=isMeasurement?role(panel(page),"Stop measurement"):role(page,"Cancel response");
      const issue=isMeasurement?problem(page):page.locator("#inference-chat-error");
      for(const [ordinal,absent] of [[2,false],[3,true]]){
        await fire(page,"holdNextChatBegin");
        if(isMeasurement){
          await trigger(page).press("Enter");
          await note(page).fill("Keep the earlier instruction.");
          await measure(page).press("Enter");
        }else await submit(page).press("Enter");
        await expectCalls(page,send,ordinal);
        await stop.press("Enter");
        assert.equal((await calls(page,cancel)).length,(ordinal-2)*2,"An unknown ID cannot be canceled.");
        await fire(page,"loseNextChatCancel");
        await fire(page,"resolveContextBegin");
        await issue.filter({hasText:"The fixture Cancel did not reach native."}).waitFor();
        assert.equal(await stop.getAttribute("aria-disabled"),"false");
        assert.equal(await focused(stop),true);
        assert.equal((await calls(page,stream)).length,1,"An unconfirmed release must not open a stream.");
        if(isMeasurement)await measure(page).press("Enter");else await submit(page).press("Enter");
        assert.equal((await calls(page,send)).length,ordinal,"The unresolved reservation must not be replaced.");
        if(absent)await fire(page,"expirePendingChat");
        await stop.press("Enter");
        await stop.waitFor({state:"hidden"});
        const id="chat-"+String(ordinal).padStart(32,"0");
        assert.deepEqual((await calls(page,cancel)).slice(-2),[[cancel,{requestId:id}],[cancel,{requestId:id}]]);
        const receipt=isMeasurement?measured(page):out(page);
        const copy=await receipt.textContent();
        assert.ok(absent?copy.includes("No active")&&!copy.includes("canceled"):copy.includes("canceled"));
        assert.deepEqual(await messages(page).allTextContents(),before);
        if(isMeasurement){
          assert.equal(await note(page).inputValue(),"Keep the earlier instruction.");
          assert.equal(await apply(page).count(),0);
          await page.keyboard.press("Escape");
        }
        assert.equal(await prompt(page).inputValue(),draft);
        assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"64");
      }
      await submit(page).press("Enter");
      await expectCalls(page,stream,2);
      await fire(page,"chat","start");
      await fire(page,"chat","cancelled");
    });
  }

  await test("compact-stop-intent-is-not-reversed-by-late-success-after-native-absence",initial,async ({page})=>{
    await exchange(page,1,"Keep this instruction.","The earlier output.");
    await prompt(page).fill("Unsent draft.");
    const before=await messages(page).allTextContents();
    await review(page,"Keep this instruction.",2);
    const receipt=response({responseTokens:512,contextTokens:1024});
    await fire(page,"queueContextTerminal","measured",receipt);
    await role(panel(page),"Stop measurement").press("Enter");
    await problem(page).filter({hasText:"did not confirm the stop"}).waitFor();
    await fire(page,"deliverQueuedContext");
    assert.equal(await apply(page).count(),0,"A channel event alone cannot authorize Apply.");
    await fire(page,"settleContextInvoke",true);
    await measured(page).filter({hasText:"Measurement finished before it could be stopped."}).waitFor();
    assert.equal(await apply(page).count(),0);
    assert.deepEqual(await messages(page).allTextContents(),before);
    assert.equal(await prompt(page).inputValue(),"Unsent draft.");
    await measure(page).press("Enter");
    await expectCalls(page,stream,3);
    await fire(page,"finishContext",receipt);
    await apply(page).waitFor();
  });

  await test("compact-trusts-exact-cancelled-terminal-in-both-lost-Invoke-orders",initial,async ({page})=>{
    await exchange(page,1,"Keep this instruction.","The earlier output.");
    await prompt(page).fill("Unsent draft.");
    const before=await messages(page).allTextContents();
    await trigger(page).press("Enter");
    await note(page).fill("Keep this instruction.");
    for(const [ordinal,terminalFirst] of [[2,true],[3,false]]){
      await measure(page).press("Enter");
      await expectCalls(page,stream,ordinal);
      await role(panel(page),"Stop measurement").press("Enter");
      await expectCalls(page,cancel,ordinal-1);
      await fire(page,"queueContextTerminal","cancelled");
      if(terminalFirst)await fire(page,"deliverQueuedContext");
      await fire(page,"settleContextInvoke",false);
      if(!terminalFirst){
        // Let the rejected Invoke reach the renderer before the queued
        // terminal, without sleeping or changing the production grace.
        await settle(page);
        assert.equal(await role(panel(page),"Stop requested…").isVisible(),true);
        await fire(page,"deliverQueuedContext");
      }
      await measured(page).filter({hasText:"Measurement canceled. No messages were changed."}).waitFor();
      assert.equal(await problem(page).textContent(),"");
      assert.equal(await apply(page).count(),0);
      assert.deepEqual(await messages(page).allTextContents(),before);
      assert.equal(await prompt(page).inputValue(),"Unsent draft.");
    }
  });

  await test("departure retires a held compaction reservation before the hashchange renders",initial,async ({page})=>{
    await exchange(page,1,"Keep the earlier preference.","I will remember it.");
    const draft="This unsent draft must not move or be generated.";
    await prompt(page).fill(draft);
    const previous=await messages(page).allTextContents();
    await fire(page,"holdNextChatBegin");
    await trigger(page).press("Enter");
    await note(page).fill("Keep the earlier preference.");
    await measure(page).press("Enter");
    await expectCalls(page,send,2);
    // A real hash change queues the router task. Settle this inert, already
    // reserved IPC reply in the same turn to force the disputed ordering.
    await page.evaluate(()=>{location.hash="#services";window.inferenceQa.resolveContextBegin();});
    await page.getByRole("heading",{name:"Inference services",level:1,exact:true}).waitFor();
    await expectCalls(page,cancel,1);
    assert.deepEqual((await calls(page,cancel))[0],[cancel,{requestId:"chat-"+"2".padStart(32,"0")}]);
    assert.equal((await calls(page,stream)).length,1,"A departed review must not claim another stream.");
    await role(page,"Open Playground","link").press("Enter");
    await trigger(page).waitFor();
    assert.equal(await panel(page).count(),0);
    assert.deepEqual(await messages(page).allTextContents(),previous);
    assert.equal(await prompt(page).inputValue(),draft);
    assert.equal(await undo(page).count(),0);

    await settings(page);
    await review(page,"Keep the earlier preference after a fresh review.",2);
    const stop=role(panel(page),"Stop measurement");
    await measure(page).press("Tab");
    assert.equal(await focused(stop),true);
    await fire(page,"finishContext",response(),true);
    await settle(page);
    await page.evaluate(()=>{
      const api=window.inferenceQa,changes=[],focus=[];
      const oldResult=document.querySelector("#inference-chat-compact-result");
      const observer=new MutationObserver(()=>changes.push(oldResult.textContent));
      observer.observe(oldResult,{childList:true,subtree:true});
      const oldMeasure=document.querySelector("#inference-chat-compact-measure");
      oldMeasure.addEventListener("focus",()=>focus.push("Measure received stale focus"),{once:true});
      api.readCompactionDeparture=()=>{observer.disconnect();return {changes,focus};};
      location.hash="#services";api.deliverContext();
    });
    await page.getByRole("heading",{name:"Inference services",level:1,exact:true}).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.inferenceQa.readCompactionDeparture()),{changes:[],focus:[]});
    assert.equal((await calls(page,cancel)).length,1,"An already completed measurement needs no extra stop.");
    await role(page,"Open Playground","link").press("Enter");
    await trigger(page).waitFor();
    assert.equal(await panel(page).count(),0);
    assert.deepEqual(await messages(page).allTextContents(),previous);
    assert.equal(await prompt(page).inputValue(),draft);
    assert.equal(await undo(page).count(),0);
  });


  for(const observedBeforeDismiss of [true,false]){
    await test("departed-compaction-releases-valid-terminal-before-lost-invoke-"+(observedBeforeDismiss?"terminal-first":"dismiss-first"),initial,async ({page})=>{
      const earlier="Keep the original constraint.", earlierReply="The original context stays visible.";
      const draft="The real next question.";
      const laterDraft="A newer draft that remains unsubmitted.";
      await exchange(page,1,earlier,earlierReply);
      await settings(page);
      await prompt(page).fill(draft);
      const before=await messages(page).allTextContents();
      await review(page,"Original constraint (measurement only).",2);
      const cancelReceipt=[cancel,{requestId:"chat-"+"2".padStart(32,"0")}];
      if(observedBeforeDismiss){
        await fire(page,"queueContextTerminal","measured",response());
        await fire(page,"deliverQueuedContext");
        await settle(page);
        assert.equal(await apply(page).count(),0,"An open review still requires the Invoke outcome to authorize Apply.");
      }
      await role(panel(page),"Keep conversation unchanged").press("Enter");
      await panel(page).waitFor({state:"hidden"});
      assert.equal(await focused(trigger(page)),true);
      if(!observedBeforeDismiss){
        await expectCalls(page,cancel,1);
        assert.deepEqual(await calls(page,cancel),[cancelReceipt]);
        await out(page).filter({hasText:"Waiting for the local measurement to finish or stop."}).waitFor();
        assert.equal(await submit(page).getAttribute("aria-disabled"),"true");
        await submit(page).press("Enter");
        assert.equal((await entries(page)).length,2,"Dismissing without native cleanup proof does not release the composer.");
        await prompt(page).focus();
        await fire(page,"queueContextTerminal","cancelled");
        await fire(page,"deliverQueuedContext");
      }
      await page.waitForFunction(()=>document.querySelector("#inference-chat-send").getAttribute("aria-disabled")==="false");
      assert.equal(await focused(observedBeforeDismiss?trigger(page):prompt(page)),true,"No stale measurement takes focus on cleanup.");
      assert.equal(await page.evaluate(()=>typeof window.inferenceQa.settleContextInvoke),"function","The old Invoke is still unresolved.");
      assert.deepEqual(await messages(page).allTextContents(),before);
      assert.equal(await undo(page).count(),0);
      assert.equal(await prompt(page).inputValue(),draft);
      assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"64");
      assert.equal(await role(page,"Temperature","spinbutton").inputValue(),"0.75");
      assert.deepEqual(await calls(page,cancel),observedBeforeDismiss?[]:[cancelReceipt]);

      await submit(page).press("Enter");
      await expectCalls(page,stream,3);
      assert.deepEqual((await entries(page)).at(-1),{request:{serviceId:"a".repeat(32),
        messages:[{role:"user",content:earlier},{role:"assistant",content:earlierReply},{role:"user",content:draft}],
        settings:{maxTokens:64,temperature:0.75}}},"A deliberate new prompt keeps the original context and sends no unapproved note.");
      await prompt(page).fill(laterDraft);
      await fire(page,"settleContextInvoke",!observedBeforeDismiss);
      await settle(page);
      assert.equal(await focused(prompt(page)),true);
      assert.equal(await prompt(page).inputValue(),laterDraft);
      assert.equal(await page.locator("#inference-chat-error").textContent(),"");
      assert.equal(await panel(page).count(),0);
      assert.equal(await undo(page).count(),0);
      await fire(page,"chat","start");
      await fire(page,"chat","delta","New request completed independently.");
      await fire(page,"chat","done",undefined,"stop");
      await out(page).filter({hasText:"Response finished."}).waitFor();
      assert.equal(await prompt(page).inputValue(),laterDraft);
      assert.deepEqual((await messages(page).allTextContents()).slice(0,before.length),before);
      assert.equal(await messages(page).count(),before.length+2);
      assert.equal((await entries(page)).length,3);
    });
  }

  await test("compact-dismissal-waits-for-exact-reservation-release-and-held-stream-stop",
    initial,async ({page})=>{
    await exchange(page,1,"Keep earlier instructions.","Earlier answer.");
    await prompt(page).fill("Unsent draft stays here.");
    await page.evaluate(()=>{window.inferenceQa.holdContextBegin=true;});
    await trigger(page).press("Enter");
    await note(page).fill("Keep earlier instructions.");
    await measure(page).press("Enter");
    await expectCalls(page,send,2);
    await role(panel(page),"Keep conversation unchanged").press("Enter");
    assert.equal(await focused(trigger(page)),true);
    await out(page).filter({hasText:"Waiting for the local measurement to finish or stop."}).waitFor();
    assert.equal(await submit(page).getAttribute("aria-disabled"),"true");
    await fire(page,"resolveContextBegin");
    await expectCalls(page,cancel,1);
    assert.deepEqual((await calls(page,cancel))[0],[cancel,{requestId:"chat-"+"2".padStart(32,"0")}]);
    assert.equal((await calls(page,stream)).length,1,"An abandoned reservation never opens its stream.");
    await page.waitForFunction(()=>document.querySelector("#inference-chat-send").getAttribute("aria-disabled")==="false");
    assert.equal(await messages(page).count(),2);
    assert.equal(await prompt(page).inputValue(),"Unsent draft stays here.");

    await review(page,"Measure again, no draft change.",2);
    await role(panel(page),"Stop measurement").press("Enter");
    await expectCalls(page,cancel,2);
    assert.equal(await role(panel(page),"Stop requested…").getAttribute("aria-disabled"),"true");
    await fire(page,"chat","start");
    await fire(page,"chat","cancelled");
    await measured(page).filter({hasText:"Measurement canceled. No messages were changed."}).waitFor();
    assert.equal(await focused(measure(page)),true);
    assert.equal(await problem(page).textContent(),"");

    await measure(page).press("Enter");
    await expectCalls(page,stream,3);
    await role(panel(page),"Stop measurement").press("Enter");
    await expectCalls(page,cancel,3);
    // A genuine success racing with an already requested stop must never
    // be presented as a canceled operation or silently authorize Apply.
    await fire(page,"finishContext",response({responseTokens:512,contextTokens:1024}));
    await measured(page).filter({hasText:"Measurement finished before it could be stopped."}).waitFor();
    assert.equal(await apply(page).count(),0);
    await page.keyboard.press("Escape");
    assert.equal(await focused(trigger(page)),true);
    assert.equal(await messages(page).count(),2);
    assert.equal(await prompt(page).inputValue(),"Unsent draft stays here.");
  });
}
