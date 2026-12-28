import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath,pathToFileURL} from "node:url";
const base=process.env.SERVE_BASE_DESKTOP||fileURLToPath(new URL("../..",import.meta.url));
const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const {fixtureBrowserOptions,verifyLinuxChromiumSandbox}=
  await import(pathToFileURL(resolve(base,"tests/ui/chromium-sandbox.mjs")));
const origin="http://local-serve-ui-fixture.test";
const browser=await chromium.launch(fixtureBrowserOptions());
let confinement;
try{
  const all="messagesAndChatCompletions",messages="messages",chat="chatCompletions";
  const responses="responses",three="messagesChatCompletionsAndResponses";
  const pickerValues=[all,messages,chat,responses,three];
  for (const [width,scenario,protocols=all] of [[600,"full",messages],[1440,"full"],
    [600,"full",chat],[600,"earlyStop"],[600,"busy"],[1440,"reviewRequired"],
    [600,"lostStart"],[600,"freshCleanup"],[600,"superseded"],
    [600,"full",responses],[1440,"full",three]]) {
    const page=await browser.newPage({viewport:{width,height:protocols===responses?480:700}});
    const messagesEnabled=[messages,all,three].includes(protocols);
    const chatEnabled=[chat,all,three].includes(protocols);
    const responsesEnabled=[responses,three].includes(protocols);
    const wrongProtocols=protocols===all?three:protocols===messages?all:messages;
    const failures=[],endpointRequests=[];
    page.on("pageerror",error=>failures.push(error.message));
    page.on("request",request=>{
      if(/^https?:\/\/(?:127\.0\.0\.1|localhost)(?:[:/]|$)/u.test(request.url()))
        endpointRequests.push(request.url());
    });
    await page.route("**/*",async route=>{
      const url=new URL(route.request().url()),p=url.pathname;
      if(url.origin!==origin||!(/^\/ui\/[a-z-]+\.(?:mjs|css)$/.test(p)||
        p==="/tests/ui/local-serve-fixture.mjs"||p==="/"))return route.abort();
      const body=p==="/"?`<!doctype html><title>Local Serve UI fixture</title>
        <meta name="viewport" content="width=device-width">
        <link rel="stylesheet" href="/ui/app.css"><link rel="stylesheet" href="/ui/inference-services.css">
        <a href="#services">Services</a><a href="#other">Other page</a><main id="fixture-view"></main>
        <script src="/tests/ui/local-serve-fixture.mjs" type="module"></script>`:
        await readFile(["/ui/local-serve.mjs","/ui/inference-services.mjs","/tests/ui/local-serve-fixture.mjs"].includes(p)
          ?new URL("../.."+p,import.meta.url):resolve(base,"."+p));
      return route.fulfill({status:200,contentType:p==="/"?"text/html":p.endsWith(".css")?"text/css":"text/javascript",body,
        headers:{"content-security-policy":"default-src 'none'; script-src 'self'; style-src 'self'"}});
    });
    await page.goto(origin+"/#services");
    const button=name=>page.getByRole("button",{name,exact:true});
    const port=page.getByRole("textbox",{name:"Local port"});
    const selector=page.getByRole("combobox",{name:"Client API"});
    const choose=async value=>{
      await selector.focus();
      await page.keyboard.press("Home");
      for(let i=0;i<pickerValues.indexOf(value);i++)await page.keyboard.press("ArrowDown");
      assert.equal(await selector.inputValue(),value);
    };
    const state=page.locator("#local-serve-status"),error=page.locator("#local-serve-error");
    const waitText=(loc,text)=>loc.filter({hasText:text}).waitFor();
    const reviewButton=button("Review local serving"),confirm=button("Start serving");
    const reveal=button("Reveal API key once"),refresh=button("Refresh serving status");
    const apiKey=page.locator("#local-serve-key");
    const calls=()=>page.evaluate(()=>fixture.calls());
    const reply=(command,value,rejected=false,token=null)=>page.evaluate(
      ([command,value,rejected,token])=>fixture.reply(command,value,rejected,token),
      [command,value,rejected,token]);
    await reviewButton.waitFor();
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    confinement??=await verifyLinuxChromiumSandbox(browser);
    const identities=await page.evaluate(()=>fixture.identities);
    const {serviceId,sessionId}=identities;
    assert.equal(await port.inputValue(),"8080");
    assert.equal(await selector.inputValue(),all);
    if(protocols!==all)await choose(protocols);
    if(scenario==="freshCleanup"){
      // Fixture replies are explicitly tied to a mounted visit and to the
      // precise queued read, not just the first same-name IPC. A URL change
      // alone does not mean the hashchange handler has run.
      const observe=()=>page.evaluate(()=>fixture.routing());
      let checkpoint="initial";
      const waitMount=async (route,after)=>{
        checkpoint="mount:"+route;
        await page.waitForFunction(({route,after})=>{
          const live=fixture.routing();
          return live.hash===route&&live.mountedRoute===route&&live.mountRevision>after&&
            Boolean(document.querySelector("#local-serve"))===(route==="#services");
        },{route,after},{timeout:5000});
        return observe();
      };
      const issuePrevious=async (before,control)=>{
        checkpoint="status:dispatch after call "+before.callCount+" in visit "+before.mountRevision;
        assert.equal(before.pending.length,0);
        await control.press("Enter");
        const token=before.callCount+1;
        await page.waitForFunction(({token,revision})=>{
          const live=fixture.routing();
          return live.hash==="#services"&&live.mountedRoute==="#services"&&
            live.mountRevision===revision&&live.callCount===token&&live.pending.length===1&&
            live.pending.some(request=>request.command==="local_serve_status"&&request.token===token&&
              request.issuedIn===revision);
        },{token,revision:before.mountRevision},{timeout:5000});
        return token;
      };
      try {
      await choose(chat);
      // This is a new page and controller with a different ready worker.
      // Older native cleanup must never become that model's Serve session.
      const previous=button("Check previous Serve session");
      const old={sessionId:"8".repeat(32),serviceId:"9".repeat(32),port:8182,protocols:messages,
        phase:"cleanupUnconfirmed",canRevealKey:false};
      await previous.evaluate(node=>node.click());
      assert.deepEqual(await calls(),[]);
      await port.fill("8181");
      for(const value of [null,{...old,phase:"serving"},{...old,serviceId:"invalid"},
        {...old,protocols:"unrecognizedApi"},
        {...old,canRevealKey:true},{...old,key:"fixture_forbidden_key"}]){
        await previous.press("Enter");
        await reply("status",value);
        await waitText(state,"No recoverable previous Serve session was confirmed");
        assert.equal(await port.inputValue(),"8181");
        assert.equal(await button("Request Stop again").count(),0);
      }
      const departing=await observe(),stale=await issuePrevious(departing,previous);
      await page.getByRole("link",{name:"Other page"}).press("Enter");
      const other=await waitMount("#other",departing.mountRevision);
      assert.deepEqual(other.pending,[{token:stale,command:"local_serve_status",issuedIn:departing.mountRevision}]);
      await reply("status",old,false,stale);
      assert.deepEqual((await observe()).pending,[]);
      await page.getByRole("link",{name:"Services",exact:true}).press("Enter");
      const returned=await waitMount("#services",other.mountRevision);
      await previous.waitFor({timeout:5000});
      assert.equal(await reveal.count(),0);
      const fresh=await issuePrevious(returned,previous);
      assert.notEqual(stale,fresh);
      checkpoint="status:adopt from token "+fresh;
      await reply("status",old,false,fresh);
      await state.filter({hasText:"Previous Serve session, port 8182"}).waitFor({timeout:5000});
      await waitText(state,"close and reopen the app");
      const retry=button("Request Stop again");
      await retry.waitFor();
      assert.equal(await retry.evaluate(node=>document.activeElement===node),true);
      assert.equal(await reveal.count(),0);
      assert.equal(await apiKey.inputValue(),"");
      assert.equal(await page.locator("#local-serve-details").isVisible(),false);
      assert.equal(await page.evaluate(()=>fixture.service().usable),true);
      assert.equal(await page.locator("#inference-service-play").isVisible(),true);
      await retry.press("Enter");
      assert.deepEqual((await calls()).at(-1),{command:"local_serve_stop",args:{sessionId:old.sessionId}});
      await reply("stop",{...old,phase:"settling"});
      await waitText(state,"still settling");
      await refresh.press("Enter");
      await reply("status",{...old,phase:"serving"});
      await waitText(state,"status was not confirmed");
      assert.equal(await reveal.count(),0);
      assert.equal(await button("Close serving receipt").count(),0);
      await refresh.press("Enter");
      await reply("status",{...old,phase:"stopped"});
      await waitText(state,"runtime confirmed");
      await button("Close serving receipt").press("Enter");
      assert.equal(await port.inputValue(),"8181");
      assert.equal(await selector.inputValue(),chat);
      assert.equal(await page.evaluate(()=>fixture.service().usable),true);
      assert.deepEqual(endpointRequests,[]);
      assert.deepEqual((await calls()).filter(x=>x.command!=="local_serve_status"),
        [{command:"local_serve_stop",args:{sessionId:old.sessionId}}]);
      assert.deepEqual(failures,[]);
      } catch(cause) {
        // Test-only receipt; no reply payloads or secret inputs are logged.
        const evidence=await page.evaluate(()=>({
          ...fixture.routing(),calls:fixture.calls().map(({command})=>command),
          focus:document.activeElement?.id||document.activeElement?.tagName||null,
          state:document.querySelector("#local-serve-status")?.textContent||null,
        }));
        throw new Error("freshCleanup "+checkpoint+" "+JSON.stringify(evidence),{cause});
      } finally {
        await page.close();
      }
      continue;
    }
    await reviewButton.evaluate(node=>node.click());
    await page.waitForFunction(()=>fixture.calls().length===0);
    await port.fill("08080");await port.press("Enter");
    await waitText(error,"without spaces or leading zeroes");
    assert.deepEqual(await calls(),[]);
    await port.fill("8181");await port.press("Enter");
    assert.deepEqual(await calls(),[{command:"local_serve_review",args:{serviceId,port:8181,protocols}}]);
    const offer={...identities,port:8181,protocols};
    if(scenario==="superseded"){
      await choose(messages);
      await reply("review",offer);
      await page.waitForFunction(id=>fixture.calls().some(call=>
        call.command==="local_serve_discard"&&call.args.sessionId===id),sessionId);
      assert.equal(await confirm.count(),0);
      assert.equal(await selector.inputValue(),messages);
      assert.equal((await calls()).filter(x=>x.command==="local_serve_start").length,0);
      assert.deepEqual(endpointRequests,[]);
      assert.deepEqual(failures,[]);
      await page.close();
      continue;
    }
    await reply("review",{...offer,serviceId:"3".repeat(32)});
    await waitText(error,"did not confirm the exact worker");
    await reviewButton.press("Enter");
    await reply("review",{...offer,protocols:wrongProtocols});
    await waitText(error,"did not confirm the exact worker, port, and client API");
    assert.equal(await confirm.count(),0);
    await reviewButton.press("Enter");
    await reply("review",offer);
    const modal=page.getByRole("dialog");
    await modal.waitFor();
    assert.equal(await page.locator("#local-serve-review-messages-row").isVisible(),messagesEnabled);
    assert.equal(await page.locator("#local-serve-review-chat-row").isVisible(),chatEnabled);
    assert.equal(await page.locator("#local-serve-review-responses-row").isVisible(),responsesEnabled);
    assert.equal(await page.locator("#local-serve-review-responses-copy").isVisible(),responsesEnabled);
    if(responsesEnabled){
      await modal.getByText("store: false",{exact:true}).waitFor();
      assert.equal(await page.locator("#local-serve-review-responses-endpoint").textContent(),
        "http://127.0.0.1:8181/v1/responses");
    }
    await waitText(modal,"No cloud account");
    await waitText(modal,"Stop serving also stops the loaded model");
    await page.keyboard.press("Escape");
    await modal.waitFor({state:"hidden"});
    assert.equal(await reviewButton.evaluate(node=>document.activeElement===node),true);
    assert.equal((await calls()).at(-1).command,"local_serve_discard");
    await reviewButton.press("Enter");
    await reply("review",offer);await confirm.press("Enter");
    const status={sessionId,serviceId,port:8181,protocols,phase:"serving",canRevealKey:true};
    const key="fixture_"+"z".repeat(48);
    await waitText(state,"not been confirmed");
    assert.equal(await page.locator("#inference-service-play").isVisible(),false);
    assert.equal(await page.locator("#inference-service-stop").isVisible(),false);
    assert.equal(await page.evaluate(()=>fixture.service().usable),false);
    assert.equal(await reveal.getAttribute("aria-disabled"),"true");
    assert.equal(await apiKey.inputValue(),"");
    assert.equal(await button("Stop serving").getAttribute("aria-disabled"),"false");
    assert.deepEqual((await calls()).at(-1).args,{sessionId,confirmed:true});
    if(scenario==="earlyStop") {
      await button("Stop serving").press("Enter");
      assert.deepEqual((await calls()).at(-1).args,{sessionId});
      await reply("stop","canceledBeforeStart",true);
      await reviewButton.waitFor();
      await waitText(state,"Canceled before serving started");
      await reply("start","reviewRequired",true);
      assert.equal(await apiKey.inputValue(),"");
      assert.equal(await page.evaluate(()=>fixture.service().usable),true);
      assert.equal(await page.locator("#inference-service-play").isVisible(),true);
      assert.equal(await button("Close serving receipt").count(),0);
      assert.doesNotMatch(await state.innerText(),/stopped|runtime confirmed/u);
      assert.deepEqual(failures,[]);
      await page.close();
      continue;
    }
    if(scenario==="busy"||scenario==="reviewRequired"||scenario==="lostStart") {
      await reply("start",scenario==="lostStart"?"transportLost":scenario,true);
      if(scenario==="lostStart"){
        const negative={...status,phase:"notStarted",canRevealKey:false};
        const invalid=[null,{...negative,sessionId:"4".repeat(32)},
          {...negative,serviceId:"4".repeat(32)},{...negative,port:8182},
          {...negative,canRevealKey:true}];
        for(const value of invalid) {
          await waitText(state,"not confirmed");
          assert.equal(await page.evaluate(()=>fixture.service().usable),false);
          assert.equal(await reviewButton.count(),0);
          await refresh.press("Enter");
          await reply("status",value);
        }
        await waitText(state,"not confirmed");
        await refresh.press("Enter");
        await reply("status",negative);
        await waitText(state,"No active Serve session was retained.");
        assert.equal(await reviewButton.evaluate(node=>document.activeElement===node),true);
      } else await waitText(error,scenario==="busy"?"Finish the current operation":"Open a fresh native review");
      await reviewButton.waitFor();
      assert.equal(await port.inputValue(),"8181");
      assert.equal(await page.evaluate(()=>fixture.service().usable),true);
      assert.equal(await page.locator("#inference-service-play").isVisible(),true);
      assert.equal(await button("Close serving receipt").count(),0);
      assert.equal(await apiKey.inputValue(),"");
      assert.equal((await calls()).filter(x=>x.command==="local_serve_start").length,1);
      assert.equal((await calls()).filter(x=>x.command==="local_serve_stop").length,0);
      assert.deepEqual(failures,[]);
      await page.close();
      continue;
    }
    if(protocols===messages||protocols===all){
      // A convincing listening acknowledgement must not widen the exact scope,
      // including a standard prior pair into the optional Responses API.
      await reply("start",{...status,protocols:wrongProtocols});
      await waitText(state,"not confirmed");
      assert.equal(await page.locator("#local-serve-chat-docs").isVisible(),chatEnabled);
      assert.equal(await page.locator("#local-serve-responses-docs").isVisible(),false);
    } else {
      await reply("start",{...status,phase:"starting",canRevealKey:false});
      await waitText(state,"not been confirmed");
    }
    assert.equal(await reveal.getAttribute("aria-disabled"),"true");
    await refresh.press("Enter");
    await reply("status",status);await waitText(state,"is listening");
    const messagesDocs=page.locator("#local-serve-messages-docs"),chatDocs=page.locator("#local-serve-chat-docs");
    const responsesDocs=page.locator("#local-serve-responses-docs");
    assert.equal(await messagesDocs.isVisible(),messagesEnabled);
    assert.equal(await chatDocs.isVisible(),chatEnabled);
    assert.equal(await responsesDocs.isVisible(),responsesEnabled);
    if(messagesEnabled){
      assert.equal(await page.locator("#local-serve-base-url").textContent(),"http://127.0.0.1:8181");
      assert.equal(await page.locator("#local-serve-endpoint").textContent(),"http://127.0.0.1:8181/v1/messages");
      await messagesDocs.getByText("x-api-key",{exact:true}).waitFor();
      await messagesDocs.getByText("content-type: application/json",{exact:true}).waitFor();
    }
    if(chatEnabled){
      assert.equal(await page.locator("#local-serve-chat-base").textContent(),"http://127.0.0.1:8181/v1");
      assert.equal(await page.locator("#local-serve-chat-endpoint").textContent(),"http://127.0.0.1:8181/v1/chat/completions");
      await chatDocs.getByText("Authorization: Bearer",{exact:true}).waitFor();
      await chatDocs.getByText("content-type: application/json",{exact:true}).waitFor();
    }
    if(responsesEnabled){
      assert.equal(await page.locator("#local-serve-responses-base").textContent(),"http://127.0.0.1:8181/v1");
      assert.equal(await page.locator("#local-serve-responses-endpoint").textContent(),"http://127.0.0.1:8181/v1/responses");
      await responsesDocs.getByText("Authorization: Bearer",{exact:true}).waitFor();
      await responsesDocs.getByText("content-type: application/json",{exact:true}).waitFor();
      await responsesDocs.getByText('{"model":"rusty-stack","input":"Hello","store":false}',{exact:true}).waitFor();
      await waitText(responsesDocs,"Uses local Chat Completions");
      await waitText(responsesDocs,"or usage details.");
    }
    assert.equal(await reveal.getAttribute("aria-disabled"),"false");
    await reveal.press("Enter");
    assert.deepEqual((await calls()).at(-1).args,{sessionId});

    if(width===600){
      // Leave before native returns the once-only value; the new visit must
      // never see the late disclosure or a guessed active endpoint.
      await page.getByRole("link",{name:"Other page"}).press("Enter");
      await reply("reveal",key);
      await page.getByRole("link",{name:"Services",exact:true}).press("Enter");
      await waitText(state,"Last reported listening");
      assert.equal(await apiKey.inputValue(),"");
    }else{
      await reply("reveal",key);
      await page.waitForFunction(value=>document.querySelector("#local-serve-key").value===value,key);
      assert.deepEqual(await apiKey.evaluate(node=>[node.selectionStart,node.selectionEnd]),[0,key.length]);
      assert.equal(await apiKey.evaluate(node=>document.activeElement===node),true);
      assert.equal(await page.locator("#fixture-view").evaluate(node=>
        [...node.querySelectorAll("*")].some(element=>[...element.attributes].some(a=>a.value.includes("fixture_")))),false);
      await button("Hide API key").press("Enter");
      assert.equal(await apiKey.inputValue(),"");
    }
    await refresh.press("Enter");
    await reply("status",{...status,sessionId:"4".repeat(32)});
    await waitText(state,"not confirmed");
    await refresh.press("Enter");
    await reply("status",{...status,protocols:wrongProtocols});
    await waitText(state,"not confirmed");
    assert.equal(await messagesDocs.isVisible(),messagesEnabled);
    assert.equal(await chatDocs.isVisible(),chatEnabled);
    assert.equal(await responsesDocs.isVisible(),responsesEnabled);
    assert.equal(await reveal.getAttribute("aria-disabled"),"true");
    await refresh.press("Enter");
    await reply("status",{...status,phase:"notStarted",canRevealKey:false});
    await waitText(state,"not confirmed");
    assert.equal(await reviewButton.count(),0); // Prior confirmed serving could not be unadmitted.
    await refresh.press("Enter");
    await button("Stop serving").press("Enter");
    assert.deepEqual((await calls()).at(-1).args,{sessionId});
    await reply("status",status); // This delayed usable reply may not undo Stop.
    await waitText(state,"Stop requested");
    assert.equal(await reveal.getAttribute("aria-disabled"),"true");
    await page.evaluate(()=>fixture.stopWorker());
    await reply("stop",{...status,phase:"stopped",canRevealKey:false});
    await waitText(state,"Stop requested");
    assert.equal(await button("Close serving receipt").count(),0);
    await refresh.press("Enter");
    await reply("status",{...status,phase:"cleanupUnconfirmed",canRevealKey:false});
    await waitText(state,"has not been confirmed stopped");
    await button("Request Stop again").press("Enter");
    await reply("stop",{...status,phase:"settling",canRevealKey:false});
    await waitText(state,"still settling");
    await refresh.press("Enter");
    await reply("status",{...status,phase:"stopped",canRevealKey:false});
    await waitText(state,"runtime confirmed");
    await button("Close serving receipt").press("Enter");
    assert.equal(await reviewButton.count(),0);
    assert.equal((await calls()).filter(x=>x.command==="local_serve_reveal").length,1);
    assert.deepEqual(endpointRequests,[]);
    assert.deepEqual(failures,[]);
    await page.evaluate(()=>fixture.otherTarget());
    await page.locator("#local-serve").waitFor({state:"hidden"});
    await page.close();
  }
  console.log(JSON.stringify({pass:true,confinement,scope:"typed IPC fixture; no socket, key storage or runtime",viewports:[600,1440],earlyStopBeforeAdmission:true,busyAndExpired:true,lostStartExactNegative:true,freshCleanupPreservesReplacement:true,
    reviewedProtocols:[all,messages,chat,responses,three],
    oldPairNeverWidensToResponses:true,noEndpointRequests:true}));
}finally{await browser.close();}
