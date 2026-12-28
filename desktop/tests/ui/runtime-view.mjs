import assert from "node:assert/strict";

async function runtimePage(newPage,catalog,platform,viewport={width:900,height:680},sandbox="native") {
  const page=await newPage({viewport,reducedMotion:"reduce"},null);
  await page.addInitScript(({catalog,platform,sandbox}) => {
    let startup, probe;
    window.runtimeFixtureCalls=[];
    window.completeStartup=()=>startup.resolve({
      platform,wslView:platform==="windows"?21:undefined,sandbox,version:"0.1.0",catalog,runtime:{available:null,detail:"Awaiting probe."},
      capabilities:{terminal:false,cargo:false}
    });
    window.failStartup=()=>startup.reject(new Error("Fixture desktop connection unavailable."));

    window.completeProbe=(success=true)=>{
      const pending=probe;
      probe=null;
      const target=platform==="windows"?{kind:"wsl2",distribution:"Runtime fixture"}:{kind:sandbox==="flatpak"?"flatpakHost":"linux"};
      if (success) pending.resolve({target,runtime:{available:true,detail:"Fixture probe ready."},capabilities:{terminal:true,cargo:true}});
      else pending.reject({kind:"host",target,message:"Fixture <runtime> unavailable."});
    };
    window.__TAURI__={core:{invoke(command) {
      window.runtimeFixtureCalls.push(command);
      if (command==="startup") return new Promise((resolve,reject)=>{startup={resolve,reject};});
      if (command==="wsl_request_connection") return Promise.resolve({view:22,approved:true});
      if (command==="probe_runtime") return new Promise((resolve,reject)=>{probe={resolve,reject};});
      throw new Error("Unexpected runtime fixture command "+command);
    }}};
  },{catalog,platform,sandbox});
  return page;
}
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const link=(page,name)=>page.getByRole("link",{name,exact:true});
const focused=node=>node.evaluate(node=>node.isConnected && node===document.activeElement);
const checkpoint=page=>page.locator("#guide-checkpoint-status");
const retrying="Retrying the desktop connection…";
const guideConnectFailure="The desktop connection did not open. Retry the connection to continue this guide.";
const startupError=/The desktop connection did not open/;
const readReadinessAnnouncements=page=>page.evaluate(()=>window.readinessAnnouncements);
const watchReadinessAnnouncements=page=>page.evaluate(()=>{
  const events=window.readinessAnnouncements=[];
  const observer=new MutationObserver(records=>{
    for(const record of records)for(const node of record.addedNodes) {
      const owner=record.target;
      // Observe the actual two existing note/region nodes without assuming
      // what a screen reader would speak.
      const live=owner.getAttribute("aria-live");
      if((live==="polite"||live==="assertive"||(live!=="off"&&owner.getAttribute("role")==="status"))&&
          owner.isConnected&&!owner.closest("[hidden]")&&node.textContent) events.push([owner.id,node.textContent]);
    }
  });
  for(const id of ["announcement","guide-checkpoint-status"]){
    const node=document.getElementById(id);
    if(node)observer.observe(node,{childList:true});
  }
});
const retryButton=page=>button(page,"Retry desktop connection");
const calls=page=>page.evaluate(()=>window.runtimeFixtureCalls);
const storedCheckpoint=(page,scope)=>page.evaluate(scope=>JSON.parse(localStorage.getItem("rusty-stack.guide.v2."+scope)),scope);
const lesson=(page,name)=>page.getByRole("heading",{name,exact:true});
const guideSaveFailure="Rusty Stack couldn’t save this guide checkpoint. You can continue, but reopening may return to the last saved step.";

async function captureRoots(page) {
  return page.locator("#view").evaluateHandle(view=>Array.from(view.children));
}
async function sameRoots(roots) {
  return roots.evaluate(nodes=>nodes.length>0 && nodes.every(node=>node.isConnected && node.parentElement.id==="view"));
}

const guidePaint=node=>node.evaluate(el=>{
  const {color,backgroundColor,borderTopColor,cursor,transform}=getComputedStyle(el);
  return {color,backgroundColor,borderTopColor,cursor,transform};
});
async function verifyUnavailableGuidePaint(page,next,pause,retry=null) {
  const step=page.locator('.guide-steps button[data-step="0"]');
  const controls=retry?[next,pause,step,retry]:[next,pause,step];
  const keyboardTarget=retry??pause;
  const ordinary={color:"rgb(170, 167, 161)",backgroundColor:"rgb(32, 33, 34)",borderTopColor:"rgb(69, 70, 70)",
    cursor:"not-allowed",transform:"none"};
  for (const forcedColors of ["none","active"]) {
    await page.emulateMedia({forcedColors,reducedMotion:"reduce"});
    let expected=ordinary;
    if (forcedColors==="active") {
      assert.equal(await page.evaluate(()=>matchMedia("(forced-colors: active)").matches),true);
      // Let Chromium resolve the system palette rather than guessing RGB.
      const system=await page.evaluate(()=>{
        const reference=document.createElement("button");
        reference.className="button";
        reference.disabled=true;
        document.body.append(reference);
        try {
          const {color,borderTopColor}=getComputedStyle(reference);
          const {backgroundColor}=getComputedStyle(document.documentElement);
          return {color,backgroundColor,borderTopColor};
        } finally {reference.remove();}
      });
      expected={...ordinary,...system};
    }
    await page.mouse.move(0,0);
    for (const control of controls) {
      assert.deepEqual(await guidePaint(control),expected);
      await control.hover();
      assert.deepEqual(await guidePaint(control),expected,"An unavailable Guide control must not switch to the active hover colors.");
    }
    const pressTarget=retry??next;
    await pressTarget.hover();
    await page.mouse.down();
    try {
      assert.deepEqual(await guidePaint(pressTarget),expected,"An unavailable Guide action must not shift when pressed.");
    } finally {await page.mouse.up();}
    await page.mouse.move(0,0);
    await (retry??page.locator("#view")).focus();
    await page.keyboard.press("Tab");
    if(retry)await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(keyboardTarget),true,"The unavailable control stays reachable by keyboard.");
    assert.deepEqual(await keyboardTarget.evaluate(node=>{
      const {outlineWidth,outlineOffset,outlineStyle}=getComputedStyle(node);
      return [node.matches(":focus-visible"),outlineWidth,outlineOffset,outlineStyle];
    }),[true,"2px","3px","solid"]);
  }
  await page.emulateMedia({forcedColors:"none",reducedMotion:"reduce"});
}

async function verifyGuideStartup(newPage,origin,catalog) {
  const page=await runtimePage(newPage,catalog,"linux");
  try {
    const saved={step:2,skipped:true,finished:false}, other={step:1,skipped:false,finished:false};
    await page.addInitScript(({saved,other})=>{
      localStorage.setItem("rusty-stack.guide.v2.linux",JSON.stringify(saved));
      localStorage.setItem("rusty-stack.guide.v2.wsl2",JSON.stringify(other));
      const write=Storage.prototype.setItem;
      Storage.prototype.setItem=function(key,value){
        if(window.denyGuideWrites && key==="rusty-stack.guide.v2.linux") throw Error("Fixture guide storage denied.");
        return write.call(this,key,value);
      };
    },{saved,other});
    await page.goto(origin+"/#guide");
    await checkpoint(page).filter({hasText:"Waiting for Rusty Stack to load your guide progress."}).waitFor();
    assert.equal(await page.locator("#announcement").textContent(),"Waiting for Rusty Stack to load your guide progress.");
    assert.equal(await checkpoint(page).getAttribute("role"),null);
    assert.equal(await checkpoint(page).getAttribute("aria-live"),null);
    await watchReadinessAnnouncements(page);
    const next=await button(page,"Continue").elementHandle();
    const pause=await button(page,"Pause guide").elementHandle();
    const roots=await captureRoots(page);
    assert.equal(await next.getAttribute("aria-disabled"),"true");
    assert.equal(await pause.getAttribute("aria-disabled"),"true");
    assert.equal(await next.getAttribute("aria-describedby"),"guide-checkpoint-status");
    assert.equal(await pause.getAttribute("aria-describedby"),"guide-checkpoint-status");
    assert.equal(await page.locator("#host-guide-step").isDisabled(),true);
    assert.equal(await retryButton(page).count(),0,"Initial loading must not offer a Retry.");
    await verifyUnavailableGuidePaint(page,next,pause);
    for (const control of [next,pause]) {
      await control.focus();
      await page.keyboard.press("Enter");
      assert.equal(await focused(control),true);
      assert.equal(new URL(page.url()).hash,"#guide");
      assert.equal(await lesson(page,"Choose where your tools run").isVisible(),true);
      assert.doesNotMatch(await page.locator("#announcement").textContent(),/Guide paused|saved on this device/);
      assert.deepEqual(await storedCheckpoint(page,"linux"),saved);
      assert.deepEqual(await storedCheckpoint(page,"wsl2"),other);
    }
    assert.deepEqual(await calls(page),["startup"]);

    await page.evaluate(()=>window.failStartup());
    await checkpoint(page).filter({hasText:startupError}).waitFor();
    assert.deepEqual(await readReadinessAnnouncements(page),[["announcement",guideConnectFailure]]);
    assert.equal(await sameRoots(roots),true);
    const retry=await retryButton(page).elementHandle();
    await retry.focus();
    await page.keyboard.press("Enter");
    await checkpoint(page).filter({hasText:retrying}).waitFor();
    assert.deepEqual(await readReadinessAnnouncements(page),[["announcement",guideConnectFailure],["announcement",retrying]]);
    assert.equal(await focused(retry),true,"Pending Retry keeps the exact focused button.");
    assert.equal(await retry.getAttribute("aria-disabled"),"true");
    assert.equal(await retry.getAttribute("aria-describedby"),"guide-checkpoint-status");
    await verifyUnavailableGuidePaint(page,next,pause,retry);
    await page.keyboard.press("Enter");
    assert.deepEqual(await calls(page),["startup","startup"],"A pending retry cannot request another startup.");
    await page.evaluate(()=>window.failStartup());
    await checkpoint(page).filter({hasText:startupError}).waitFor();
    assert.deepEqual(await readReadinessAnnouncements(page),[
      ["announcement",guideConnectFailure],["announcement",retrying],["announcement",guideConnectFailure]
    ]);
    assert.equal(await focused(retry),true,"A repeated failure leaves the same Retry focused and usable.");
    assert.equal(await retry.getAttribute("aria-disabled"),null);
    assert.equal(await retry.getAttribute("aria-describedby"),null);
    assert.deepEqual(await storedCheckpoint(page,"linux"),saved);
    await page.keyboard.press("Enter");
    await checkpoint(page).filter({hasText:retrying}).waitFor();
    await page.evaluate(()=>window.completeStartup());
    const recovered=lesson(page,"Check before you change");
    await recovered.waitFor();
    assert.equal(await focused(recovered),true,"Only the still-focused Retry hands focus to the restored lesson.");
    assert.equal(await retry.evaluate(node=>node.isConnected),false);
    assert.equal(await checkpoint(page).isHidden(),true);
    assert.equal(await page.locator("#announcement").textContent(),"");
    assert.equal(await page.locator("#host-guide-step").inputValue(),"2");
    assert.deepEqual(await storedCheckpoint(page,"linux"),saved);
    await page.evaluate(()=>window.completeProbe());
    await button(page,"Continue").press("Enter");
    await lesson(page,"Install the stack").waitFor();
    assert.deepEqual(await storedCheckpoint(page,"linux"),{step:3,skipped:false,finished:false});
    assert.deepEqual(await storedCheckpoint(page,"wsl2"),other);

    await page.evaluate(()=>{window.denyGuideWrites=true;});
    await button(page,"Pause guide").press("Enter");
    await lesson(page,"Control room").waitFor();
    assert.equal(await page.locator("#announcement").textContent(),"Guide paused. "+guideSaveFailure);
    await page.locator("#overview-guide-row").press("Enter");
    await lesson(page,"Install the stack").waitFor();
    assert.deepEqual(await storedCheckpoint(page,"linux"),{step:3,skipped:false,finished:false});
    assert.deepEqual(await calls(page),["startup","startup","startup","probe_runtime"]);
  } finally {await page.close();}

  const unknown=await runtimePage(newPage,catalog,"unidentified");
  try {
    await unknown.goto(origin+"/#guide");
    await unknown.evaluate(()=>window.completeStartup());
    await checkpoint(unknown).filter({hasText:/could not identify this guide’s target/}).waitFor();
    assert.equal(await unknown.locator("#guide-platform-list").evaluate(list=>list.hidden && list.childElementCount===0),true);
    assert.equal(await button(unknown,"Continue").getAttribute("aria-disabled"),"true");
    await button(unknown,"Continue").focus();
    await unknown.keyboard.press("Enter");
    await lesson(unknown,"Choose where your tools run").waitFor();
    assert.equal(await storedCheckpoint(unknown,"linux"),null);
    assert.equal(await storedCheckpoint(unknown,"wsl2"),null);
    await unknown.evaluate(()=>window.completeProbe(false));
    assert.deepEqual(await calls(unknown),["startup","probe_runtime"],"Guide progress adds no IPC on an unknown target.");
  } finally {await unknown.close();}
}

async function verifyGuideStartupFocus(newPage,origin,catalog) {
  for (const [width,height,inside] of [[600,480,true],[1000,700,true],[600,480,false]]) {
    const page=await runtimePage(newPage,catalog,"linux",{width,height});
    try {
      const saved={step:2,skipped:true,finished:false};
      await page.addInitScript(saved=>{
        localStorage.setItem("rusty-stack.guide.v2.linux",JSON.stringify(saved));
      },saved);
      await page.goto(origin+"/#guide");
      await checkpoint(page).filter({hasText:"Waiting for Rusty Stack to load your guide progress."}).waitFor();
      const pending=await button(page,"Continue").elementHandle();
      const rail=link(page,"Preferences");
      assert.equal(await pending.getAttribute("aria-disabled"),"true");
      await (inside?pending:rail).focus();
      await page.evaluate(()=>window.completeStartup());
      const title=lesson(page,"Check before you change");
      await title.waitFor();
      assert.equal(await pending.evaluate(node=>node.isConnected),false);
      assert.equal(await page.getByRole("list",{name:"Guide steps",exact:true}).count(),width>=791?1:0);
      assert.equal(await focused(inside?title:rail),true,
        inside?"Focus follows the restored chapter, not the sidebar with the old step number.":"Checkpoint binding does not take focus from the rail.");
      await page.evaluate(()=>window.completeProbe());
      assert.deepEqual(await storedCheckpoint(page,"linux"),saved);
      assert.deepEqual(await calls(page),["startup","probe_runtime"]);
    } finally {await page.close();}
  }
}

async function verifyFlatpakGuideStartup(newPage,origin,catalog) {
  const page=await runtimePage(newPage,catalog,"linux",{width:600,height:480},"flatpak");
  try {
    const host={step:0,skipped:true,finished:false}, linux={step:3,skipped:false,finished:true};
    await page.addInitScript(({host,linux})=>{
      localStorage.setItem("rusty-stack.guide.v2.flatpak-host",JSON.stringify(host));
      localStorage.setItem("rusty-stack.guide.v2.linux",JSON.stringify(linux));
    },{host,linux});
    await page.goto(origin+"/#guide");
    await checkpoint(page).filter({hasText:"Waiting for Rusty Stack to load your guide progress."}).waitFor();
    const list=await page.locator("#guide-platform-list").elementHandle();
    const pending=await button(page,"Continue").elementHandle();
    assert.equal(await list.evaluate(node=>node.hidden && node.childElementCount===0),true);
    assert.equal(await pending.getAttribute("aria-disabled"),"true");
    await pending.focus();
    await page.keyboard.press("Enter");
    assert.equal(await focused(pending),true);
    assert.deepEqual(await storedCheckpoint(page,"flatpak-host"),host);
    assert.deepEqual(await calls(page),["startup"]);

    await page.evaluate(()=>window.completeStartup());
    await page.getByText(/The Flatpak is the desktop interface/).waitFor();
    assert.equal(await list.evaluate(node=>node.isConnected && !node.hidden && node.childElementCount>0),true);
    assert.equal(await focused(pending),true);
    assert.equal(await pending.getAttribute("aria-disabled"),null);
    assert.equal(await page.getByRole("list",{name:"Guide steps",exact:true}).count(),0);
    assert.equal(await page.locator("#windows-execution-target").count(),0);
    await page.evaluate(()=>window.completeProbe());
    await page.keyboard.press("Enter");
    await lesson(page,"Connect the Rusty Stack CLI").waitFor();
    assert.deepEqual(await storedCheckpoint(page,"flatpak-host"),{step:1,skipped:false,finished:false});
    assert.deepEqual(await storedCheckpoint(page,"linux"),linux);
    assert.equal(await storedCheckpoint(page,"flatpak"),null);
    assert.equal(await storedCheckpoint(page,"wsl2"),null);
    assert.deepEqual(await calls(page),["startup","probe_runtime"],"Advancing the Flatpak Guide must not start another probe, approve a WSL guest, or start an install.");
  } finally {await page.close();}
}

async function verifyRetryOwnership(newPage,origin,catalog) {
  for (const outcome of ["same lesson","in-Guide control","compact card action","rail","returned","other route"]) {
    const cardAction=outcome==="compact card action";
    const differentLesson=outcome==="in-Guide control"||cardAction;
    const sandbox=differentLesson?"flatpak":"native";
    const page=await runtimePage(newPage,catalog,"linux",{width:600,height:480},sandbox);
    try {
      if(differentLesson)await page.addInitScript(()=>{
        localStorage.setItem("rusty-stack.guide.v2.flatpak-host",JSON.stringify({step:1,skipped:true,finished:false}));
      });
      await page.goto(origin+"/#guide");
      await checkpoint(page).filter({hasText:"Waiting for Rusty Stack to load your guide progress."}).waitFor();
      await page.evaluate(()=>window.failStartup());
      await checkpoint(page).filter({hasText:startupError}).waitFor();
      const old=await retryButton(page).elementHandle();
      await old.focus();
      await page.keyboard.press("Enter");
      await checkpoint(page).filter({hasText:retrying}).waitFor();
      const title=lesson(page,outcome==="other route"?"Control room":"Choose where your tools run");
      let active=title, oldOther=null;
      if (differentLesson) {
        active=cardAction?page.locator(".guide-card > .actions").getByRole("button",{name:"Continue",exact:true})
          :button(page,"Pause guide");
        oldOther=await active.elementHandle();
      }
      if (outcome==="rail") active=link(page,"Preferences");
      if (outcome==="returned"||outcome==="other route") {
        await link(page,"Workspace").press("Enter");
        await lesson(page,"Control room").waitFor();
        assert.equal(await old.evaluate(node=>node.isConnected),false);
        if(outcome==="returned") {
          await link(page,"Guided setup").press("Enter");
          await title.waitFor();
          assert.equal(await retryButton(page).count(),0);
        }
        active=page.locator("#view");
      }
      let priorScroll;
      if(cardAction) {
        // The short first lesson's card Continue is next after the pending Retry.
        await page.keyboard.press("Tab");
        assert.equal(await focused(oldOther),true);
        priorScroll=await page.evaluate(()=>window.scrollY);
      } else if(outcome!=="same lesson")await active.focus();
      await page.evaluate(()=>window.completeStartup());
      await page.waitForFunction(()=>window.runtimeFixtureCalls.includes("probe_runtime"));
      await page.evaluate(()=>window.completeProbe());
      assert.equal(await focused(active),true,outcome);
      if (oldOther) {
        assert.equal(await oldOther.evaluate(node=>node.isConnected),false);
        await lesson(page,"Connect the Rusty Stack CLI").waitFor();
      }
      if(cardAction) {
        const visible=await active.evaluate(node=>{
          const {top,bottom,left,right,width,height}=node.getBoundingClientRect();
          const viewport=document.documentElement;
          return {
            scroll:window.scrollY,
            inViewport:width>0 && height>0 && top>=0 && bottom<=viewport.clientHeight
              && left>=0 && right<=viewport.clientWidth,
            focusVisible:node.matches(":focus-visible")
          };
        });
        assert.ok(visible.scroll>priorScroll,"The real longer lesson must reveal its formerly off-viewport card action.");
        assert.equal(visible.inViewport,true,"A focused card action outside the compact client is not a pass.");
        assert.equal(visible.focusVisible,true);
      }
      if (outcome==="same lesson") {
        assert.equal(await old.evaluate(node=>node.isConnected && node.hidden),true);
      }
      assert.deepEqual(await calls(page),["startup","startup","probe_runtime"]);
    } finally {await page.close();}
  }
}

async function verifyHostGuideWelcomeStorage(newPage,origin,catalog) {
  for (const [platform,sandbox,scope,targetLabel,width] of [
    ["linux","native","linux","This Linux machine",600],
    ["linux","flatpak","flatpak-host","Linux host",1000],
    ["windows","native","wsl2","Default WSL distribution",600]
  ]) {
    const page=await runtimePage(newPage,catalog,platform,{width,height:600},sandbox);
    const opened={step:0,skipped:true,finished:false};
    try {
      await page.addInitScript(({scope,platform})=>{
        if(platform==="windows")localStorage.setItem("rusty-stack.windows-target.v1","wsl2");
        const write=Storage.prototype.setItem;
        Storage.prototype.setItem=function(key,value){
          if(window.denyWelcomeWrite&&key==="rusty-stack.guide.v2."+scope)throw Error("Welcome fixture write denied.");
          return write.call(this,key,value);
        };
      },{scope,platform});
      const target=page.locator("#signal-target").filter({hasText:targetLabel});
      const dismiss=button(page,"Not now").and(page.locator('button[data-action="pause-intro"]'));
      const checkpointLink=page.locator("#overview-guide-row");
      const notice=page.locator("#overview-guide-storage");
      const land=async()=>{
        await page.evaluate(()=>window.completeStartup());
        await target.waitFor();
      };
      const completeProbe=async()=>{
        if(platform!=="windows") {
          await button(page,"Detecting…").waitFor();
          await page.evaluate(()=>window.completeProbe());
          await button(page,"CLI detected").waitFor();
        }
      };
      await page.goto(origin+"/#overview");
      await dismiss.waitFor();
      assert.equal(await dismiss.isDisabled(),true);
      if(scope==="linux"){
        await page.emulateMedia({forcedColors:"active",reducedMotion:"reduce"});
        assert.deepEqual(await dismiss.evaluate(node=>{
          const reference=document.createElement("button");
          reference.className="button";
          reference.disabled=true;
          document.body.append(reference);
          try {
            const {color,borderTopColor,textDecorationLine}=getComputedStyle(node);
            return [color===getComputedStyle(reference).color,borderTopColor===color,textDecorationLine];
          } finally {reference.remove();}
        }),[true,true,"none"]);
        await page.emulateMedia({forcedColors:"none",reducedMotion:"reduce"});
      }
      assert.equal(await storedCheckpoint(page,scope),null);
      await land();
      assert.equal(await dismiss.isEnabled(),true);
      await page.evaluate(()=>{window.denyWelcomeWrite=true;});
      await dismiss.press("Enter");
      await dismiss.waitFor({state:"hidden"});
      assert.equal(await focused(page.locator("#view")),true);
      assert.match(await checkpointLink.getAttribute("aria-describedby"),/\boverview-guide-storage\b/);
      assert.equal(await notice.textContent(),guideSaveFailure);
      assert.equal(await notice.getAttribute("role"),null);
      assert.equal(await page.locator("#announcement").textContent(),
        "Welcome dismissed. Guided setup is always in navigation. "+guideSaveFailure);
      assert.equal(await storedCheckpoint(page,scope),null);
      await completeProbe();
      assert.equal(await notice.textContent(),guideSaveFailure);
      await link(page,"Guided setup").press("Enter");
      // Overview also names the next lesson with this heading. Wait for the
      // actual Guide visit before attempting a second keyboard navigation.
      await Promise.all([page.waitForURL(url=>url.hash==="#guide"),
        lesson(page,"Choose where your tools run").and(page.locator("#guide-step-title")).waitFor(),
        page.locator('a[data-route="guide"][aria-current="page"]').waitFor()]);
      const workspace=link(page,"Workspace");
      assert.equal(await workspace.getAttribute("href"),"#overview");
      const probe=await workspace.evaluateHandle(control=>{
        const signal=new AbortController(),events=[];
        const route=()=>location.hash==="#overview"?"workspace":location.hash==="#guide"?"guide":"other";
        const record=value=>{if(events.length<8)events.push(value);};
        const on=(type,callback)=>window.addEventListener(type,callback,{signal:signal.signal});
        // Observe only this synthetic fixture's reviewed control and Enter.
        for(const type of ["keydown","keyup","click"])on(type,event=>{
          if(event.isTrusted&&event.target===control&&(type==="click"||event.key==="Enter"))
            record({type,route:route(),focused:control===document.activeElement,prevented:event.defaultPrevented});
        });
        on("hashchange",()=>record({type:"hashchange",route:route()}));
        return {
          dispose:()=>signal.abort(),
          snapshot(){
            const note=document.querySelector("#overview-guide-storage");
            const row=document.querySelector("#overview-guide-row");
            const style=note&&getComputedStyle(note);
            return {route:route(),current:control.getAttribute("aria-current")==="page",
              mounted:document.querySelector("#view")?.getAttribute("aria-label")==="Control room",
              activeView:document.activeElement?.id==="view",notice:note?{
                linked:!!row?.getAttribute("aria-describedby")?.split(" ").includes(note.id),
                hidden:!!note.closest("[hidden]"),styleAllowsVisibility:style.display!=="none"&&style.visibility!=="hidden",
              }:null,events:[...events]};
          },
        };
      });
      let failure=null;
      try {
        await workspace.press("Enter");
        // Run these in one wait budget. If it fails, distinguish missing
        // keyboard/fragment navigation from a lost or unpainted notice.
        await Promise.all([page.waitForURL(url=>url.hash==="#overview"),lesson(page,"Control room").waitFor(),
          page.locator('a[data-route="overview"][aria-current="page"]').waitFor(),notice.waitFor()]);
        assert.equal(await notice.textContent(),guideSaveFailure);
        assert.equal(await storedCheckpoint(page,scope),null);
      } catch(error) {
        const receipt=await probe.evaluate(value=>value.snapshot()).catch(()=>null);
        failure=new Error("Host Guide Welcome return ("+scope+"): "+JSON.stringify(receipt),{cause:error});
      }
      const cleanup=[];
      try {await probe.evaluate(value=>value.dispose());} catch(error) {cleanup.push(error);}
      try {await probe.dispose();} catch(error) {cleanup.push(error);}
      if(failure&&cleanup.length)throw new AggregateError([failure,...cleanup],failure.message);
      if(failure)throw failure;
      if(cleanup.length)throw new AggregateError(cleanup,"Host Guide return observation cleanup failed.");
      assert.deepEqual(await calls(page),platform==="windows"?["startup"]:["startup","probe_runtime"]);

      await page.reload();
      await land();
      await dismiss.waitFor();
      assert.equal(await notice.count(),0);
      await dismiss.press("Enter");
      await dismiss.waitFor({state:"hidden"});
      assert.deepEqual(await storedCheckpoint(page,scope),opened);
      assert.equal(await notice.count(),0);
      await completeProbe();
      await page.reload();
      await land();
      await link(page,"Resume guided setup").waitFor();
      assert.equal(await dismiss.isVisible(),false);
      assert.equal(await notice.count(),0);
      assert.deepEqual(await storedCheckpoint(page,scope),opened);
      await completeProbe();
      assert.deepEqual(await calls(page),platform==="windows"?["startup"]:["startup","probe_runtime"]);
    } finally {await page.close();}
  }
  console.log("Host Welcome keyboard storage and scope checks passed in Linux, Flatpak, and consentless WSL fixtures");
}

async function verifyHostGuideLessonStorage(newPage,origin,catalog) {
  for (const [platform,sandbox,scope,width] of [
    ["linux","native","linux",600],
    ["linux","flatpak","flatpak-host",1000],
    ["windows","native","wsl2",600]
  ]) {
    const page=await runtimePage(newPage,catalog,platform,{width,height:width<791?480:680},sandbox);
    const first={step:0,skipped:false,finished:false};
    try {
      await page.addInitScript(({scope,platform,first})=>{
        if(platform==="windows")localStorage.setItem("rusty-stack.windows-target.v1","wsl2");
        const key="rusty-stack.guide.v2."+scope;
        if(localStorage.getItem(key)===null)localStorage.setItem(key,JSON.stringify(first));
        const set=Storage.prototype.setItem;
        Storage.prototype.setItem=function(name,bytes){
          if(window.denyLessonSave&&name===key)throw Error("Lesson fixture write denied.");
          return set.call(this,name,bytes);
        };
      },{scope,platform,first});
      const notice=page.locator("#host-guide-storage");
      const recovered="Guide progress is saved on this device again.";
      const messages=()=>page.evaluate(()=>window.lessonSaveMessages);
      const land=async()=>{
        await page.evaluate(()=>window.completeStartup());
        await page.locator("#guide-checkpoint").waitFor({state:"hidden"});
      };
      const finishOrdinaryProbe=async()=>{
        if(platform==="windows")return;
        await button(page,"Detecting…").waitFor();
        await page.evaluate(()=>window.completeProbe());
        await button(page,"CLI detected").waitFor();
      };
      await page.goto(origin+"/#guide");
      await land();
      await page.evaluate(({failure,recovered})=>{
        window.denyLessonSave=true;
        const events=window.lessonSaveMessages=[];
        new MutationObserver(records=>{
          for(const record of records)for(const added of record.addedNodes) {
            if(added.textContent===failure||added.textContent===recovered)events.push(added.textContent);
          }
        }).observe(document.getElementById("announcement"),{childList:true});
      },{failure:guideSaveFailure,recovered});
      await button(page,"Continue").press("Enter");
      const second=lesson(page,"Connect the Rusty Stack CLI");
      await second.waitFor();
      assert.equal(await focused(second),true);
      assert.equal(await notice.textContent(),guideSaveFailure);
      assert.equal(await notice.getAttribute("role"),null);
      assert.equal(await notice.evaluate(node=>node.getBoundingClientRect().width>0&&document.documentElement.scrollWidth<=innerWidth),true);
      const noteBeforeProbe=await notice.elementHandle();
      await finishOrdinaryProbe();
      assert.equal(await noteBeforeProbe.evaluate(node=>node.isConnected&&node===document.querySelector("#host-guide-storage")),true);
      await noteBeforeProbe.dispose();
      assert.equal(await focused(second),true);
      await button(page,"Continue").press("Enter");
      const third=lesson(page,"Check before you change");
      await third.waitFor();
      assert.equal(await focused(third),true);
      assert.equal(await notice.textContent(),guideSaveFailure);
      assert.deepEqual(await messages(),[guideSaveFailure]);
      assert.deepEqual(await storedCheckpoint(page,scope),first);
      await link(page,"Workspace").press("Enter");
      await page.locator("#overview-guide-storage").waitFor();
      await link(page,"Resume guided setup").press("Enter");
      await third.waitFor();
      assert.equal(await notice.textContent(),guideSaveFailure);
      assert.deepEqual(await messages(),[guideSaveFailure]);

      await page.evaluate(()=>{window.denyLessonSave=false;});
      const resultStep=width>=791?2:3;
      if(width>=791) {
        const heading=await third.elementHandle();
        const rail=page.locator('.guide-steps button[data-step="2"]');
        const node=await rail.elementHandle();
        await rail.press("Enter");
        await notice.waitFor({state:"detached"});
        assert.equal(await heading.evaluate(el=>el.isConnected&&el===document.activeElement),true);
        assert.equal(await node.evaluate(el=>el.isConnected),true);
        await heading.dispose();await node.dispose();
      } else {
        await button(page,"Continue").press("Enter");
        await lesson(page,"Install the stack").waitFor();
        assert.equal(await focused(lesson(page,"Install the stack")),true);
        assert.equal(await notice.count(),0);
      }
      assert.equal(await page.locator("#announcement").textContent(),recovered);
      assert.deepEqual(await messages(),[guideSaveFailure,recovered]);
      assert.deepEqual(await storedCheckpoint(page,scope),{...first,step:resultStep});
      assert.deepEqual(await calls(page),platform==="windows"?["startup"]:["startup","probe_runtime"]);
      await page.reload();await land();
      await lesson(page,resultStep===2?"Check before you change":"Install the stack").waitFor();
      assert.equal(await notice.count(),0);
      assert.deepEqual(await storedCheckpoint(page,scope),{...first,step:resultStep});
      if(platform!=="windows")await page.evaluate(()=>window.completeProbe());
    } finally {await page.close();}
  }
  console.log("Host Guide lesson storage warnings and trusted recovery passed in Linux, Flatpak, and consentless WSL fixtures");
}

export async function verifyStableRuntimeViews(newPage,origin,catalog) {
  await verifyGuideStartup(newPage,origin,catalog);
  await verifyHostGuideWelcomeStorage(newPage,origin,catalog);
  await verifyHostGuideLessonStorage(newPage,origin,catalog);
  await verifyRetryOwnership(newPage,origin,catalog);
  await verifyFlatpakGuideStartup(newPage,origin,catalog);
  await verifyGuideStartupFocus(newPage,origin,catalog);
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
    await checkpoint(windows).filter({hasText:"Waiting for Rusty Stack to load your guide progress."}).waitFor();
    assert.equal(await next.getAttribute("aria-disabled"),"true");
    await windows.keyboard.press("Enter");
    assert.equal(await focused(next),true);
    assert.deepEqual(await calls(windows),["startup"],"An early Guide input must not start or review WSL.");
    assert.equal(await storedCheckpoint(windows,"wsl2"),null);
    await windows.evaluate(()=>window.completeStartup());
    await windows.getByText("wsl --list --verbose",{exact:true}).waitFor();
    assert.equal(await focused(next),true);
    assert.equal(await sameRoots(guideRoots),true);
    assert.equal(await next.getAttribute("aria-disabled"),null,"The same Continue becomes available after the WSL checkpoint is known.");
    assert.equal(await windows.locator("#announcement").textContent(),"","No pending startup text remains on consentless WSL after binding.");
    assert.equal((await guidePaint(next)).cursor,"pointer","Ready Guide actions keep the normal affordance.");
    assert.equal(await button(windows,"WSL connection not reviewed").count(),1);
    await next.click();
    await lesson(windows,"Connect the Rusty Stack CLI").waitFor();
    assert.deepEqual(await storedCheckpoint(windows,"wsl2"),{step:1,skipped:false,finished:false});
    assert.deepEqual(await calls(windows),["startup"],"Advancing the Guide never requests WSL approval.");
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
