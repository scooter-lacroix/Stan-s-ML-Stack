// Opt-in diagnostic for the already-owned, disposable packaged WebKit session.
// No production hooks, startup observers, geometry polling, or idle timers.
const chambers={
  overview:[".signal-console",".workspace-rack"],
  components:[".library-layout"]
};
// Reuse the two original normal references; pair each next to its shell
// case and reverse both the condition order and the old paint/layout order.
const modeOrder=[
  ["normal","shell-layout","ink-muted","layout-fence"],
  ["layout-fence","ink-muted","shell-layout","normal"]
];
const inject=(fn,...args)=>"return ("+fn.toString()+")("+args.map(v=>JSON.stringify(v)).join(",")+");";

function getGeometry(route,selectors) {
  if (location.hash!=="#"+route) return null;
  const view=document.getElementById("view");
  const pane=document.querySelector(".workbench-scroll");
  const controls=route==="components"?[document.getElementById("catalog-search")]:[];
  const targets=selectors.map(selector=>view.querySelector(selector));
  if ([...targets,...controls,view,pane].some(node=>!node)) return null;
  const rect=node=>{
    const {x,y,width,height}=node.getBoundingClientRect();
    return [x,y,width,height];
  };
  return {
    layout:[innerWidth,innerHeight,pane.clientWidth,pane.clientHeight,pane.scrollWidth,pane.scrollHeight,
      ...[view,...targets,...controls].map(rect)],
    opacity:targets.map(node=>getComputedStyle(node).opacity)
  };
}

// Only qualify a known bounded desktop grid item, not a mobile page or
// a future .workbench with a different role. These reads occur off-sample.
function getShellGeometry() {
  if (!matchMedia("(min-width:791px)").matches) return null;
  const shell=document.querySelector(".shell");
  const track=document.querySelector(".shell > .workbench");
  const pane=document.querySelector(".shell > .workbench > .workbench-scroll");
  const view=document.getElementById("view");
  if (!shell || !track || !pane || track.parentElement!==shell || pane.parentElement!==track ||
      view?.parentElement!==pane ||
      document.querySelectorAll(".workbench").length!==1 ||
      getComputedStyle(shell).display!=="grid" || getComputedStyle(pane).overflowY!=="auto") return null;
  const box=node=>{
    const {x,y,width,height}=node.getBoundingClientRect();
    return [x,y,width,height];
  };
  const shellBox=box(shell), trackBox=box(track), paneBox=box(pane);
  if (!(trackBox[2]>0 && trackBox[3]>0 && paneBox[2]>0 && paneBox[3]>0) ||
      Math.abs(shellBox[3]-innerHeight)>1 || Math.abs(trackBox[3]-paneBox[3])>1 ||
      Math.abs(trackBox[1]+trackBox[3]-shellBox[1]-shellBox[3])>1) return null;
  const containment=getComputedStyle(track).contain.split(/\s+/).sort().join(" ");
  return {containment,layout:[...shellBox,...trackBox,...paneBox,pane.clientWidth,pane.clientHeight,pane.scrollHeight]};
}

function setRenderStyle(mode,selectors) {
  if (window.__rustyQaRenderStyles) return false;
  // Use only the one same-document compiled app stylesheet; no new inline
  // sheet, permissive CSP, debugger flags or runtime hooks are needed.
  const expected=new URL("./app.css",document.baseURI).href;
  const matches=[...document.styleSheets].filter(item=>item.href===expected);
  if (matches.length!==1 || matches[0].disabled) return false;
  const [sheet]=matches, rules=[], before=sheet.cssRules.length;
  window.__rustyQaRenderStyles={sheet,rules,before};
  const additions=mode==="shell-layout"?
    ["@media (min-width:791px){.workbench{contain:size layout}}"]:
    selectors.map(selector=>"#view "+selector+"{opacity:0 !important}");
  for (const css of additions) {
    const index=sheet.insertRule(css,sheet.cssRules.length);
    rules.push(sheet.cssRules[index]);
  }
  if (mode==="shell-layout") {
    const media=rules[0];
    const inner=media?.cssRules?.[0];
    return media?.conditionText?.replace(/\s+/g,"")==="(min-width:791px)" &&
      media.cssRules.length===1 && inner?.selectorText===".workbench" &&
      inner.style.getPropertyValue("contain").split(/\s+/).sort().join(" ")==="layout size";
  }
  return rules.length===selectors.length;
}

function cleanupProbe() {
  const witness=window.__rustyQaRenderIsolation;
  witness?.stop();
  const style=window.__rustyQaRenderStyles;
  if (style) {
    const {sheet,rules,before}=style;
    for (let i=sheet.cssRules.length-1;i>=0;i--) {
      if (rules.includes(sheet.cssRules[i])) sheet.deleteRule(i);
    }
    // Known object references only: never delete an unrelated rule or
    // claim restoration if the original sheet size was not recovered.
    if (sheet.cssRules.length!==before || [...sheet.cssRules].some(rule=>rules.includes(rule))) return false;
    delete window.__rustyQaRenderStyles;
  }
  return !window.__rustyQaRenderIsolation && !window.__rustyQaRenderStyles;
}

export function observeTrustedWork(catalogSize,fence) {
  if (window.__rustyQaRenderIsolation) return false;
  const abort=new AbortController();
  const proof={components:0,overview:0,inputs:0,filtered:0,cleared:0};
  const reads={components:[],overview:[],input:[]};
  let invalid=false;
  function layout(phase,node) {
    if (!fence) return;
    const values=reads[phase];
    if (!node || values.length===20) { invalid=true; return; }
    const before=performance.now();
    // A layout-dependent read can make deferred style/layout synchronous.
    // It may also be a cache hit. Never run this in the cadence control.
    const width=node.getBoundingClientRect().width;
    const elapsed=performance.now()-before;
    if (!Number.isFinite(elapsed)||elapsed<0||!(width>0)) invalid=true;
    else values.push(elapsed);
  }
  function arrived(event) {
    if (!event.isTrusted) return;
    const phase=location.hash.slice(1);
    const title=phase==="components"?"Component library":phase==="overview"?"Control room":"";
    if (!title || document.activeElement.id!=="view" ||
        document.getElementById("page-title")?.textContent!==title) { invalid=true; return; }
    proof[phase]++;
    layout(phase,document.querySelector(phase==="components"?"#catalog-list":".signal-console"));
  }
  function typed(event) {
    if (!event.isTrusted || location.hash!=="#components" || event.target.id!=="catalog-search") return;
    proof.inputs++;
    const field=event.target;
    let expected;
    if (field.value==="rocm") { proof.filtered++;expected=2; }
    if (field.value==="") { proof.cleared++;expected=catalogSize; }
    if (expected!==undefined &&
        document.querySelectorAll("#catalog-list .component:not([hidden])").length!==expected) invalid=true;
    layout("input",document.getElementById("catalog-list"));
  }
  window.__rustyQaRenderIsolation={
    stop(){
      abort.abort();
      delete window.__rustyQaRenderIsolation;
      const exact=proof.components===4&&proof.overview===4&&proof.inputs===20&&proof.filtered===4&&proof.cleared===4;
      return {ok:exact&&!invalid,proof,reads};
    }
  };
  window.addEventListener("hashchange",arrived,{passive:true,signal:abort.signal});
  window.addEventListener("input",typed,{passive:true,signal:abort.signal});
  return true;
}

export function sameLayout(reference,actual,masked) {
  return !!reference && !!actual && Array.isArray(reference.opacity) &&
    reference.opacity.length>0 && reference.opacity.every(opacity=>opacity==="1") &&
    Array.isArray(actual.opacity) && actual.opacity.length===reference.opacity.length &&
    Array.isArray(reference.layout) && reference.layout.length>0 &&
    actual.opacity.every(opacity=>opacity===(masked?"0":"1")) &&
    JSON.stringify(reference.layout)===JSON.stringify(actual.layout);
}

function sameShell(reference,actual,contained) {
  return reference?.containment==="none" &&
    actual?.containment===(contained?"layout size":"none") &&
    Array.isArray(reference.layout) && reference.layout.length===15 &&
    Array.isArray(actual.layout) && actual.layout.length===15 &&
    reference.layout.every((n,i)=>Number.isFinite(n)&&n===actual.layout[i]);
}

function observedActive(row) {
  if (row?.status!=="observed" || !Number.isSafeInteger(row.active?.count) || row.active.count<1) return null;
  const {p50,p95,p99,max}=row.active.percentilesMs??{};
  if (![p50,p95,p99,max].every(Number.isFinite) || p50<0 || p95<p50 || p99<p95 || max<p99) return null;
  return {count:row.active.count,p95,p99,max};
}

function summarizePair(samples,order) {
  const pair=order.filter(mode=>mode==="normal"||mode==="shell-layout");
  const normal=observedActive(samples.find(row=>row.mode==="normal"));
  const contained=observedActive(samples.find(row=>row.mode==="shell-layout"));
  if (!normal || !contained) return {order:pair,status:"incomplete"};
  return {order:pair,status:"observed",normal,contained,deltaMs:{
    p95:contained.p95-normal.p95,p99:contained.p99-normal.p99,max:contained.max-normal.max}};
}

export function layoutSummary(ms) {
  if (!Array.isArray(ms)||!ms.length||ms.length>20||
      ms.some(value=>!Number.isFinite(value)||value<0)) return null;
  const sample=ms.slice().sort((a,b)=>a-b);
  const q=p=>sample[Math.ceil(p*sample.length)-1];
  return {count:sample.length,zero:sample.filter(n=>n===0).length,p50:q(.5),p95:q(.95),max:sample.at(-1)};
}

export async function runRenderIsolation({open,close,prepare,execute,navigate,sample,catalogSize}) {
  const samples=[], shellPairs=[];
  let matchedLayout, matchedShell;
  const gather=async paired=>{
    await navigate("components","Component library");
    const components=await execute(inject(getGeometry,"components",chambers.components));
    const componentsShell=paired?await execute(inject(getShellGeometry)):null;
    await navigate("overview","Control room");
    const overview=await execute(inject(getGeometry,"overview",chambers.overview));
    const overviewShell=paired?await execute(inject(getShellGeometry)):null;
    return {components,overview,shell:[componentsShell,overviewShell]};
  };
  for (const order of modeOrder) {
    const group=[];
    for (const mode of order) {
      let session, reference, step="open", restoreShell=false;
      const shellCase=mode==="shell-layout";
      const paired=shellCase||mode==="normal";
      let result={mode,status:"incomplete",step};
      try {
        session=await open();
        await prepare(session);
        step="geometry";
        const baseline=await gather(paired);
        if (paired && !baseline.shell.every(info=>sameShell(info,info,false))) {
          step="shell-contract";
          throw Error("The packaged desktop shell no longer matches the measured surface");
        }
        if (mode==="ink-muted"||shellCase) {
          step="rule";
          restoreShell=shellCase;
          if (!await execute(inject(setRenderStyle,mode,Object.values(chambers).flat()))) {
            throw Error("QA stylesheet condition not applied to the exact packaged document");
          }
        }
        step="geometry";
        const observed=await gather(paired);
        if (!Object.keys(chambers).every(route=>sameLayout(baseline[route],observed[route],mode==="ink-muted"))) {
          throw Error("QA condition changed geometry or was not applied");
        }
        const signature=JSON.stringify(Object.keys(chambers).map(route=>baseline[route].layout));
        if (matchedLayout!==undefined && signature!==matchedLayout) throw Error("native viewport or geometry changed between trials");
        const shellSignature=paired?JSON.stringify(baseline.shell.map(info=>info.layout)):null;
        if (paired && (!baseline.shell.every((info,i)=>sameShell(info,observed.shell[i],shellCase)) ||
            (matchedShell!==undefined && matchedShell!==shellSignature))) {
          step="shell-contract";
          throw Error("The packaged viewport, scroll extent or containment differs");
        }
        // Only a qualified sample may supply the cross-trial reference.
        step="trusted-workload";
        if (!await execute(inject(observeTrustedWork,catalogSize,mode==="layout-fence"))) throw Error("QA witness reuse");
        const trace=await sample(session);
        const observation=await execute("return window.__rustyQaRenderIsolation?.stop() ?? null;");
        if (!observation?.ok) throw Error("incomplete trusted workload");
        step="sample";
        if (trace.processSampleCount!==0 || !trace.phaseTrace?.fullWorkload) throw Error("unexpected sampling scope");
        const layout=Object.fromEntries(Object.entries(observation.reads).map(([phase,values])=>[phase,layoutSummary(values)]));
        if (mode==="layout-fence" &&
            (layout.components?.count!==4 || layout.overview?.count!==4 || layout.input?.count!==20)) {
          throw Error("incomplete layout fence");
        }
        result={mode,status:"observed",geometryUnchanged:true,workload:observation.proof,
          ...(paired?{shell:{scope:".shell > .workbench",geometryUnchanged:true,
            containment:observed.shell[0].containment,components:observed.shell[0].layout,overview:observed.shell[1].layout}}:{}),
          frameOnly:trace.percentilesMs,active:trace.phaseTrace.fullWorkload,
          first180EventCoverage:trace.phaseTrace.first180EventCoverage,
          first180TimeCoverage:trace.phaseTrace.first180TimeCoverage,
          perEvent:trace.phaseTrace.perEventAdjacentIntervals,layout};
        if (paired && !observedActive(result)) throw Error("unusable active frame summary");
        reference={signature,shellSignature};
      } catch {
        result={mode,status:"incomplete",step};
      } finally {
        if (session) {
          try {
            const clean=await execute(inject(cleanupProbe));
            const restored=!restoreShell || (await execute(inject(getShellGeometry)))?.containment==="none";
            if (!clean || !restored) result={mode,status:"incomplete",step:"cleanup"};
            else if (result.status==="observed" && restoreShell) result.shell.restored=true;
          } catch { result={mode,status:"incomplete",step:"cleanup"}; }
          // Also close partially prepared sessions. No QA style or listeners
          // survive into acceptance or any ordinary app session.
          await close();
        }
      }
      if (result.status==="observed") {
        matchedLayout??=reference.signature;
        if (paired) matchedShell??=reference.shellSignature;
      }
      samples.push(result);
      group.push(result);
    }
    shellPairs.push(summarizePair(group,order));
  }
  return {schemaVersion:2,status:samples.every(row=>row.status==="observed")?"observed":"incomplete",
    scope:"optional installed WebKit rendering diagnostic; not a frame gate",
    limitations:"Opacity retains measured geometry but can alter rendering at multiple levels. A post-event geometry read may force style/layout or hit a cache. Shell pairs measure scoped WebKit animation callbacks, not layout CPU, process memory, GPU execution or physical presentation.",
    shellPairs,samples};
}
