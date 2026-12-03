// Opt-in diagnostic for the already-owned, disposable packaged WebKit session.
// No production hooks, startup observers, geometry polling, or idle timers.
const chambers={
  overview:[".signal-console",".workspace-rack"],
  components:[".library-layout"]
};
const modeOrder=[["normal","ink-muted","layout-fence"],["layout-fence","ink-muted","normal"]];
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

function setPaintMask(selectors) {
  if (window.__rustyQaContentInk) return false;
  // An inline stylesheet is not part of the package CSP. Use the same
  // authenticated, same-document app stylesheet as the existing QA ablation.
  const sheet=[...document.styleSheets].find(item=>item.href?.endsWith("/app.css"));
  if (!sheet) return false;
  const rules=[];
  window.__rustyQaContentInk={sheet,rules};
  for (const selector of selectors) {
    const index=sheet.insertRule("#view "+selector+"{opacity:0 !important}",sheet.cssRules.length);
    rules.push(sheet.cssRules[index]);
  }
  return rules.length===selectors.length;
}

function cleanupProbe() {
  const witness=window.__rustyQaRenderIsolation;
  witness?.stop();
  const style=window.__rustyQaContentInk;
  if (style) {
    const {sheet,rules}=style;
    for (let i=sheet.cssRules.length-1;i>=0;i--) {
      if (rules.includes(sheet.cssRules[i])) sheet.deleteRule(i);
    }
    if ([...sheet.cssRules].some(rule=>rules.includes(rule))) return false;
    delete window.__rustyQaContentInk;
  }
  return !window.__rustyQaRenderIsolation && !window.__rustyQaContentInk;
}

function observeTrustedWork(catalogSize,fence) {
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

export function layoutSummary(ms) {
  if (!Array.isArray(ms)||!ms.length||ms.length>20||
      ms.some(value=>!Number.isFinite(value)||value<0)) return null;
  const sample=ms.slice().sort((a,b)=>a-b);
  const q=p=>sample[Math.ceil(p*sample.length)-1];
  return {count:sample.length,zero:sample.filter(n=>n===0).length,p50:q(.5),p95:q(.95),max:sample.at(-1)};
}

export async function runRenderIsolation({open,close,prepare,execute,navigate,sample,catalogSize}) {
  const samples=[];
  let matchedLayout;
  const gather=async()=>{
    await navigate("components","Component library");
    const components=await execute(inject(getGeometry,"components",chambers.components));
    await navigate("overview","Control room");
    const overview=await execute(inject(getGeometry,"overview",chambers.overview));
    return {components,overview};
  };
  for (const order of modeOrder) {
    for (const mode of order) {
      let session,step="open";
      let result={mode,status:"incomplete",step};
      try {
        session=await open();
        await prepare(session);
        step="geometry";
        const baseline=await gather();
        if (mode==="ink-muted" && !await execute(inject(setPaintMask,Object.values(chambers).flat()))) {
          throw Error("QA stylesheet not applied to the packaged document");
        }
        const observed=await gather();
        if (!Object.keys(chambers).every(route=>sameLayout(baseline[route],observed[route],mode==="ink-muted"))) {
          throw Error("QA condition changed geometry or was not applied");
        }
        const signature=JSON.stringify(Object.keys(chambers).map(route=>baseline[route].layout));
        matchedLayout??=signature;
        if (signature!==matchedLayout) throw Error("native viewport or geometry changed between trials");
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
          frameOnly:trace.percentilesMs,active:trace.phaseTrace.fullWorkload,
          first180EventCoverage:trace.phaseTrace.first180EventCoverage,
          first180TimeCoverage:trace.phaseTrace.first180TimeCoverage,
          perEvent:trace.phaseTrace.perEventAdjacentIntervals,layout};
      } catch {
        result={mode,status:"incomplete",step};
      } finally {
        if (session) {
          try {
            const clean=await execute(inject(cleanupProbe));
            if (!clean) result={mode,status:"incomplete",step:"cleanup"};
          } catch { result={mode,status:"incomplete",step:"cleanup"}; }
        }
        // Also close partially prepared sessions. No QA style or listeners
        // survive into acceptance or any ordinary app session.
        await close();
      }
      samples.push(result);
    }
  }
  return {schemaVersion:1,status:samples.every(row=>row.status==="observed")?"observed":"incomplete",
    scope:"optional installed WebKit rendering diagnostic; not a frame gate",
    limitations:"Opacity retains measured geometry but can alter visibility culling, layer allocation, painting and compositing together. A post-event geometry read may force style/layout or hit a cache; timers are coarse. Neither proves actual presentation or GPU execution.",
    samples};
}
