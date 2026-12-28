// Optional measurement for a disposable, already approved WebDriver session only.
export const DOM_COST_VERSION=2;
const slot="__rustyQaDomCost";

function observeDomCost(mode,catalogSize) {
  const view=document.getElementById("view");
  if (!view || Object.hasOwn(window,"__rustyQaDomCost")) return {status:"unsupported",reason:"initial-view"};
  const pane=document.querySelector(".workbench-scroll");
  const now=performance.now.bind(performance);
  const values=new Map(), handles=[], listeners=[], actions=[];
  const support=Object.create(null);
  let active=null, captured=0, completed=0, invalid=false, overflow=false, missingIdentity=false, unobservedWrites=false;
  const priorRoutes=new Map(), arrivals=[], cleared=[];
  const custody={catalogPointerdown:0,catalogOtherFocus:0,overviewInteraction:0};
  const eventTypes=["click","hashchange","input"];
  const titles={components:"Component library",overview:"Control room"};
  // Weak references do not pin retired DOM. Only the exact 4 Overview roots,
  // 1 catalog root, 4 controls and bounded row roster are compared. No node,
  // text, pointer target or identity token enters the receipt.
  function routeIdentity(route) {
    if (view.childNodes.length>4) return null;
    const roots=Array.from(view.childNodes);
    if (route==="overview") {
      const names=["control-room-head","signal-console","workspace-rack","orientation"];
      if (roots.length!==names.length||!roots.every((node,i)=>node.classList?.contains(names[i]))) return null;
      return {roots,controls:[],rows:[]};
    }
    if (roots.length!==1||!roots[0].classList?.contains("component-library")) return null;
    const shell=roots[0];
    const controls=["catalog-list","catalog-search","catalog-category","library-inspector"].map(id=>{
      const matches=shell.querySelectorAll("#"+id);
      return matches.length===1?matches[0]:null;
    });
    if (controls.some(node=>!node)||new Set(controls).size!==controls.length) return null;
    const roster=controls[0].querySelectorAll("[data-library-row]");
    if (roster.length!==catalogSize) return null;
    const rows=Array.from(roster);
    return {roots,controls,rows};
  }
  function weakIdentity(identity) {
    return Object.fromEntries(Object.entries(identity).map(([name,nodes])=>[name,nodes.map(node=>new WeakRef(node))]));
  }
  function rememberArrival(route,writes) {
    if (arrivals.length>=8) {overflow=true;return;}
    const next=routeIdentity(route);
    if (!next) {missingIdentity=true;return;}
    const previous=priorRoutes.get(route);
    const matches=(refs,nodes)=>refs?.length===nodes.length&&refs.every((ref,i)=>ref.deref()===nodes[i]);
    const relation=name=>!previous?"first":matches(previous[name],next[name])?"retained":"replaced";
    const roots=relation("roots"), controls=route==="components"?relation("controls"):"not-applicable",
      rows=route==="components"?relation("rows"):"not-applicable";
    // A fresh root in the existing renderer requires a witnessed main HTML
    // write. A retained root is allowed zero HTML writes only if its exact
    // reattachment was observed. A fresh row roster likewise needs a list
    // write; exact node identity is not inferred from an absent wrapper call.
    if (roots==="retained"?!matches(writes.reattachPost,next.roots):!matches(writes.mainPost,next.roots)) unobservedWrites=true;
    if (route==="components"&&rows!=="retained"&&
        (writes.rowOwner?.deref()!==next.controls[0]||!matches(writes.rowPost,next.rows))) unobservedWrites=true;
    arrivals.push({route,roots,controls,rows,mainHtmlWrites:writes.main,
      mainReattachments:writes.reattach,catalogRowHtmlWrites:writes.rows});
    priorRoutes.set(route,weakIdentity(next));
  }
  function interaction(event) {
    if (mode!=="product"||event.target===view||!view.contains(event.target)) return;
    const route=location.hash.slice(1);
    let name=null;
    if (route==="components") name=event.type==="pointerdown"?"catalogPointerdown":
      !["catalog-search","catalog-category"].includes(event.target.id)?"catalogOtherFocus":null;
    else if (route==="overview"||!route) name="overviewInteraction";
    if (name && ++custody[name]>128) overflow=true;
  }
  // Distinct observed spans; captured callbacks and wrappers add overhead.
  function add(key,start) {
    const elapsed=now()-start;
    if (!Number.isFinite(elapsed)||elapsed<0) {invalid=true;return;}
    let bucket=values.get(key);
    if (!bucket) values.set(key,bucket=[]);
    if (bucket.length>=128) {overflow=true;return;}
    bucket.push(elapsed);
  }
  function classify(event) {
    if (!event.isTrusted) return null;
    if (event.type==="input") {
      return event.target===document.getElementById("catalog-search")&&location.hash==="#components"?"input":null;
    }
    const route=event.type==="click"?event.target?.closest?.("a[data-route]")?.dataset.route:location.hash.slice(1);
    return Object.hasOwn(titles,route)?event.type+":"+route:null;
  }
  function begin(event) {
    const kind=classify(event);
    if (kind===null) return;
    if (++captured>128) {overflow=true;return;}
    if (active!==null) {invalid=true;return;}
    active={event,kind,start:now(),writes:{main:0,reattach:0,rows:0}};
  }
  function end(event) {
    if (active?.event!==event) return;
    const {kind,start,writes}=active;
    add("event/"+kind,start);
    active=null;
    completed++;
    // Read the witnesses after closing the span. Never keep actual field text.
    let witness="";
    if (kind.startsWith("hashchange:")) {
      const route=kind.slice("hashchange:".length);
      if (document.getElementById("page-title")?.textContent!==titles[route] || document.activeElement!==view) invalid=true;
      if (mode==="product") rememberArrival(route,writes);
    } else if (kind==="input") {
      const target=event.target;
      if (target.value==="rocm") {
        witness="filtered";
        if (mode==="product" && document.querySelectorAll("#catalog-list .component:not([hidden])").length!==2) invalid=true;
      } else if (target.value==="") {
        witness="cleared";
        if (mode==="product") {
          if (document.querySelectorAll("#catalog-list .component:not([hidden])").length!==catalogSize) invalid=true;
          if (cleared.length>=4) overflow=true;
          else cleared.push({neutral:target.value===""&&document.getElementById("catalog-category")?.value===""&&
            !view.querySelector("#catalog-list input:checked,[data-library-open][aria-expanded=true]")});
        }
      } else witness="partial";
    }
    actions.push(kind+(witness?":"+witness:""));
  }
  function wrap(label,object,property,kind,scoped) {
    let owner=object,desc;
    while (owner && !(desc=Object.getOwnPropertyDescriptor(owner,property))) owner=Object.getPrototypeOf(owner);
    if (!desc?.configurable || typeof desc[kind]!=="function") {support[label]="not-patchable";return;}
    const original=desc[kind];
    const wrapped=function(...args) {
      const context=active;
      if (!context || !scoped(this)) return Reflect.apply(original,this,args);
      const start=now();
      const result=Reflect.apply(original,this,args);
      add("operation/"+context.kind+"/"+label,start);
      if (mode==="product"&&context.kind.startsWith("hashchange:")) {
        const writes=context.writes;
        // Only a successful call's actual postimage may witness an arrival.
        // References are bounded before allocation and never retain detached nodes.
        const weak=nodes=>Array.from(nodes,node=>new WeakRef(node));
        if (label==="innerHTML"&&this===view) {
          writes.main++;
          writes.mainPost=this.childNodes.length<=4?weak(this.childNodes):null;
        }
        if (label==="innerHTML"&&this.id==="catalog-list") {
          writes.rows++;
          const rows=this.querySelectorAll("[data-library-row]");
          writes.rowOwner=new WeakRef(this);
          writes.rowPost=rows.length===catalogSize?weak(rows):null;
        }
        if (label==="mainReplaceChildren"&&this===view) {
          writes.reattach++;
          writes.reattachPost=args.length<=4&&args.length===this.childNodes.length&&
            args.every((node,i)=>node===this.childNodes[i])?weak(this.childNodes):null;
        }
      }
      return result;
    };
    Object.defineProperty(owner,property,{...desc,[kind]:wrapped});
    handles.push({owner,property,desc});
    support[label]="installed";
  }
  function dispose() {
    let restored=true;
    for (const [type,fn,capture] of listeners) window.removeEventListener(type,fn,capture);
    listeners.length=0;
    for (const {owner,property,desc} of handles.reverse()) {
      try {
        Object.defineProperty(owner,property,desc);
        const next=Object.getOwnPropertyDescriptor(owner,property);
        if (!next || Object.keys(desc).some(key=>next[key]!==desc[key])) restored=false;
      } catch {restored=false;}
    }
    handles.length=0;
    active=null;
    priorRoutes.clear();
    delete window.__rustyQaDomCost;
    return restored&&!Object.hasOwn(window,"__rustyQaDomCost");
  }
  function snapshot() {
    const expected=Array.from({length:4},()=>[
      "click:components","hashchange:components",
      "input:partial","input:partial","input:partial","input:filtered","input:cleared",
      "click:overview","hashchange:overview"
    ]).flat();
    const valid=captured===expected.length && completed===expected.length && active===null &&
      actions.length===expected.length && actions.every((event,i)=>event===expected[i]);
    const calls=label=>[...values.entries()].reduce((sum,[key,elapsed])=>
      sum+(key.startsWith("operation/")&&key.endsWith("/"+label)?elapsed.length:0),0);
    const count=candidate=>actions.filter(key=>key.startsWith(candidate)).length;
    const proof={captureCount:captured,bubbleCount:completed,routeClicks:count("click:"),
      routeArrivals:count("hashchange:"),inputs:count("input:"),filtered:count("input:filtered"),cleared:count("input:cleared")};
    const routeRetention=mode==="product"?{arrivals,cleared,custody}:null;
    if (overflow || invalid || !valid || missingIdentity || (mode==="product"&&(arrivals.length!==8||cleared.length!==4))) {
      return {status:"incomplete",reason:overflow?"bounded-cap":missingIdentity?"route-identity-unverified":"trusted-workload-or-witness",proof,support,routeRetention};
    }
    if (calls("mainFocus")<8 || unobservedWrites) {
      return {status:"unsupported",reason:"required-page-world-hooks-not-observed",proof,support,routeRetention};
    }
    const distributions=Object.fromEntries([...values].map(([category,samples])=>{
      const ordered=samples.slice().sort((a,b)=>a-b);
      const q=p=>ordered[Math.ceil(p*ordered.length)-1];
      return [category,{count:ordered.length,zeros:ordered.filter(value=>value===0).length,
        medianMs:q(.5),p95Ms:q(.95),maxMs:ordered.at(-1)}];
    }));
    return {status:"observed",proof,support,routeRetention,distributions};
  }
  try {
    if (mode==="product") {
      const initial=routeIdentity("overview");
      if (!initial||typeof WeakRef!=="function") return {status:"unsupported",reason:"initial-route-identity-unverified"};
      priorRoutes.set("overview",weakIdentity(initial));
    }
    const mainOrCatalog=receiver=>receiver===view ||
      (["catalog-empty","catalog-list","catalog-status"].includes(receiver?.id)&&view.contains(receiver));
    wrap("innerHTML",view,"innerHTML","set",mainOrCatalog);
    wrap("insertAdjacentHTML",view,"insertAdjacentHTML","value",mainOrCatalog);
    wrap("mainFocus",view,"focus","value",receiver=>receiver===view);
    if (mode==="product") wrap("mainReplaceChildren",view,"replaceChildren","value",receiver=>receiver===view);
    if (pane) wrap("paneScrollTop",pane,"scrollTop","set",receiver=>receiver===pane);
    else support.paneScrollTop="not-applicable";
    wrap("windowScrollTo",window,"scrollTo","value",receiver=>receiver===window);
    const required=["innerHTML","insertAdjacentHTML","mainFocus",...(mode==="product"?["mainReplaceChildren"]:[])];
    if (required.some(label=>support[label]!=="installed")) {
      return {status:"unsupported",reason:"standard-descriptor-not-patchable",support,cleaned:dispose()};
    }
    Object.defineProperty(window,"__rustyQaDomCost",{value:{snapshot,dispose},configurable:true});
    for (const type of eventTypes) {
      window.addEventListener(type,begin,{capture:true,passive:true});
      listeners.push([type,begin,true]);
      // The app's hashchange listener is registered first in the target's
      // non-capture phase. For bubbling click/input, this is the trailing Window listener.
      window.addEventListener(type,end,{passive:true});
      listeners.push([type,end,false]);
    }
    if (mode==="product") for (const type of ["pointerdown","focusin"]) {
      window.addEventListener(type,interaction,{capture:true,passive:true});
      listeners.push([type,interaction,true]);
    }
    return {status:"ready"};
  } catch {return {status:"unsupported",reason:"observer-installation-failed",cleaned:dispose()};}
}

export function installDomCost(mode,catalogSize) {
  if (!["product","minimal"].includes(mode)||!Number.isInteger(catalogSize)||catalogSize<0||catalogSize>256||(mode==="product"&&catalogSize===0)) {
    throw new TypeError("Invalid DOM-cost fixture parameters");
  }
  return "return ("+observeDomCost.toString()+")("+JSON.stringify(mode)+","+catalogSize+");";
}
export const readDomCost="return window."+slot+"?.snapshot() ?? null;";
export const removeDomCost="return window."+slot+"?.dispose() ?? false;";

export async function runDomCostDiagnostic({open,prepare,execute,workload,close,catalogSize}) {
  const samples={};
  for (const mode of ["product","minimal"]) {
    let installation="not-attempted";
    try {
      const session=await open();
      await prepare(mode,session);
      installation="unknown";
      const probe=await execute(installDomCost(mode,catalogSize));
      if (probe?.status==="ready") installation="installed";
      else if (probe?.status==="unsupported" && probe.cleaned!==false) installation="not-installed";
      if (installation!=="installed") {
        samples[mode]=probe?.status==="unsupported"
          ? probe : {status:"incomplete",reason:"observer-not-ready"};
      } else {
        await workload();
        samples[mode]=await execute(readDomCost)??{status:"incomplete",reason:"observer-not-readable"};
      }
    } catch {samples[mode]={status:"incomplete",reason:"native-workload-or-session-failed"};}
    finally {
      if (installation==="installed" || installation==="unknown") {
        try {
          if (!await execute(removeDomCost)) samples[mode]={status:"incomplete",reason:"observer-cleanup-not-verified"};
        } catch {samples[mode]={status:"incomplete",reason:"observer-cleanup-not-verified"};}
      }
      // Always dispose the fresh WebDriver session, even if restoration failed.
      await close();
    }
  }
  return {schemaVersion:DOM_COST_VERSION,
    status:Object.values(samples).every(sample=>sample.status==="observed")?"observed":"incomplete",
    mode:"fresh, instrumented native WebDriver sessions; not used by the frame gate",
    limitations:"Listener brackets include synchronous dispatch and instrumentation, not just app CPU. Commit is separate from click. Wrapped operations can trigger synchronous style/layout, not measured separately. No measurements of async work, paint, compositing, GPU or presentation. Timers can be coarse; zero is not free.",
    samples};
}
