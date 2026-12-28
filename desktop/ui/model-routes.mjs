// The workstation does not load Model or runtime controllers, styles,
// metadata or native listeners until an inference destination is opened.
import {inferenceCleanupInstruction,inferenceRestartInstruction} from "./workbench.mjs";
import {decodeContextHint,decodeOptimizationHint,createOptimizationHandoff,supportsOptimizationHandoff} from "./model-context-handoff.mjs";

const titles=Object.freeze({models:"Model library",marketplace:"Model marketplace",services:"Inference services",
  playground:"Playground",tuning:"Benchmark & Tune"});
const models=route=>route==="models"||route==="marketplace";
const handle=value=>typeof value==="string"&&/^gguf-[a-f0-9]{64}$/.test(value);
export function createModelRoutes({view,invoke,announce,channel,navigate,launchContext,changed,catalogActivitySettled}) {
  const styles=new Map(),optimization=createOptimizationHandoff();
  let catalog=null,catalogLoad=null,runtime=null,runtimeLoad=null;
  let active=null,mounted=null,platform=null,sandbox=null,context=null,note=null,choice=null;
  const includes=route=>Object.hasOwn(titles,route);
  function style(name) {
    if(!styles.has(name)) {
      const loading=new Promise((resolve,reject)=>{
        const link=document.createElement("link");
        link.rel="stylesheet";link.href="./"+name;
        link.onload=()=>resolve();
        link.onerror=()=>{link.remove();styles.delete(name);reject(Error("Styles unavailable"));};
        document.head.append(link);
      });
      styles.set(name,loading);
    }
    return styles.get(name);
  }
  const ownsLibrary=()=>active==="models"&&mounted==="models"&&location.hash==="#models";
  function choose({handle:value,contextHint:rawHint}) {
    if(!ownsLibrary()||!handle(value)) return;
    const next=launchContext();
    if(next?.enabled!==true||!next.scope||next.restartRequired||next.cleanupPending) return;
    const contextHint=rawHint===undefined?null:decodeContextHint(rawHint);
    if(rawHint!==undefined&&(!contextHint||contextHint.handle!==value||next.scope!=="linux"||next.blocked)){
      announce("The context choice could not be carried to Services on this target. Nothing was changed.");return;
    }
    choice={value,contextHint,scope:next.scope,targetLabel:next.targetLabel};
    navigate("services");
  }
  // Carry one hint across loading and same-view retries, not route departure.
  function takeChoice() {
    if(active!=="services"||!choice)return null;
    const selected=choice,current=launchContext();
    choice=null;
    if(selected.optimizationHint){
      if(location.hash!=="#services")return null;
      return {optimizationHint:selected.optimizationHint,retired:selected.retired||
        !supportsOptimizationHandoff(current)||current.blocked||current.scope!==selected.scope||
        current.targetLabel!==selected.targetLabel};
    }
    return location.hash==="#services"&&current?.enabled===true&&!current.restartRequired&&!current.cleanupPending&&current.scope===selected.scope&&
      current.targetLabel===selected.targetLabel?
      selected.contextHint&&!current.blocked?{handle:selected.value,contextHint:selected.contextHint}:selected.value:null;
  }
  const ownsRuntime=route=>active===route&&mounted===route&&location.hash==="#"+route;
  function chooseOptimization(hint,source="models") {
    if(source==="models"?!ownsLibrary():source!=="services"||!ownsRuntime("services"))return;
    if(!optimization.offer(hint,launchContext())){
      announce("Finish the current workstation operation before choosing this model for optimization. Nothing was started.");return;
    }
    choice=null;
    try{
      navigate("tuning");
      if(location.hash!=="#tuning")optimization.clear();
    }catch(error){optimization.clear();throw error;}
  }
  // A deliberate Tune recovery transfers no execution or file-check authority.
  // Services must re-read the exact owned metadata, and review launch normally.
  function reviewOptimizationSetup(raw) {
    if(!ownsRuntime("tuning"))return;
    const next=launchContext(),hint=decodeOptimizationHint(raw);
    if(!hint||!supportsOptimizationHandoff(next)||next.blocked)return;
    choice={optimizationHint:hint,retired:false,scope:next.scope,targetLabel:next.targetLabel};
    try{
      navigate("services");
      if(location.hash!=="#services")choice=null;
    }catch(error){choice=null;throw error;}
  }
  function takeOptimization() {
    return optimization.take(active==="tuning"&&location.hash==="#tuning"?"tuning":null,launchContext());
  }
  function localComparisonSupported(settings) {
    return platform==="linux"&&sandbox==="native"&&settings?.scope==="linux"&&
      settings.enabled===true&&settings.installSupported===true&&!settings.blocked&&!settings.restartRequired&&!settings.cleanupPending;
  }
  function loadModel() {
    catalogLoad??=Promise.all([import("./model-catalog.mjs"),style("model-catalog.css")]).then(([mod])=>
      catalog=mod.createModelCatalog({invoke,channel,announce,launchModel:choose,optimizeModel:chooseOptimization,openLibrary:()=>navigate("models"),
         onActivitySettled:()=>{
           // The catalog itself paints file-check completion. Recheck the
           // actual current workstation guard after that operation settles,
           // even when the enclosing Models route does not render again.
           if(ownsLibrary())catalog.setLocalComparisonAvailable(localComparisonSupported(launchContext()));
           catalogActivitySettled?.();
         }})).catch(error=>{catalogLoad=null;throw error;});
    return catalogLoad;
  }
  function loadRuntime() {
    runtimeLoad??=import("./inference-session-routes.mjs").then(mod=>runtime=mod.createInferenceSessionRoutes({
      view,invoke,announce,channel,changed,style,reviewOptimizationSetup,
      reviewStoppedOptimization:hint=>chooseOptimization(hint,"services")
    })).catch(error=>{runtimeLoad=null;throw error;});
    return runtimeLoad;
  }
  function describeModels() {
    const text=sandbox==="flatpak"?(active==="marketplace"?
      "This Flatpak is offline by design. You can verify files already in its private library; use the native Linux package for online discovery.":
      "This library belongs to the Flatpak. Online discovery and downloads are not available in this offline package."):
      platform==="windows"?"Model files belong to this Windows app, not to a WSL distribution.":"";
    if(!text){note?.remove();note=null;return;}
    if(!note){note=document.createElement("p");note.className="model-target-note";view.querySelector(".model-catalog")?.prepend(note);}
    if(note.textContent!==text)note.textContent=text;
  }
  function mount(route) {
    if(active!==route)return;
    if(models(route)) {
      catalog.setLaunchAvailability(context?.scope?context.enabled===true&&!context.restartRequired&&!context.cleanupPending:null,ownsLibrary(),
        context?.restartRequired?inferenceRestartInstruction:context?.cleanupPending?inferenceCleanupInstruction:"");
      catalog.setStarterAvailable(context?.scope==="linux"&&context.installSupported===true);
      catalog.setOptimizationAvailable(supportsOptimizationHandoff(context));
      catalog.setLocalComparisonAvailable(localComparisonSupported(context));
      catalog.setHistoryAvailable(context?.scope==="linux"&&context.enabled===true&&context.installSupported===true&&
        !context.restartRequired&&!context.cleanupPending);
      if(mounted!==route){catalog.mount(view,route);mounted=route;note=null;}
      describeModels();
      return;
    }
    mounted=route;
    runtime.show(route,context,route==="services"?takeChoice:route==="tuning"?takeOptimization:null);
  }
  function unmount() {
    if(!active)return;
    if(models(active))catalog?.unmount();
    else runtime?.leave();
    active=null;mounted=null;note=null;
  }
  function leave(route) {
    choice=null;optimization.clear();
    runtime?.leaveForSetup(route,launchContext);
    unmount();
  }
  function show(route,os,box,settings) {
    // The shell's state.view is updated by hashchange, after navigate has
    // set the destination hash. An intervening render of this same mounted
    // Library must not discard its pending choice. Any observed real hash
    // departure or unrelated route does discard it.
    const awaitingOptimization=location.hash==="#tuning"&&
      (route==="tuning"||route==="models"&&active==="models"&&mounted==="models"||
        route==="services"&&active==="services"&&mounted==="services");
    optimization.reconcile(awaitingOptimization?"tuning":null,settings);
    const awaitingSetup=location.hash==="#services"&&
      (route==="services"||route==="tuning"&&active==="tuning"&&mounted==="tuning");
    if(choice?.optimizationHint){
      if(!awaitingSetup)choice=null;
      else if(!supportsOptimizationHandoff(settings)||settings.blocked||
        choice.scope!==settings?.scope||choice.targetLabel!==settings?.targetLabel)choice.retired=true;
    }else if(choice&&(choice.scope!==settings?.scope||choice.targetLabel!==settings?.targetLabel)) {
      choice=null;
      announce("The selected model was not sent to a different execution target.");
    }
    if(models(active)&&(os!==platform||box!==sandbox||settings?.scope!==context?.scope||settings?.targetLabel!==context?.targetLabel)) {
      catalog?.cancelVerification();
    }
    platform=os;sandbox=box;context=settings;
    if(route===active){if(mounted===route)mount(route);return;}
    if(route!=="services"){
      choice=null;
      runtime?.leaveForSetup(route,launchContext);
    }
    unmount();active=route;
    if(models(route)?catalog:runtime){mount(route);return;}
    const section=document.createElement("section");
    const heading=document.createElement("h1"), status=document.createElement("p");
    section.className="page-head";heading.id="page-title";heading.textContent=titles[route];
    status.setAttribute("role","status");status.textContent="Opening "+titles[route].toLowerCase()+"…";
    section.append(heading,status);view.replaceChildren(section);
    const current=()=>active===route&&section.parentNode===view;
    void (models(route)?loadModel():loadRuntime()).then(()=>{if(current())mount(route);},()=>{
      if(!current())return;
      status.textContent=models(route)?"The model tools could not open. Nothing was downloaded.":
        "The inference route could not open. No service or benchmark was started.";
      const retry=document.createElement("button");retry.className="button secondary";retry.textContent="Try again";
      retry.addEventListener("click",event=>{
        if(!event.isTrusted||!current())return;
        view.focus({preventScroll:true});unmount();show(route,platform,sandbox,context);
      });
      section.append(retry);
    });
  }
  async function observePreviousInference() {
    try {
      const controller=await loadRuntime();
      await controller.observePrevious(launchContext);
    } catch { /* Keep the authoritative wait visible; the Services route can retry. */ }
  }
  return {show,leave,includes,observePreviousInference,busy:()=>Boolean(catalog?.busy()||runtime?.busy()),
    catalogBusy:()=>catalog?.busy()??false,
    rememberReviewedSetupVisit:()=>runtime?.rememberReviewedSetupVisit(),
    allowSetupChecks:()=>runtime?.allowSetupChecks(launchContext)??false,
    setupChecksActive:()=>runtime?.setupChecksActive(launchContext)??false};
}
