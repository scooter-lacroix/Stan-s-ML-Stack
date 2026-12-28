// Runtime tools are loaded separately from owned-model catalogue browsing.
import {chapter,inferenceCleanupInstruction,inferenceRestartInstruction} from "./workbench.mjs";
import {esc} from "./text.mjs";

const titles=Object.freeze({services:"Inference services",playground:"Playground",tuning:"Benchmark & Tune"});
const importers=Object.freeze({
  service:()=>import("./inference-services.mjs"),
  playground:()=>import("./inference-playground.mjs"),
  tuning:()=>import("./inference-tuning.mjs")
});

export function createInferenceSessionRoutes({view,invoke,announce,channel,changed,style,reviewOptimizationSetup,reviewStoppedOptimization}) {
  const loads=new Map();
  let services=null,playground=null,tuning=null,current=null,active=null,context=null,stamp=0,lastActivity=null,tuningChoice=null;
  const activity=()=>services?.needsRestart()?"restartRequired":services?.awaitsCleanup()?"cleanupPending":
    tuning?.activity()??(services?.blocksHostActions()?"service":null);
  const busy=()=>activity()!==null;
  function activities() {
    const value=activity();
    if(value!==lastActivity){lastActivity=value;changed(value);}
  }
  function load(key) {
    if(!loads.has(key)) {
      loads.set(key,importers[key]().catch(error=>{loads.delete(key);throw error;}));
    }
    return loads.get(key);
  }
  function server() {
    if(services)return Promise.resolve(services);
    return load("service").then(module=>{
      services??=module.createInferenceServices({invoke,announce,createChannel:channel,onBusyChange:activities,reviewStoppedOptimization});
      return services;
    });
  }
  const serviceContext=()=>({...context,blocked:context.blocked||!!tuning?.blocksHostActions()});
  const tuningContext=()=>({...context,blocked:context.blocked||!!services?.blocksHostActions(),
    blockedReason:services?.needsRestart()?inferenceRestartInstruction:services?.awaitsCleanup()?inferenceCleanupInstruction:""});
  function leave() {
    stamp++;
    active=null;tuningChoice=null;
    current?.unmount();current=null;
  }
  function unavailableTuning() {
    view.innerHTML=chapter("10","Inference performance",titles.tuning,
      "Measure one verified model in a separately owned local worker.")+
      '<section class="surface summary"><h2>'+esc(context.targetLabel||"Local execution")+'</h2><p class="quiet">'+
      esc(context.unavailableReason||"Wait for the app to identify the execution target.")+
      '</p><p><a href="#services">Open Inference services</a> · <a href="#models">Open Model library</a></p></section>';
  }
  async function enter(route,token,takeChoice) {
    try {
      if(route==="tuning") {
        const [module]=await Promise.all([load("tuning"),style("inference-tuning.css"),server()]);
        if(token!==stamp)return;
        // Benchmark & Tune can be the first inference destination. Observe
        // the same native gate once without running a service inventory scan.
        services.update(serviceContext());
        void services.ensureWatch();
        tuning??=module.createInferenceTuning({invoke,channel,announce,view,changed:activities,reviewOptimizationSetup});
        const requested=token===stamp?takeChoice?.():null;
        tuningChoice=requested??tuningChoice;
        current=tuning;current.mount(tuningContext(),tuningChoice);
      } else {
        await Promise.all([server(),style("inference-"+route+".css"),route==="playground"?load("playground"):null]);
        if(token!==stamp)return;
        services.update(serviceContext());
        if(route==="services") {
          current=services;current.mount(view,serviceContext());
          // Only a mounted Services visit may consume the library's choice.
          const selected=token===stamp?takeChoice?.():null;
          if(typeof selected==="string")services.selectModel(selected);
          else if(selected?.optimizationHint)services.selectOptimizationModel(selected.optimizationHint,selected.retired);
          else if(selected)services.selectModel(selected.handle,false,selected.contextHint);
          else if(token===stamp)services.resumeSetupModel();
        } else {
          const module=await load("playground");
          if(token!==stamp)return;
          playground??=module.createInferencePlayground({invoke,announce,createChannel:channel,
            currentService:services.currentService,subscribeService:services.subscribeService,refreshStatus:services.ensureWatch});
          current=playground;current.mount(view,context);
        }
      }
      activities();
    } catch {
      if(token!==stamp)return;
      const status=view.querySelector("[data-inference-loading]");
      if(!status)return;
      status.textContent="The local controls could not load. Nothing was started.";
      const retry=document.createElement("button");
      retry.type="button";retry.className="button secondary";retry.textContent="Try again";
      retry.addEventListener("click",event=>{
        if(!event.isTrusted||token!==stamp||!view.contains(retry))return;
        const retired=route==="tuning"&&tuningChoice?{hint:tuningChoice.hint,retired:true}:null;
        view.focus({preventScroll:true});leave();show(route,context,retired?()=>retired:takeChoice);
      });
      status.parentElement.append(retry);
    }
  }
  function show(route,settings,takeChoice) {
    const capabilityChanged=context?.enabled!==settings.enabled||
      (!settings.enabled&&(context?.scope!==settings.scope||context?.unavailableReason!==settings.unavailableReason));
    context=settings;
    if(route===active&&!capabilityChanged){
      services?.update(serviceContext());
      if(playground&&current===playground)playground.update(context);
      if(tuning&&current===tuning)tuning.update(tuningContext());
      return;
    }
    // A capability remount of the same logical destination must not turn
    // an earlier exact-model choice into a different default target.
    const retained=route==="tuning"&&active==="tuning"&&capabilityChanged
      ?current===tuning&&tuning?tuning.optimizationChoice():tuningChoice:null;
    leave();active=route;
    tuningChoice=retained?{hint:retained.hint,retired:true}:null;
    if(route==="tuning"&&!context.enabled){unavailableTuning();return;}
    const section=document.createElement("header"),heading=document.createElement("h1"),status=document.createElement("p");
    section.className="page-head";heading.id="page-title";heading.textContent=titles[route];
    status.dataset.inferenceLoading="";status.setAttribute("role","status");status.textContent="Loading local controls…";
    section.append(heading,status);view.replaceChildren(section);
    void enter(route,stamp,takeChoice);
  }
  async function observePrevious(readContext) {
    await server();
    const next=readContext();
    if(!next.enabled||!next.cleanupPending)return;
    context=next;
    services.update(serviceContext());
    activities();
    await services.ensureWatch();
  }
  return {show,leave,busy,observePrevious,leaveForSetup:(route,readContext)=>services?.leaveForSetup(route,readContext),
    rememberReviewedSetupVisit:()=>services?.rememberReviewedSetupVisit(),
    allowSetupChecks:readContext=>services?.allowSetupChecks(readContext)??false,
    setupChecksActive:readContext=>services?.setupChecksActive(readContext)??false};
}
