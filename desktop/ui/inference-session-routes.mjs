// Runtime tools are loaded separately from owned-model catalogue browsing.
import {chapter} from "./workbench.mjs";
import {esc} from "./text.mjs";

const titles=Object.freeze({services:"Inference services",playground:"Playground",tuning:"Benchmark & Tune"});
const importers=Object.freeze({
  service:()=>import("./inference-services.mjs"),
  playground:()=>import("./inference-playground.mjs"),
  tuning:()=>import("./inference-tuning.mjs")
});

export function createInferenceSessionRoutes({view,invoke,announce,channel,changed,style}) {
  const loads=new Map();
  let services=null,playground=null,tuning=null,current=null,active=null,context=null,stamp=0,selection=null,lastBusy=false;
  const busy=()=>Boolean(services?.blocksHostActions()||tuning?.blocksHostActions());
  function activities() {
    const value=busy();
    if(value!==lastBusy){lastBusy=value;changed(value);}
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
      services??=module.createInferenceServices({invoke,announce,createChannel:channel,onBusyChange:activities});
      return services;
    });
  }
  const serviceContext=()=>({...context,blocked:context.blocked||!!tuning?.blocksHostActions()});
  const tuningContext=()=>({...context,blocked:context.blocked||!!services?.blocksHostActions()});
  function choose(value,settings) {
    selection={value,scope:settings.scope,targetLabel:settings.targetLabel};
  }
  function applyChoice() {
    if(!selection||!services||active!=="services")return;
    const previous=selection;selection=null;
    if(previous.scope===context.scope&&previous.targetLabel===context.targetLabel)services.selectModel(previous.value);
    else announce("The selected model was not sent to a different execution target.");
  }
  function leave() {
    stamp++;
    active=null;
    current?.unmount();current=null;
  }
  function unavailableTuning() {
    view.innerHTML=chapter("10","Inference performance",titles.tuning,
      "Measure one verified model in a separately owned local worker.")+
      '<section class="surface summary"><h2>'+esc(context.targetLabel||"Local execution")+'</h2><p class="quiet">'+
      esc(context.unavailableReason||"Wait for the app to identify the execution target.")+
      '</p><p><a href="#services">Open Inference services</a> · <a href="#models">Open Model library</a></p></section>';
  }
  async function enter(route,token) {
    try {
      if(route==="tuning") {
        const [module]=await Promise.all([load("tuning"),style("inference-tuning.css")]);
        if(token!==stamp)return;
        tuning??=module.createInferenceTuning({invoke,channel,announce,view,changed:activities});
        current=tuning;current.mount(tuningContext());
      } else {
        await Promise.all([server(),style("inference-"+route+".css"),route==="playground"?load("playground"):null]);
        if(token!==stamp)return;
        services.update(serviceContext());
        if(route==="services") {
          applyChoice();current=services;current.mount(view,serviceContext());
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
      retry.addEventListener("click",()=>{view.focus({preventScroll:true});leave();show(route,context);},{once:true});
      status.parentElement.append(retry);
    }
  }
  function show(route,settings) {
    const capabilityChanged=context?.enabled!==settings.enabled||
      (!settings.enabled&&(context?.scope!==settings.scope||context?.unavailableReason!==settings.unavailableReason));
    context=settings;
    if(route===active&&!capabilityChanged){
      services?.update(serviceContext());
      applyChoice();
      if(playground&&current===playground)playground.update(context);
      if(tuning&&current===tuning)tuning.update(tuningContext());
      return;
    }
    leave();active=route;
    if(route==="tuning"&&!context.enabled){unavailableTuning();return;}
    const section=document.createElement("header"),heading=document.createElement("h1"),status=document.createElement("p");
    section.className="page-head";heading.id="page-title";heading.textContent=titles[route];
    status.dataset.inferenceLoading="";status.setAttribute("role","status");status.textContent="Loading local controls…";
    section.append(heading,status);view.replaceChildren(section);
    void enter(route,stamp);
  }
  return {show,leave,choose,busy};
}
