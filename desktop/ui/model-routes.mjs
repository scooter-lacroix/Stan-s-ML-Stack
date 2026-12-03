// The workstation is usable without loading model UI, Hub metadata, storage
// receipts, any model asset or network/client state. No idle polling.
const titles=Object.freeze({models:"Model library",marketplace:"Model marketplace"});
export function createModelRoutes({view,invoke,announce,channel,launchModel}){
  let modulePromise=null,stylePromise=null,controller=null,active=null,mounted=null,platform=null,sandbox=null,contextNode=null;
  const includes=route=>Object.hasOwn(titles,route);
  function style(){
    if(!stylePromise)stylePromise=new Promise((resolve,reject)=>{
      const link=document.createElement("link");link.rel="stylesheet";link.href="./model-catalog.css";
      link.onload=()=>resolve();link.onerror=()=>{link.remove();stylePromise=null;reject(new Error("Model styles unavailable"));};
      document.head.append(link);
    });
    return stylePromise;
  }
  function load(){
    if(!modulePromise)modulePromise=Promise.all([import("./model-catalog.mjs"),style()]).then(([mod])=>
      controller=mod.createModelCatalog({invoke,channel,announce,launchModel})).catch(error=>{modulePromise=null;throw error;});
    return modulePromise;
  }
  function describe(){
    const text=sandbox==="flatpak"?(active==="marketplace"?"This Flatpak is offline by design. You can verify files already in its private library; use the native Linux package for online discovery.":"This library belongs to the Flatpak. Online discovery and downloads are not available in this offline package.")
      :platform==="windows"?"Model files belong to this Windows app, not to a WSL distribution.":"";
    if(!text){contextNode?.remove();contextNode=null;return;}
    if(!contextNode){contextNode=document.createElement("p");contextNode.className="model-target-note";view.querySelector(".model-catalog")?.prepend(contextNode);}
    if(contextNode.textContent!==text)contextNode.textContent=text;
  }
  function mount(route){
    if(active!==route)return;
    if(mounted!==route){controller.mount(view,route);mounted=route;contextNode=null;}
    describe();
  }
  function leave(){
    if(!active)return;
    active=null;mounted=null;contextNode=null;controller?.unmount();
  }
  function show(route,os,box){
    platform=os;sandbox=box;
    if(route===active){if(mounted===route)describe();return;}
    leave();active=route;
    if(controller){mount(route);return;}
    const heading=document.createElement("h1");heading.id="page-title";heading.textContent=titles[route];
    const section=document.createElement("section");section.className="page-head";section.append(heading);
    const status=document.createElement("p");status.setAttribute("role","status");status.textContent="Opening model tools…";section.append(status);view.replaceChildren(section);
    void load().then(()=>mount(route),()=>{
      if(active!==route)return;
      status.textContent="The model tools could not open. Nothing was downloaded.";
      const retry=document.createElement("button");retry.className="button secondary";retry.textContent="Try again";
      retry.addEventListener("click",()=>{view.focus({preventScroll:true});leave();show(route,platform,sandbox);},{once:true});section.append(retry);
    });
  }
  return {show,leave,includes,busy:()=>controller?.busy()??false};
}
