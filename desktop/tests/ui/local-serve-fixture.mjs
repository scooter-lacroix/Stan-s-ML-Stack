import {createInferenceServices} from "../../ui/inference-services.mjs";
const modelId="gguf-"+"b".repeat(64), serviceId="1".repeat(32), sessionId="2".repeat(32);
const calls=[],pending=[];
const context={scope:"linux",enabled:true,targetLabel:"This native Linux app",models:[]};
let workerPhase="ready",statusChannel=null,mountedRoute=null,mountRevision=0;
const service=()=>({id:serviceId,revision:workerPhase==="ready"?0:1,modelId,purpose:"interactive",
  backend:"rustyLlama",phase:workerPhase,promptFormat:{format:"chatMl",provenance:"matchedModelMetadata"},
  detail:"",logs:[],logsTruncated:false});
const bindings={invoke:async (command,args)=>{
  if(command==="inference_service_inventory")return {backends:[],nativeLocalSupported:true};
  if(command==="inference_service_watch"){statusChannel=args.events;return service();}
  if(command==="inference_service_status")return service();
  if(!command.startsWith("local_serve_"))throw Error("Unexpected IPC "+command);
  calls.push({command,args});
  if(command==="local_serve_discard")return true;
  const token=calls.length,issuedIn=mountRevision;
  return new Promise((resolve,reject)=>pending.push({command,token,issuedIn,resolve,reject}));
},createChannel:()=>({})};
const services=createInferenceServices(bindings);
const view=document.getElementById("fixture-view");
function mount(){
  const route=location.hash;
  if(route==="#services")services.mount(view,context);
  else {services.unmount();view.textContent="Other page";}
  mountedRoute=route;
  mountRevision++;
}
window.addEventListener("hashchange",mount);mount();
function respond(command,value,rejected=false,token=null){
  const index=pending.findIndex(x=>x.command==="local_serve_"+command&&(token===null||token===x.token));
  if(index<0)throw Error("No pending "+command+(token===null?"":" for token "+token));
  const [task]=pending.splice(index,1);
  if(rejected)task.reject(value);else task.resolve(value);
}
window.fixture={
  identities:{modelId,serviceId,sessionId},
  service:()=>services.currentService(),
  calls:()=>structuredClone(calls),
  routing:()=>({hash:location.hash,mountedRoute,mountRevision,callCount:calls.length,
    pending:pending.map(({token,command,issuedIn})=>({token,command,issuedIn}))}),
  reply:respond,
  otherTarget:()=>{services.update({...context,scope:"flatpak",enabled:false});},
  stopWorker:()=>{workerPhase="stopping";statusChannel.onmessage(service());}
};
