// This adapter has no native path, URL, model ID, shell or settings input.
// An acknowledgment of Stop is not a completed dependency-check receipt.
const knownSonames=new Set(["libamdhip64.so.7","libhipblas.so.3","librocblas.so.5",
  "librocsolver.so.0","libhipblaslt.so.1","librocprofiler-register.so.0","libhsa-runtime64.so.1",
  "libroctx64.so.4","librocroller.so.1","libamd_comgr.so.3"]);
export const knownRocmLibrary=value=>knownSonames.has(value);
const finite=new Map([["resolvedAtCheck","resolved"],["missingPinnedRuntime","filesMissing"],
  ["pinnedFilesUnverified","filesMismatch"],["abiVersionRejected","abiRejected"],
  ["unverified","abiUnknown"],["unsupported","unsupported"]]);
export function mapDependencyReceipt(raw){
  if(!raw||typeof raw!=="object"||Array.isArray(raw)||Object.keys(raw).some(k=>k!=="state"&&k!=="missingDependency"))
    return {kind:"unconfirmed"};
  if(raw.state==="missingRocmDependency"){
    if(raw.missingDependency==null)return {kind:"missingRocm"};
    return knownRocmLibrary(raw.missingDependency)?{kind:"missingRocm",soname:raw.missingDependency}:{kind:"unconfirmed"};
  }
  return raw.missingDependency==null&&finite.has(raw.state)?{kind:finite.get(raw.state)}:{kind:"unconfirmed"};
}
const jobId=s=>typeof s==="string"&&/^[a-f0-9]{32}$/.test(s);
export function makeDependencyProbe({invoke,channel}){
  return async signal=>{
    if(signal.aborted)return {kind:"unconfirmed"};
    let id=null,finished=false,sent=false;
    const askStop=()=>{
      if(finished||!signal.aborted||!id||sent)return;
      sent=true;
      // Even an accepted cancellation is advisory until the original native
      // result returns. A different view or future operation never inherits it.
      void Promise.resolve().then(()=>finished?null:invoke("inference_runtime_dependencies_cancel",{id})).catch(()=>{});
    };
    const events=channel();
    events.onmessage=notice=>{
      if(finished||id!==null||!jobId(notice?.id))return;
      id=notice.id;askStop();
    };
    signal.addEventListener("abort",askStop,{once:true});
    try{
      const raw=await invoke("inference_runtime_dependencies",{events});
      return signal.aborted?{kind:"unconfirmed"}:mapDependencyReceipt(raw);
    }catch(error){
      if(error==="dependencyCheckCanceled")return {kind:"stopped"};
      if(!signal.aborted&&error==="dependencyCheckBusy")return {kind:"busy"};
      return {kind:"unconfirmed"};
    }finally{finished=true;signal.removeEventListener("abort",askStop);}
  };
}
