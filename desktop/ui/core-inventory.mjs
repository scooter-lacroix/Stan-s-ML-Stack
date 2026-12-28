// Scoped offline metadata observations, not an installation or verification result.
import {frameworkReviewPanel} from "./core-framework-review.mjs";
const names=new Map([
  ["pytorch","PyTorch"],["triton","Triton"],["mpi4py","mpi4py"],["deepspeed","DeepSpeed"],["onnx","ONNX Runtime"],
]);
const scopeNames=new Map([
  ["managedDefault","Rusty-managed default · ~/.mlstack/global"],
  ["desktopWorkspace","Desktop workspace · ~/.mlstack/envs/desktop-workspace"],
  ["mpiWorkspace","MPI4Py environment · ~/.mlstack/envs/desktop-mpi4py"],
]);
const rocmNames=new Map([
  ["rocmDefault","System ROCm marker · /opt/rocm"],
  ["rocmPinned","Rusty Llama dependency marker · /opt/rocm-7.2.1"],
]);
const sdkSlots=new Set(["stable","latest","preview"]);
const sdkRelease=/^(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,2})(?![\s\S])/;
const version=/^[0-9][A-Za-z0-9.+_!-]{0,63}(?![\s\S])/;
const absent=new Set(["notObserved","unverified"]);
function validEvidence(row){
  return row?.state==="observed"?typeof row.version==="string"&&version.test(row.version):
    absent.has(row?.state)&&row.version===null;
}
export function validCoreInventory(value){
  if(!value||[...rocmNames.keys()].some(key=>!validEvidence(value[key])))return false;
  const sdk=value.rocmUserSpace;
  if(!Array.isArray(sdk)||sdk.length!==sdkSlots.size||
      new Set(sdk.map(row=>row?.slot)).size!==sdkSlots.size||
      new Set(sdk.map(row=>row?.release)).size!==sdkSlots.size||
      !sdk.every(row=>sdkSlots.has(row?.slot)&&Object.keys(row).sort().join(",")==="release,slot,state,version"&&
        typeof row.release==="string"&&sdkRelease.test(row.release)&&validEvidence(row)))return false;
  return [...scopeNames.keys()].every(key=>{
    const env=value[key];
    if(!Array.isArray(env?.packages))return false;
    if(absent.has(env.state))return env.packages.length===0;
    return env.state==="observed"&&env.packages.length===names.size&&
      new Set(env.packages.map(row=>row?.id)).size===names.size&&
      env.packages.every(row=>names.has(row?.id)&&validEvidence(row));
  });
}
const initial="Check known local paths before deciding what you need.";
const shell='<p class="instrument-label">Linux · Core inventory</p><h2>Check existing Core components</h2>'
  +'<p>No CLI is required. Desktop reads records at the three listed Python locations, the default and pinned ROCm paths, and the current CLI-managed user-space SDK release locations. Other installations are outside this check.</p>'
  +'<div class="actions"><button type="button" class="button secondary" data-core-inventory-check>Check Core components</button></div>'
  +'<p data-core-inventory-status role="status" aria-atomic="true"></p><div data-core-inventory-result hidden></div>';

function observation(evidence,notFound){
  return evidence.state==="observed"?evidence.version+" · record found":evidence.state==="notObserved"?notFound:"Could not read a definite record";
}

function resultNodes(doc,result,canReviewInference){
  function el(tag,copy){const node=doc.createElement(tag);node.textContent=copy;return node;}
  function facts(rows){
    const list=doc.createElement("ul");list.className="report-list";
    for(const [name,value] of rows) {
      const row=doc.createElement("li");row.append(el("span",name),el("strong",value));list.append(row);
    }
    return list;
  }
  const fragment=doc.createDocumentFragment();
  fragment.append(el("h3","ROCm filesystem observations"),
    facts([...rocmNames].map(([key,label])=>[label,observation(result[key],"Path not seen")])));
  const sdk=new Map(result.rocmUserSpace.map(row=>[row.slot,row]));
  fragment.append(el("h3","CLI-managed user-space ROCm SDK records"),
    el("p","These fixed release directories are separate from /opt/rocm and from the pinned Rusty Llama dependency check. A record does not identify an active runtime."),
    facts([...sdkSlots].map(slot=>{
      const row=sdk.get(slot);
      const record=observation(row,"No ROCm record at this location");
      return ["~/.mlstack/rocm/"+row.release,record+(row.state==="observed"&&row.version!==row.release?" · version differs from directory label":"")];
    })));
  for(const [key,label] of scopeNames){
    const env=result[key];
    fragment.append(el("h3",label));
    if(env.state!=="observed"){
      fragment.append(el("p",env.state==="notObserved"?"No environment seen at this location.":"Could not safely inspect this location."));
    } else {
      const rows=new Map(env.packages.map(row=>[row.id,row]));
      fragment.append(facts([...names].map(([id,title])=>[title,observation(rows.get(id),"No record in this environment")])));
    }
  }
  fragment.append(el("p","These are records, not Python import, ABI, GPU or workload tests. Nothing was installed or changed."));
  if(Object.hasOwn(result,"frameworkReview"))fragment.append(frameworkReviewPanel(doc,result.frameworkReview,"linux"));
  if(canReviewInference){
    const links=doc.createElement("div");links.className="actions";
    const inference=el("a","Review local inference setup");
    inference.className="button secondary";inference.href="#first-answer";
    links.append(inference);fragment.append(links);
  }
  fragment.append(el("p","For Python-based work, review the separate preparation panel below. It will not replace an existing environment."));
  return fragment;
}

export function createCoreInventory({invoke,owns,interactive=()=>true,canReviewInference=()=>false}){
  let slot=null,nodes=null,pending=false,visit=0;
  const current=()=>Boolean(slot?.isConnected&&owns(slot));
  function settleVisibility(){
    if(current())nodes.check.setAttribute("aria-disabled",String(pending));
  }
  async function check(){
    const view=visit;
    pending=true;settleVisibility();
    nodes.status.textContent="Checking the fixed local paths…";
    nodes.result.hidden=true;nodes.result.replaceChildren();
    try{
      const result=await invoke("core_component_inventory");
      if(view!==visit||!current())return;
      if(!validCoreInventory(result)){
        nodes.status.textContent="Desktop could not verify this inventory response. Check again.";
        return;
      }
      nodes.result.append(resultNodes(slot.ownerDocument,result,canReviewInference()));nodes.result.hidden=false;
      nodes.status.textContent="Core inventory check finished. Read the filesystem observations below.";
    }catch(e){
      if(view===visit&&current())nodes.status.textContent=e==="coreInventoryBusy"?
        "Another workstation operation is active. Check again after it finishes.":
        "Desktop could not read these locations. Check again.";
    }finally{
      pending=false;settleVisibility();
      if(current()&&view!==visit)nodes.status.textContent=initial;
    }
  }
  function attach(next){
    if(next===slot)return;
    ++visit;slot=next;nodes=null;
    if(!next)return;
    next.innerHTML=shell;
    const at=key=>next.querySelector("[data-core-inventory-"+key+"]");
    nodes={check:at("check"),status:at("status"),result:at("result")};
    nodes.status.textContent=pending?"An earlier check is finishing. You can check again afterward.":initial;
    settleVisibility();
    nodes.check.onclick=event=>{
      if(event.isTrusted&&slot===next&&current()&&interactive()&&!pending)void check();
    };
  }
  return {attach};
}
