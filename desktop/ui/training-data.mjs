// Native data preparation, not training admission. No browser file inputs,
// persisted corpus, file paths, renderer-selected file handles or data upload.
const initial="Choose a local JSONL file to inspect its format, size and exact digest.";
const idValid=id=>typeof id==="string"&&/^[0-9a-f]{32}$/.test(id);
const schema="rusty-training-text-jsonl/v1";
const keys=["bytes","id","longestLineBytes","rechecked","records","schema","sha256"];
const integer=(n,max)=>Number.isSafeInteger(n)&&n>0&&n<=max;
export function validDatasetReceipt(raw,rechecked){
  return !!raw&&typeof raw==="object"&&!Array.isArray(raw)&&
    Object.keys(raw).sort().join(",")===keys.join(",")&&idValid(raw.id)&&raw.schema===schema&&
    integer(raw.bytes,64*1024*1024)&&integer(raw.records,100000)&&integer(raw.longestLineBytes,256*1024)&&
    raw.records<=raw.bytes&&raw.longestLineBytes<=raw.bytes&&
    typeof raw.sha256==="string"&&/^[0-9a-f]{64}$/.test(raw.sha256)&&raw.rechecked===rechecked;
}
const rowError=new Map([
  ["tooManyRecords","exceeds the 100,000-record limit."],["lineTooLong","exceeds the 256 KiB physical line limit."],
  ["invalidUtf8","is not valid UTF-8."],["invalidRecord","must contain exactly one JSON string field named text."],
  ["emptyText","must contain non-whitespace text."],["invalidText","contains a NUL character."]
]);
function errorText(error){
  if(error?.kind==="canceled")return "Validation canceled. No dataset review was retained.";
  if(error?.kind==="stale")return "That review expired or changed. Choose the file again.";
  if(error?.kind==="busy")return "Another dataset selection or validation is still finishing. Try again when it stops.";
  if(error?.kind==="unsupported")return "Native dataset preparation is unavailable in this package.";
  if(error?.kind==="dataset"){
    const detail=error.error;
    if(rowError.has(detail?.kind)&&integer(detail.line,100001))return "Row "+detail.line+" "+rowError.get(detail.kind)+" Choose a corrected file to review.";
    const message=new Map([
      ["changed","The selected file changed since its review. Choose it again."],
      ["unsafeSource","The selected source is not an eligible ordinary file."],
      ["unsupportedFilesystem","The selected filesystem is not supported for this check."],
      ["invalidSelection","Choose one ordinary local file again."],
      ["tooLarge","The file exceeds the 64 MiB limit."],["emptyDataset","The file contains no records."]
    ]).get(detail?.kind);
    if(message)return message;
  }
  return "Desktop could not complete the dataset check. Choose the file again.";
}
const shell='<h2>Check your dataset</h2><p>Choose one local UTF-8 JSON Lines (.jsonl) file. Each row must contain exactly one nonempty text string, such as <code>{"text":"An example"}</code>. Maximum 64 MiB, 100,000 rows and 256 KiB per physical line.</p>'
  +'<p class="quiet">This reads the selected file only. File names and text are not sent to this page; only counts and the SHA-256 digest are shown. The system file chooser may keep its usual recent-file history. This check copies or changes no files and loads or trains no model; a separate explicit training review is required.</p>'
  +'<div class="actions"><button type="button" class="button primary" data-dataset-choose>Choose dataset file</button>'
  +'<button type="button" class="button ghost" data-dataset-stop hidden>Cancel validation</button></div>'
  +'<p role="status" aria-live="polite" aria-atomic="true" data-dataset-status></p>'
  +'<section data-dataset-review hidden aria-label="Dataset validation receipt"><h3>Dataset validation receipt</h3>'
  +'<p data-dataset-facts></p><p>SHA-256: <code class="training-data-digest" data-dataset-digest></code></p>'
  +'<p class="quiet">This is a read-only format and identity check, not training readiness. Rechecking reads the exact same held selection and compares its digest. A recheck requires a review issued within the last 10 minutes. Leaving this page clears the displayed review and requests its release.</p>'
  +'<div class="actions"><button class="button secondary" type="button" data-dataset-recheck>Recheck same file</button>'
  +'<button class="button ghost" type="button" data-dataset-discard>Discard review</button></div></section>';
export function createTrainingData({invoke,channel,owns,interactive=()=>true,onReceipt=()=>{}}){
  let slot=null,n=null,job=null,receipt=null,status=initial;
  const current=()=>Boolean(slot&&slot.isConnected&&owns(slot));
  function setReceipt(next){receipt=next;onReceipt(next);}
  const disabled=(node,value)=>node.setAttribute("aria-disabled",String(value));
  function forget(id){if(idValid(id))void Promise.resolve().then(()=>invoke("training_data_cancel",{id})).catch(()=>{});}
  function paint(){
    if(!current())return;
    const focused=slot.ownerDocument.activeElement;
    disabled(n.choose,Boolean(job));
    n.stop.hidden=!job;disabled(n.stop,Boolean(job?.sending||job?.accepted));
    n.stop.textContent=job?.accepted?"Cancel requested":job?.sending?"Requesting cancel…":"Cancel validation";
    n.status.textContent=status;
    n.review.hidden=!receipt||Boolean(job);
    if(!n.review.hidden){
      n.facts.textContent=receipt.records.toLocaleString()+" records · "+receipt.bytes.toLocaleString()+" bytes · "+receipt.longestLineBytes.toLocaleString()+" bytes maximum physical line";
      n.digest.textContent=receipt.sha256;
    }else{
      // Do not leave a stale digest or counts in the hidden document.
      n.facts.textContent="";n.digest.textContent="";
    }
    if(interactive()&&[n.choose,n.stop,n.recheck,n.discard].includes(focused)&&
      (focused.closest("[hidden]")||focused.getAttribute("aria-disabled")==="true")){
      const target=job?n.stop:n.choose;
      if(!target.hidden&&target.getAttribute("aria-disabled")!=="true")target.focus({preventScroll:true});
    }
  }
  async function stop(active){
    if(job!==active||active.sending||active.accepted)return;
    active.wanted=true;
    if(!active.id){if(current()){status="Cancel requested. Waiting for the native operation ID…";paint();}return;}
    active.sending=true;
    if(current()){status="Requesting cancellation…";paint();}
    try{
      const accepted=await invoke("training_data_cancel",{id:active.id});
      if(job===active){
        active.accepted=accepted===true;
        status=active.accepted?"Cancel requested. Waiting for validation to stop.":"Cancel was not confirmed. You can retry while the check is active.";
      }
    }catch{if(job===active)status="Cancel was not confirmed. You can retry while the check is active.";}
    finally{if(job===active){active.sending=false;paint();}}
  }
  async function start(rechecked){
    if(!current()||job||rechecked&&!receipt)return;
    const previous=receipt,old=previous?.id;setReceipt(null);
    if(!rechecked)forget(old);
    const active={id:null,wanted:false,accepted:false,sending:false,rechecked,previous:rechecked?previous:null};
    job=active;status=rechecked?"Rechecking the previously selected file…":"Opening the native file chooser…";paint();
    try{
      const events=channel();
      events.onmessage=msg=>{
        if(job!==active||!idValid(msg?.id)||active.id&&active.id!==msg.id)return;
        const permitted=rechecked?["rechecking"]:["choosing","checking"];
        if(!permitted.includes(msg.stage))return;
        active.id=msg.id;
        if(active.wanted||!current()){void stop(active);return;}
        status=msg.stage==="choosing"?"Choose a file in the native dialog.":msg.stage==="checking"?"Checking selected file format and digest…":"Rechecking the exact held selection…";
        paint();
      };
      const raw=await invoke(rechecked?"training_data_recheck":"training_data_select",rechecked?{id:old,events}:{events});
      if(job!==active)return;
      if(!validDatasetReceipt(raw,rechecked)||active.id&&active.id!==raw.id||
         rechecked&&(raw.id===previous.id||["schema","bytes","records","longestLineBytes","sha256"].some(key=>raw[key]!==previous[key]))){
        forget(active.id);if(rechecked)forget(old);
        status="Desktop returned an unverified dataset receipt. Choose the file again.";
      }else if(active.wanted||!current()){
        forget(raw.id);
        status="Selection no longer shown. Choose a file again to review.";
      }else{
        setReceipt(raw);
        status=rechecked?"The exact file identity and SHA-256 still match.":"Dataset format and SHA-256 checked.";
      }
    }catch(error){
      if(job===active){forget(active.id);if(rechecked)forget(old);status=errorText(error);}
    }finally{
      if(job===active){job=null;paint();}
    }
  }
  function attach(next){
    if(next===slot)return;
    forget(receipt?.id);setReceipt(null);
    if(job){job.wanted=true;void stop(job);}
    slot=next;n=null;
    if(!job)status=initial;if(!next)return;
    next.innerHTML=shell;
    n=Object.fromEntries(["choose","stop","status","review","facts","digest","recheck","discard"].map(k=>[k,next.querySelector("[data-dataset-"+k+"]")]));
    for(const [node,fn] of [[n.choose,()=>start(false)],[n.recheck,()=>start(true)],[n.stop,()=>job&&stop(job)],[n.discard,()=>{
      forget(receipt?.id);receipt=null;status=initial;paint();
    }]]){
      node.onclick=e=>{if(e.isTrusted&&current()&&slot===next&&interactive()&&!node.closest("[hidden]")&&node.getAttribute("aria-disabled")!=="true")void fn();};
    }
    paint();
  }
  return {attach,consume(id){if(receipt?.id===id){setReceipt(null);status="The dataset review was consumed by the native training attempt.";paint();}}};
}
