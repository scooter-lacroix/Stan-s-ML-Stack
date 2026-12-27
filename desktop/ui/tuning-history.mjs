// Local historical receipts only. No route into the live run, service,
// preset, or profile controllers; even a matching run ID is just data.
import {esc} from "./text.mjs";
const pageSize=8,capacity=128,maximumEntries=256;
const exact=(value,keys)=>value!==null&&typeof value==="object"&&!Array.isArray(value)&&
  Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
const count=(value,max)=>Number.isSafeInteger(value)&&value>=0&&value<=max;
function archiveTime(value) {
  const match=typeof value==="string"&&/^benchmark-([0-9]{20})-[a-f0-9]{32}$/.exec(value);
  if(!match)return null;
  const time=Number(match[1]);
  return count(time,8640000000000000)&&String(time).padStart(20,"0")===match[1]?time:null;
}
export function decodeHistoryPage(raw,validateReport) {
  if(!exact(raw,["reports","before","excludedReceipts","storedRecords","capacity"])||raw.capacity!==capacity||
     !count(raw.excludedReceipts,pageSize)||!count(raw.storedRecords,maximumEntries)||!Array.isArray(raw.reports)||
     raw.reports.length+raw.excludedReceipts>Math.min(pageSize,raw.storedRecords)||
     !(raw.before===null||archiveTime(raw.before)!==null))return null;
  let previous=null;
  for(const row of raw.reports){
    if(!exact(row,["version","archiveId","recordedMs","cleanupConfirmed","report"])||row.version!==1||
       archiveTime(row.archiveId)===null||archiveTime(row.archiveId)!==row.recordedMs||
       typeof row.cleanupConfirmed!=="boolean"||previous!==null&&row.archiveId>=previous)return null;
    try{if(!validateReport(row.report))return null;}catch{return null;}
    previous=row.archiveId;
  }
  if(raw.before!==null&&(raw.reports.length+raw.excludedReceipts!==pageSize||
    previous!==null&&raw.before>previous))return null;
  return raw;
}
export function historyStorageMessage(value) {
  switch(value){
    case "saved":return "Saved in local benchmark history.";
    case "full":return "Benchmark history is full. This report was not saved; earlier receipts were kept.";
    case "notSaved":return "This report was not saved to benchmark history. The measured result is still available here.";
    case "publicationUnconfirmed":return "Benchmark history publication could not be confirmed. Recheck local history; do not assume the report was saved.";
    default:return "No confirmed benchmark history storage receipt was returned.";
  }
}
const state=row=>row.report.cancelled?"Canceled":row.report.cases.every(c=>c.status==="completed")?"Completed cases":"Failed or incomplete cases";
const date=value=>new Date(value).toLocaleString();
const button=(action,label)=>'<button type="button" class="button ghost" data-benchmark-history="'+action+'">'+label+'</button>';
// The native target's modelReceiptSha256 is the suffix of the verified
// owned manifest handle, not a title, filename or individual weight hash.
export function measuredModelReceipts(page,model) {
  if(typeof model?.handle!=="string"||!/^gguf-[a-f0-9]{64}$/.test(model.handle)||
     !Number.isSafeInteger(model.bytes)||model.bytes<=0)return [];
  return page.reports.filter(row=>row.cleanupConfirmed===true&&!row.report.cancelled&&
    row.report.target.fingerprint.modelReceiptSha256===model.handle.slice(5)&&
    row.report.target.modelFileBytes===model.bytes&&
    row.report.cases.every(c=>c.status==="completed"&&c.reason===null&&c.comparable===true&&
      c.samples.length===row.report.workload.repeats&&c.samples.every(s=>
        s.promptTokens===row.report.workload.promptTokens&&s.generatedTokens===row.report.workload.generateTokens)));
}
export function createTuningHistory({invoke,validateReport,renderReport,model=null,ownsView=()=>true}) {
  let mounted=null;
  const owns=visit=>mounted===visit&&visit.hash===location.hash&&ownsView();
  const modelMode=model!==null;
  const rowsFor=page=>modelMode?measuredModelReceipts(page,model):page.reports;
  function show(visit) {
    const {page,nodes,pending,prior}=visit;
    for(const control of [nodes.load,nodes.prev,nodes.next])control.setAttribute("aria-disabled",String(!!pending));
    nodes.prev.hidden=prior.length===0;
    nodes.next.hidden=!page?.before;
    nodes.load.textContent=modelMode?(page?"Refresh past measurements":"Load past measurements"):
      (page?"Refresh benchmark history":"Load benchmark history");
    if(page){
      visit.rows=rowsFor(page);
      const label=modelMode?"Inspect measured receipt ":"Inspect benchmark receipt ";
      nodes.list.innerHTML=visit.rows.map((row,index)=>'<li><strong>'+esc(modelMode?date(row.recordedMs):row.report.target.model)+'</strong><p>'+
        esc(modelMode?row.report.target.device:date(row.recordedMs))+' · '+esc(state(row))+' · '+row.report.cases.length+' cases'+
        (row.cleanupConfirmed?"":" · Cleanup unconfirmed")+'</p><button type="button" class="button secondary" data-benchmark-history="inspect" data-history-index="'+index+
        '" aria-label="'+label+(index+1)+'">'+label+(index+1)+'</button></li>').join("");
      nodes.detail.replaceChildren();nodes.detail.hidden=true;
    }
  }
  async function load(visit,before,prior,origin) {
    if(!owns(visit)||visit.pending)return;
    const pending=visit.pending={};
    const nodes=visit.nodes;
    for(const control of [nodes.load,nodes.next,nodes.prev])control.setAttribute("aria-disabled","true");
    nodes.status.textContent="Reading saved local benchmark receipts…";
    if(modelMode){
      visit.rows=[];nodes.list.replaceChildren();nodes.detail.replaceChildren();nodes.detail.hidden=true;
    }
    try{
      const raw=await invoke("inference_tuning_history",{request:{before}});
      if(!owns(visit)||visit.pending!==pending)return;
      const page=decodeHistoryPage(raw,validateReport);
      if(!page||before!==null&&(page.reports.some(row=>row.archiveId>=before)||
           page.before!==null&&page.before>=before))throw Error("Invalid history receipt");
      visit.page=page;visit.cursor=before;visit.prior=prior;
      const count=rowsFor(page).length;
      nodes.status.textContent=(modelMode?(count?count+" matching measured receipts on this page.":
        "No completed comparable measurements of these exact files on this page.")+
        (page.before?" Earlier receipts may exist.":" No earlier page is available.")+
        " "+page.reports.length+" readable receipts examined on this page.":
        page.reports.length?page.reports.length+" reports shown.":"No readable reports on this page.")+
        " "+page.storedRecords+" of "+page.capacity+" receipt slots occupied."+
        (page.excludedReceipts?" "+page.excludedReceipts+" unreadable receipts skipped on this page.":"")+
        (page.storedRecords>=page.capacity?" History is full; earlier receipts are not overwritten.":"");
      visit.pending=null;
      const active=document.activeElement,focused=active===origin;
      const retiring=nodes.list.contains(active)||nodes.detail.contains(active);
      show(visit);
      if(focused&&origin.hidden||retiring&&!active.isConnected&&(document.activeElement===active||document.activeElement===document.body))
        nodes.load.focus({preventScroll:true});
    }catch{
      if(owns(visit)&&visit.pending===pending){
        visit.pending=null;
        for(const control of [nodes.load,nodes.next,nodes.prev])control.setAttribute("aria-disabled","false");
        if(modelMode){
          const focused=document.activeElement===origin;
          visit.page=null;visit.cursor=null;visit.prior=[];show(visit);
          if(focused&&origin.hidden)nodes.load.focus({preventScroll:true});
        }
        nodes.status.textContent="Local benchmark history could not be read. Retry; no saved report was changed.";
      }
    }
  }
  function attach(root,scope,initialRead=false) {
    const formerFocus=root.contains(document.activeElement);
    root.innerHTML=(modelMode?'<p class="quiet">Historical measurements only for this exact verified model receipt and file size. Current hardware and runtime have not been matched. No settings will be applied.</p>':
      '<summary>Benchmark history</summary><p class="quiet">Read-only reports from this device, including returned failed and canceled runs. These are past observations, never launch settings or Apply authority.</p>')+
      '<p role="status" data-history-status>No history loaded.</p><div class="actions">'+button("load",modelMode?"Load past measurements":"Load benchmark history")+
      button("prev","Previous history page")+button("next","Next history page")+'</div><ul class="tuning-history-rows'+(modelMode?' model-results':'')+'" aria-label="Saved benchmark receipts"></ul>'+
      '<section data-history-detail hidden></section>';
    const get=selector=>root.querySelector(selector);
    const visit=mounted={root,scope,hash:location.hash,events:new AbortController(),page:null,cursor:null,prior:[],pending:null,rows:[],
      nodes:{status:get("[data-history-status]"),load:get('[data-benchmark-history="load"]'),prev:get('[data-benchmark-history="prev"]'),
        next:get('[data-benchmark-history="next"]'),list:get(".tuning-history-rows"),detail:get("[data-history-detail]")}};
    show(visit);
    root.addEventListener("click",event=>{
      if(!event.isTrusted||!owns(visit)||(modelMode?!root.closest("[data-model-local-planning]")?.open:!root.open))return;
      const control=event.target.closest("[data-benchmark-history]");
      if(!control||!root.contains(control)||control.disabled||control.getAttribute("aria-disabled")==="true"||visit.pending)return;
      const name=control.dataset.benchmarkHistory;
      if(name==="load")void load(visit,null,[],control);
      else if(name==="next"&&visit.page?.before)void load(visit,visit.page.before,[...visit.prior,visit.cursor],control);
      else if(name==="prev"&&visit.prior.length)void load(visit,visit.prior.at(-1),visit.prior.slice(0,-1),control);
      else if(name==="inspect"){
        const i=Number(control.dataset.historyIndex);
        if(!Number.isSafeInteger(i)||String(i)!==control.dataset.historyIndex||!visit.rows[i])return;
        visit.nodes.detail.innerHTML=renderReport(visit.rows[i],i+1);
        visit.nodes.detail.hidden=false;
        visit.nodes.detail.querySelector("h3")?.focus();
      }
    },{signal:visit.events.signal});
    if(modelMode&&formerFocus&&document.activeElement===document.body)
      visit.nodes.load.focus({preventScroll:true});
    if(modelMode&&initialRead&&owns(visit)&&root.closest("[data-model-local-planning]")?.open)
      void load(visit,null,[],visit.nodes.load);
  }
  function unmount(){mounted?.events.abort();mounted=null;}
  return {mount(root,scope,initialRead=false){unmount();attach(root,scope,initialRead);},unmount,
    update(scope){if(mounted&&mounted.scope!==scope){
      const root=mounted.root,restore=owns(mounted)&&root.contains(document.activeElement);
      unmount();attach(root,scope);
      if(restore)root.querySelector("summary")?.focus({preventScroll:true});
    }}};
}
