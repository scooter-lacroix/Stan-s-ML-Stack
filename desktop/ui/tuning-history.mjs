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
export function createTuningHistory({invoke,validateReport,renderReport}) {
  let mounted=null;
  const owns=visit=>mounted===visit&&visit.hash===location.hash;
  function show(visit) {
    const {page,nodes,pending,prior}=visit;
    for(const control of [nodes.load,nodes.prev,nodes.next])control.setAttribute("aria-disabled",String(!!pending));
    nodes.prev.hidden=prior.length===0;
    nodes.next.hidden=!page?.before;
    nodes.load.textContent=page?"Refresh benchmark history":"Load benchmark history";
    if(page){
      nodes.list.innerHTML=page.reports.map((row,index)=>'<li><strong>'+esc(row.report.target.model)+'</strong><p>'+
        esc(date(row.recordedMs))+' · '+esc(state(row))+' · '+row.report.cases.length+' cases'+
        (row.cleanupConfirmed?"":" · Cleanup unconfirmed")+'</p><button type="button" class="button secondary" data-benchmark-history="inspect" data-history-index="'+index+
        '" aria-label="Inspect benchmark receipt '+(index+1)+'">Inspect benchmark receipt '+(index+1)+'</button></li>').join("");
      nodes.detail.replaceChildren();nodes.detail.hidden=true;
    }
  }
  async function load(visit,before,prior,origin) {
    if(!owns(visit)||visit.pending)return;
    const pending=visit.pending={};
    const nodes=visit.nodes;
    for(const control of [nodes.load,nodes.next,nodes.prev])control.setAttribute("aria-disabled","true");
    nodes.status.textContent="Reading saved local benchmark receipts…";
    try{
      const raw=await invoke("inference_tuning_history",{request:{before}});
      if(!owns(visit)||visit.pending!==pending)return;
      const page=decodeHistoryPage(raw,validateReport);
      if(!page||before!==null&&(page.reports.some(row=>row.archiveId>=before)||
           page.before!==null&&page.before>=before))throw Error("Invalid history receipt");
      visit.page=page;visit.cursor=before;visit.prior=prior;
      nodes.status.textContent=(page.reports.length?page.reports.length+" reports shown.":"No readable reports on this page.")+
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
        nodes.status.textContent="Local benchmark history could not be read. Retry; no saved report was changed.";
      }
    }
  }
  function attach(root,scope) {
    root.innerHTML='<summary>Benchmark history</summary><p class="quiet">Read-only reports from this device, including returned failed and canceled runs. These are past observations, never launch settings or Apply authority.</p>'+
      '<p role="status" data-history-status>No history loaded.</p><div class="actions">'+button("load","Load benchmark history")+
      button("prev","Previous history page")+button("next","Next history page")+'</div><ul class="tuning-history-rows" aria-label="Saved benchmark receipts"></ul>'+
      '<section data-history-detail hidden></section>';
    const get=selector=>root.querySelector(selector);
    const visit=mounted={root,scope,hash:location.hash,events:new AbortController(),page:null,cursor:null,prior:[],pending:null,
      nodes:{status:get("[data-history-status]"),load:get('[data-benchmark-history="load"]'),prev:get('[data-benchmark-history="prev"]'),
        next:get('[data-benchmark-history="next"]'),list:get(".tuning-history-rows"),detail:get("[data-history-detail]")}};
    show(visit);
    root.addEventListener("click",event=>{
      if(!event.isTrusted||!owns(visit)||!root.open)return;
      const control=event.target.closest("[data-benchmark-history]");
      if(!control||!root.contains(control)||control.disabled||control.getAttribute("aria-disabled")==="true"||visit.pending)return;
      const name=control.dataset.benchmarkHistory;
      if(name==="load")void load(visit,null,[],control);
      else if(name==="next"&&visit.page?.before)void load(visit,visit.page.before,[...visit.prior,visit.cursor],control);
      else if(name==="prev"&&visit.prior.length)void load(visit,visit.prior.at(-1),visit.prior.slice(0,-1),control);
      else if(name==="inspect"){
        const i=Number(control.dataset.historyIndex);
        if(!Number.isSafeInteger(i)||String(i)!==control.dataset.historyIndex||!visit.page?.reports[i])return;
        visit.nodes.detail.innerHTML=renderReport(visit.page.reports[i]);
        visit.nodes.detail.hidden=false;
        visit.nodes.detail.querySelector("h3")?.focus();
      }
    },{signal:visit.events.signal});
  }
  function unmount(){mounted?.events.abort();mounted=null;}
  return {mount(root,scope){unmount();attach(root,scope);},unmount,
    update(scope){if(mounted&&mounted.scope!==scope){
      const root=mounted.root,restore=owns(mounted)&&root.contains(document.activeElement);
      unmount();attach(root,scope);
      if(restore)root.querySelector("summary")?.focus({preventScroll:true});
    }}};
}
