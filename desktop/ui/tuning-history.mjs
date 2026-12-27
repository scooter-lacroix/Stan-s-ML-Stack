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
export function createTuningHistory({invoke,validateReport,renderReport,renderComparison=null,model=null,ownsView=()=>true}) {
  let mounted=null;
  const owns=visit=>mounted===visit&&visit.hash===location.hash&&ownsView();
  const modelMode=model!==null;
  const compareMode=!modelMode&&typeof renderComparison==="function";
  const rowsFor=page=>modelMode?measuredModelReceipts(page,model):page.reports;
  const comparisonCurrent=visit=>compareMode&&owns(visit)&&visit.root.open&&!visit.pending&&
    visit.page!==null&&visit.comparePage===visit.page&&visit.rows.length>=2;
  function comparisonButtons(visit) {
    return [...visit.nodes.list.querySelectorAll('[data-benchmark-history="select-compare"]')];
  }
  function syncComparison(visit) {
    if(!compareMode)return;
    const {nodes,selected}=visit,available=comparisonCurrent(visit);
    nodes.compareControls.hidden=visit.rows.length<2;
    const picks=comparisonButtons(visit);
    for(const control of picks){
      const chosen=selected.includes(control.dataset.historyArchive);
      control.setAttribute("aria-pressed",String(chosen));
      control.setAttribute("aria-disabled",String(!available||!chosen&&selected.length===2));
    }
    nodes.compare.setAttribute("aria-disabled",String(!available||selected.length!==2));
    nodes.compareStatus.textContent=!available?"Read the current history page before comparing receipts.":
      selected.length?selected.map((archive,index)=>{
        const ordinal=visit.rows.findIndex(row=>row.archiveId===archive)+1;
        return (index===0?"A":"B")+": receipt "+ordinal;
      }).join(" · ")+(selected.length===1?" · Choose one other receipt.":""):
      "Choose two distinct saved receipts on this page.";
  }
  function clearComparisonResult(visit,origin=null) {
    if(!compareMode)return;
    const {nodes}=visit,active=document.activeElement;
    // Focus handoff only if this exact retiring result owns current focus.
    if(owns(visit)&&nodes.compareResult.contains(active))
      (origin??(visit.root.open?nodes.load:visit.root.querySelector("summary")))?.focus({preventScroll:true});
    nodes.compareResult.replaceChildren();nodes.compareResult.hidden=true;
  }
  function retireComparison(visit,{invalidate=false,origin=null}={}) {
    if(!compareMode)return;
    visit.selected=[];
    if(invalidate)visit.comparePage=null;
    clearComparisonResult(visit,origin);
    syncComparison(visit);
  }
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
      nodes.list.innerHTML=visit.rows.map((row,index)=>{
        const inspect='<button type="button" class="button secondary" data-benchmark-history="inspect" data-history-index="'+index+
          '" aria-label="'+label+(index+1)+'">'+label+(index+1)+'</button>';
        const actions=compareMode&&visit.rows.length>=2?'<div class="actions">'+inspect+
          '<button type="button" class="button ghost" data-benchmark-history="select-compare" data-history-archive="'+esc(row.archiveId)+
          '" data-history-index="'+index+'" aria-pressed="false">Select receipt '+(index+1)+' for comparison</button></div>':inspect;
        return '<li><strong>'+esc(modelMode?date(row.recordedMs):row.report.target.model)+'</strong><p>'+
          esc(modelMode?row.report.target.device:date(row.recordedMs))+' · '+esc(state(row))+' · '+row.report.cases.length+' cases'+
          (row.cleanupConfirmed?"":" · Cleanup unconfirmed")+'</p>'+actions+'</li>';
      }).join("");
      nodes.detail.replaceChildren();nodes.detail.hidden=true;
    }
    syncComparison(visit);
  }
  async function load(visit,before,prior,origin) {
    if(!owns(visit)||visit.pending)return;
    const pending=visit.pending={};
    const nodes=visit.nodes;
    retireComparison(visit,{invalidate:true,origin:nodes.load});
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
      if(compareMode)visit.comparePage=page;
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
      const compareFocus=compareMode&&nodes.compareControls.contains(active);
      show(visit);
      if(focused&&origin.hidden||retiring&&!active.isConnected&&(document.activeElement===active||document.activeElement===document.body)||
        compareFocus&&nodes.compareControls.hidden&&(document.activeElement===active||document.activeElement===document.body))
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
        // The previous inspector can remain as historical evidence, but a
        // failed refresh never restores the retired comparison authority.
        syncComparison(visit);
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
      (compareMode?'<div class="tuning-history-compare" data-history-compare-controls hidden><h3>Compare saved benchmark runs</h3>'+
        '<p data-history-compare-status role="status"></p>'+button("compare-selected","Compare selected receipts")+
        '<div data-history-compare-result hidden></div></div>':"")+
      '<section data-history-detail hidden></section>';
    const get=selector=>root.querySelector(selector);
    const visit=mounted={root,scope,hash:location.hash,events:new AbortController(),page:null,cursor:null,prior:[],pending:null,rows:[],
      selected:[],comparePage:null,
      nodes:{status:get("[data-history-status]"),load:get('[data-benchmark-history="load"]'),prev:get('[data-benchmark-history="prev"]'),
        next:get('[data-benchmark-history="next"]'),list:get(".tuning-history-rows"),detail:get("[data-history-detail]"),
        ...(compareMode?{compareControls:get("[data-history-compare-controls]"),compareStatus:get("[data-history-compare-status]"),
          compare:get('[data-benchmark-history="compare-selected"]'),compareResult:get("[data-history-compare-result]")}:{} )}};
    show(visit);
    root.addEventListener("click",event=>{
      if(!event.isTrusted||!owns(visit)||(modelMode?!root.closest("[data-model-local-planning]")?.open:!root.open))return;
      const control=event.target.closest("[data-benchmark-history]");
      if(!control||!root.contains(control)||control.disabled||control.getAttribute("aria-disabled")==="true"||visit.pending)return;
      const name=control.dataset.benchmarkHistory;
      if(name==="load")void load(visit,null,[],control);
      else if(name==="next"&&visit.page?.before)void load(visit,visit.page.before,[...visit.prior,visit.cursor],control);
      else if(name==="prev"&&visit.prior.length)void load(visit,visit.prior.at(-1),visit.prior.slice(0,-1),control);
      else if(name==="select-compare"){
        if(!comparisonCurrent(visit)||!comparisonButtons(visit).includes(control))return;
        const i=Number(control.dataset.historyIndex),row=visit.rows[i];
        if(!Number.isSafeInteger(i)||String(i)!==control.dataset.historyIndex||!row||row.archiveId!==control.dataset.historyArchive)return;
        if(visit.selected.includes(row.archiveId))visit.selected=visit.selected.filter(id=>id!==row.archiveId);
        else if(visit.selected.length<2)visit.selected.push(row.archiveId);
        else return;
        clearComparisonResult(visit,control);syncComparison(visit);
      }else if(name==="compare-selected"){
        if(!comparisonCurrent(visit)||control!==visit.nodes.compare||visit.selected.length!==2)return;
        const pair=visit.selected.map(id=>visit.rows.find(row=>row.archiveId===id));
        if(!pair.every(Boolean)||pair[0]===pair[1])return;
        const result=visit.nodes.compareResult;
        result.innerHTML=renderComparison(pair[0],pair[1]);result.hidden=false;
        result.querySelector("h3")?.focus({preventScroll:true});
      }else if(name==="inspect"){
        const i=Number(control.dataset.historyIndex);
        if(!Number.isSafeInteger(i)||String(i)!==control.dataset.historyIndex||!visit.rows[i])return;
        visit.nodes.detail.innerHTML=renderReport(visit.rows[i],i+1);
        visit.nodes.detail.hidden=false;
        visit.nodes.detail.querySelector("h3")?.focus();
      }
    },{signal:visit.events.signal});
    if(compareMode){
      root.addEventListener("click",event=>{
        if(event.isTrusted&&owns(visit)&&root.open&&root.querySelector("summary")?.contains(event.target))
          retireComparison(visit,{origin:root.querySelector("summary")});
      },{signal:visit.events.signal});
      root.addEventListener("toggle",()=>{
        if(!owns(visit))return;
        if(!root.open)retireComparison(visit,{origin:root.querySelector("summary")});
        else syncComparison(visit);
      },{signal:visit.events.signal});
    }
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
