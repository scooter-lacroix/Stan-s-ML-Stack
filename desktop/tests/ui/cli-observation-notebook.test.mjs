import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";
import {decodeNotebookPage,notebookStorageMessage} from "../../ui/reports.mjs";
import {notebookRowsMarkup} from "../../ui/operations-view.mjs";

const key=n=>"cli-observation-"+String(n).padStart(20,"0")+"-"+"a".repeat(32);
const record=(n,benchmark,outcome,extra={})=>({version:1,archiveId:key(n),recordedMs:n,benchmark,
  sourceScope:"linux",transport:"bridgeCompleted",cliIdentity:"unverified",workerCleanup:"unconfirmed",
  outputTruncated:false,diagnosticsTruncated:false,outcome,...extra});
const gemm={status:"gemm",durationMs:42,peak:175.25,samples:[125,175.25,161]};
const inventory={status:"inventory",probeReported:false,devices:[{index:2,memoryGb:24,computeUnits:96}]};
const page=(rows,extra={})=>({records:rows,before:null,storedRecords:rows.length,excludedRecords:0,capacity:128,...extra});
const good=page([record(20,"gemm",gemm),record(19,"gpu-capability",inventory),
  record(18,"tensor-core",{status:"failed"}),record(17,"gemm",{status:"unusable",reason:"outputTruncated"},{outputTruncated:true})]);

test("CLI observation archive page retains closed records only, not verified measurements or actions",()=>{
  assert.deepEqual(decodeNotebookPage(good),good);
  const markup=notebookRowsMarkup(good);
  assert.equal((markup.match(/CLI identity unverified • helper cleanup not confirmed/g)??[]).length,8);
  assert.match(markup,/175.25 GFLOPS/);
  assert.match(markup,/24 GB reported memory/);
  assert.match(markup,/No performance measurement was saved/);
  assert.match(markup,/Output capture was incomplete/);
  assert.match(markup,/not a readiness verdict|did not establish readiness/);
  assert.doesNotMatch(markup,/<button|<a |data-host-op|data-notebook-action|Replay|Apply|Rank/);
  assert.match(notebookStorageMessage("full"),/128 stored entries.*not saved.*retained/);
  assert.match(notebookStorageMessage("publicationUnconfirmed"),/could not be confirmed/);
  assert.match(notebookStorageMessage("saved"),/CLI identity unverified/);
  assert.equal(notebookStorageMessage(["saved"]),"");
  assert.equal(notebookStorageMessage({saved:true}),"");
});

test("closed notebook decoder refuses malformed identity, metrics, status, cursor and nested keys",()=>{
  for(const field of ["version","archiveId","recordedMs","benchmark","sourceScope","transport","cliIdentity","workerCleanup",
    "outputTruncated","diagnosticsTruncated","outcome"]){
    const malformed=structuredClone(good);delete malformed.records[0][field];
    assert.equal(decodeNotebookPage(malformed),null,field);
  }
  for(const [field,value] of [["version",2],["recordedMs",21],["benchmark","all"],["sourceScope","wsl2"],
    ["transport","verified"],["cliIdentity","verified"],["workerCleanup","confirmed"],["outputTruncated",true],
    ["diagnosticsTruncated","false"],["archiveId","../other"]]){
    const malformed=structuredClone(good);malformed.records[0][field]=value;
    assert.equal(decodeNotebookPage(malformed),null,field);
  }
  for(const outcome of [{...gemm,extra:"x"},{...gemm,peak:0},{...gemm,peak:175},{...gemm,samples:[125,175.25]},
    {...gemm,samples:[125,175.25,0]},{...gemm,samples:[125,"175.25",161]},{...gemm,durationMs:-1},
    {...gemm,status:"memory"},{status:"failed",durationMs:1},{status:"unusable",reason:["outerContract"]},
    {status:"runtimeUnavailable",samples:[1]},{status:"unavailable",durationMs:0}]){
    assert.equal(decodeNotebookPage(page([record(20,"gemm",outcome)])),null,JSON.stringify(outcome));
  }
  for(const devices of [[...inventory.devices,...inventory.devices], [{...inventory.devices[0],index:"2"}],
    [{...inventory.devices[0],memoryGb:0}],[{...inventory.devices[0],computeUnits:0}],
    [{...inventory.devices[0],label:"private"}]]){
    assert.equal(decodeNotebookPage(page([record(20,"gpu-capability",{...inventory,devices})])),null);
  }
  const first=page([record(20,"gemm",gemm)],{before:key(13),storedRecords:9,excludedRecords:7});
  assert.deepEqual(decodeNotebookPage(first),first);
  const older=page([],{storedRecords:9,excludedRecords:1});
  assert.deepEqual(decodeNotebookPage(older,key(13)),older);
  assert.match(notebookRowsMarkup(first),/7 unreadable or invalid entries were excluded/);
  assert.match(notebookRowsMarkup(older),/1 unreadable or invalid entry was excluded/);
  assert.equal(decodeNotebookPage(first,key(20)),null);
  assert.equal(decodeNotebookPage({...first,before:key(21)}),null);
  assert.equal(decodeNotebookPage({...first,before:"../file"}),null);
  assert.equal(decodeNotebookPage({...first,before:key(13)+"\n"}),null);
  const newline=structuredClone(good);newline.records[0].archiveId+="\n";
  assert.equal(decodeNotebookPage(newline),null);
  assert.equal(decodeNotebookPage({...first,excludedRecords:8}),null);
  assert.equal(decodeNotebookPage({...good,storedRecords:257}),null);
  assert.equal(decodeNotebookPage({...good,capacity:129}),null);
  assert.equal(decodeNotebookPage({...good,records:[good.records[0],good.records[0]]}),null);
  assert.equal(decodeNotebookPage({...good,records:[...good.records].reverse()}),null);
});

test("actual notebook sync retires only its focused controls and preserves unrelated focus",()=>{
  // Source-extracted controller replay with a disposable DOM seam. Removal
  // and hiding model focus loss; the real keyboard path remains in smoke QA.
  const source=readFileSync(new URL("../../ui/operations-view.mjs",import.meta.url),"utf8");
  const start=source.indexOf("  function syncNotebook(){");
  const end=source.indexOf("  async function loadNotebook(",start);
  assert.ok(start>=0&&end>start);
  const sync=new Function("mount","notebookSupported","notebookPage","notebookPending","notebookMessage","notebookStale",
    "context","busy","nodeText","sayDisabled","notebookRowsMarkup","ownsReceiptFocus","document",
    source.slice(start,end)+"\nsyncNotebook();");
  function replay({focused,owned=true,open=true,available=true,replace=true,before=null}){
    const body={},row={},elsewhere={};
    const document={activeElement:body,body};
    const summary={open};
    const load={hidden:false,textContent:"Refresh latest observations",isConnected:true,focus(){document.activeElement=this;}};
    let olderHidden=false;
    const older={get hidden(){return olderHidden;},set hidden(value){olderHidden=value;
      if(value&&document.activeElement===older)document.activeElement=body;}};
    const records={contains:node=>node===row,set innerHTML(_){
      if(document.activeElement===row)document.activeElement=body;}};
    const controls={hidden:false,querySelector:selector=>selector.includes('"load"')?load:older,closest:()=>summary};
    const nodes={notebookRunNote:{hidden:false},notebookUnavailable:{hidden:true},notebookControls:controls,
      notebookRecords:records,notebookStatus:{}};
    const page={before};
    document.activeElement={older,row,load,elsewhere}[focused];
    sync({nodes,notebookPage:replace?{}:page},()=>available,page,null,"",false,{blocked:false},()=>false,
      (node,value)=>{node.textContent=value;},()=>{},()=>"<li>fixture</li>",()=>owned,document);
    return {focus:document.activeElement===load?"load":document.activeElement===row?"row":
      document.activeElement===older?"older":document.activeElement===elsewhere?"elsewhere":"body",olderHidden};
  }
  assert.deepEqual(replay({focused:"older"}),{focus:"load",olderHidden:true},"Last older page must return focus");
  assert.deepEqual(replay({focused:"row",before:key(10)}),{focus:"load",olderHidden:false},"Refreshed row must return focus");
  assert.equal(replay({focused:"elsewhere"}).focus,"elsewhere");
  assert.equal(replay({focused:"load"}).focus,"load");
  assert.equal(replay({focused:"older",before:key(10)}).focus,"older");
  assert.equal(replay({focused:"row",replace:false}).focus,"row");
  assert.equal(replay({focused:"row",owned:false}).focus,"body");
  assert.equal(replay({focused:"row",open:false}).focus,"body");
  assert.equal(replay({focused:"row",available:false}).focus,"body");
});
