import assert from "node:assert/strict";
import test from "node:test";
import {verifyComponentKeyboard} from "./native-visual-witness.mjs";

const foundation=["rocm","rocm-smi"];
const rows=[...foundation,"pytorch",...Array.from({length:19},(_,i)=>"other-"+i)];
const message="No components match this search or category.";
const controls="catalog-list library-results-count";

function fixture({alter=()=>{},loseAfterRead=()=>false}={}) {
  const state={route:"",focus:"other",search:"",category:"",selected:false};
  const inputs=[], checks=[];
  let revoked=false, previous;
  const read=()=>{
    const library=state.route==="#components", main=state.focus==="main", skip=state.focus==="skip";
    const shown=rows.filter(id=>(!state.category||foundation.includes(id))&&id.includes(state.search));
    const s={
      foreground:true,modal:false,route:state.route,focus:state.focus,
      focusOrder:["other","skip","route","main","search","category"].indexOf(state.focus),
      activeLabel:{route:"Components",skip:"Skip to main content"}[state.focus]||"",
      skipVisible:skip,heading:library?"Component library":"Control room",headingVisible:true,
      mainName:library?"Component library":"Control room",focusVisible:main,outline:"none",marker:main,
      search:library?{label:"Search components",value:state.search,type:"search",controls}:null,
      category:library?{label:"Category",value:state.category,type:"select-one",controls,
        firstOptions:[["","All categories"],["Foundation","Foundation"]]}:null,
      tally:library?{text:shown.length+" of "+rows.length+" shown",role:"status",atomic:"true",live:null,visible:true}:null,
      duplicates:library?1:0, otherStatus:library?["0 selected",""]:[], rows:library?shown:[],
      empty:library&&!shown.length?message:null
    };
    checks.push("read");
    alter(s,previous);
    if (loseAfterRead(s,previous)) revoked=true;
    return s;
  };
  const checkOwner=()=>{
    checks.push(revoked?"revoked":"owner");
    assert.equal(revoked,false,"Owned package is no longer foreground.");
  };
  const sendKey=key=>{
    assert.equal(checks.at(-1),"owner","Every dispatch must be immediately preceded by a live owner check.");
    checks.push("send");
    previous=key;
    inputs.push([state.route,state.focus,key]);
    if (key==="Return" && state.focus==="route") {
      state.route="#components";
      state.focus="main";
    } else if (key==="Return" && state.focus==="skip" && state.route==="#components") {
      state.focus="main";
    } else if (key==="Tab" && state.focus==="main") {
      state.focus="search";
    } else if (key==="Tab" && state.focus==="search") {
      state.focus="category";
    } else if (key==="Tab" && !state.route) {
      state.focus=state.focus==="skip"?"route":"skip";
    } else if (key==="shift+Tab" && state.focus==="main") {
      state.focus="route";
    } else if (key==="shift+Tab" && state.focus==="route") {
      state.focus="skip";
    } else if (key==="ctrl+a" && state.focus==="search") {
      state.selected=true;
    } else if (key==="BackSpace" && state.focus==="search" && state.selected) {
      state.search="";
      state.selected=false;
    } else if (/^[a-z]$/.test(key) && state.focus==="search") {
      state.search+=key;
    } else if (key==="Down" && state.focus==="category" && state.category==="") {
      state.category="Foundation";
    } else if (key==="Up" && state.focus==="category" && state.category==="Foundation") {
      state.category="";
    } else {
      assert.fail("Unexpected keyboard action "+key+" from "+state.focus);
    }
  };
  const until=async(predicate,label)=>{
    const value=await predicate();
    assert.ok(value,label);
    return value;
  };
  return {inputs,checks,run:()=>verifyComponentKeyboard({read,sendKey,checkOwner,until,total:rows.length,foundation})};
}

test("real adapter contract sequences route and Skip before Search, then category with one semantic tally",async()=>{
  const f=fixture();
  const result=await f.run();
  assert.equal(result.status,"verified");
  assert.match(result.scope,/no AT-SPI event or screen-reader speech proof/);
  assert.deepEqual(result.tallies,[
    {search:"",category:"",visible:22,total:22},{search:"pytorch",category:"",visible:1,total:22},
    {search:"pytorchz",category:"",visible:0,total:22},{search:"",category:"",visible:22,total:22},
    {search:"",category:"Foundation",visible:2,total:22},{search:"",category:"",visible:22,total:22}
  ]);
  assert.deepEqual(f.inputs,[
    ["","other","Tab"],["","skip","Tab"],["","route","Return"],
    ["#components","main","shift+Tab"],["#components","route","shift+Tab"],["#components","skip","Return"],
    ["#components","main","Tab"],
    ...[..."pytorchz","ctrl+a","BackSpace","Tab"].map(key=>["#components","search",key]),
    ["#components","category","Down"],["#components","category","Up"]
  ]);
});

test("wrong Search focus after a character prevents every later non-traversal send",async()=>{
  const f=fixture({alter:(s,key)=>{if (key==="p") s.focus="other";}});
  await assert.rejects(f.run(),/Wrong native focus; no activation or edit sent/);
  assert.deepEqual(f.inputs.at(-1),["#components","search","p"]);
});

test("owner change between the renderer read and the guarded dispatch prevents sending",async()=>{
  const f=fixture({loseAfterRead:(s,key)=>s.focus==="search"&&key==="p"});
  await assert.rejects(f.run(),/no longer foreground/);
  assert.deepEqual(f.inputs.at(-1),["#components","search","p"]);
  assert.deepEqual(f.checks.slice(-3),["owner","read","revoked"]);
});

test("window DOM loss or modal at start fails without even a navigation key",async()=>{
  for (const [field,value,message] of [
    ["foreground",false,/lost keyboard focus/],["modal",true,/Unexpected native workbench dialog/]
  ]) {
    const f=fixture({alter:s=>{s[field]=value;}});
    await assert.rejects(f.run(),message);
    assert.deepEqual(f.inputs,[]);
  }
});

test("a false visible tally, duplicate live region or changed secondary status fails before a filter key",async()=>{
  for (const [alter,message] of [
    [s=>{s.tally.atomic="false";},/visible tally must be the atomic status/],
    [s=>{s.tally.live="off";},/visible tally must be the atomic status/],
    [s=>{s.duplicates=2;},/Only one status/],
  ]) {
    const f=fixture({alter:s=>{if (s.focus==="search") alter(s);}});
    await assert.rejects(f.run(),message);
    assert.equal(f.inputs.at(-1)[2],"Tab");
  }
  const dirty=fixture({alter:(s,key)=>{if(key==="h") s.otherStatus=["0 selected","1 result"]; }});
  await assert.rejects(dirty.run(),/must not modify another status message/);
  assert.equal(dirty.inputs.at(-1)[2],"h");
});

test("a branded route missing the main gutter marker does not continue to Skip",async()=>{
  const f=fixture({alter:s=>{if (s.focus==="main") s.marker=false;}});
  await assert.rejects(f.run(),/visible gutter focus marker/);
  assert.deepEqual(f.inputs.at(-1),["","route","Return"]);
});
