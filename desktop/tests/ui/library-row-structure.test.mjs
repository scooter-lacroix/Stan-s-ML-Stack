import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";
import vm from "node:vm";
import {esc} from "../../ui/presentation.mjs";
import {legacyRowMarkup,libraryFixtureItems,referenceLibraryCss} from "./library-view.mjs";

const ui=file=>readFileSync(new URL("../../ui/"+file,import.meta.url),"utf8");
const source=ui("library-view.mjs");
const begin=source.indexOf("function rowMarkup("),end=source.indexOf("\nexport function libraryFacts",begin);
assert.ok(begin>=0&&end>begin);
const rowMarkup=vm.runInNewContext("("+source.slice(begin,end).trim()+")",{esc,keyOf:id=>"library-row-"+id});
const elementCount=html=>[...html.matchAll(/<[a-z][a-z0-9-]*(?=\s|>)/g)].length;
const occurrence=(s,pattern)=>[...s.matchAll(pattern)].length;

test("the complete actual manifest retains every native control and leaf while removing 44 intermediate elements",async()=>{
  const items=await libraryFixtureItems();
  assert.equal(items.length,22);
  const selected=new Set([items[0].id,items.at(-1).id]);
  let old=0,next=0;
  for(const item of items){
    const a=legacyRowMarkup(item,selected),b=rowMarkup(item,selected);
    old+=elementCount(a);next+=elementCount(b);
    assert.equal(elementCount(a),10,item.id);
    assert.equal(elementCount(b),8,item.id);
    assert.equal(occurrence(b,/<button type="button"/g),1);
    assert.equal(occurrence(b,/<input type="checkbox"/g),1);
    assert.match(b,/^<li [^>]+ data-library-selectable[^>]*><button /);
    assert.match(b,/<\/button><label class="library-pick"><input type="checkbox" /);
    assert.ok(!b.includes("library-row-line")&&!b.includes("library-row-meta"));
    const key=esc("library-row-"+item.id);
    assert.ok(b.includes('aria-labelledby="'+key+'-name"'));
    const field=kind=>esc("library-field-"+kind+"-"+item.id);
    assert.ok(b.includes('aria-describedby="'+field("category")+' '+field("version")+' '+field("status")+'"'));
    for(const [id,value] of [[key+"-name",item.title],[field("category"),item.label],[field("version"),item.version||"Not reported"],[field("status"),item.status||"Not reported"]])
      assert.ok(b.includes('id="'+id+'">'+esc(value)+"</span>"),item.id+" "+id);
    assert.ok(b.includes('aria-controls="library-inspector" aria-expanded="false"'));
    assert.ok(b.includes('aria-label="Select '+esc(item.title)+' for review"'));
    assert.equal(b.includes(' checked>'),selected.has(item.id));
    const native=rowMarkup({...item,native:true},null);
    assert.equal(elementCount(native),6,item.id);
    assert.equal(occurrence(native,/<button type="button"/g),1);
    assert.ok(native.includes('data-native-card="'+esc(item.id)+'"'));
    assert.ok(!native.includes('data-library-selectable')&&!native.includes('<input '));
  }
  assert.deepEqual([old,next],[220,176]);
  const escaped=rowMarkup({id:"custom",title:"<x>&",label:"A&B",version:'"quoted"',status:"<script>"},new Set());
  assert.ok(escaped.includes("&lt;x&gt;&amp;")&&escaped.includes("A&amp;B")&&escaped.includes("&quot;quoted&quot;")&&escaped.includes("&lt;script&gt;"));
  assert.ok(!escaped.includes("<script>"));
  const colliding=["rocm","rocm-category","rocm-version","rocm-status"].map(id=>rowMarkup({id,title:id,label:"Core"},new Set())).join("");
  const ownedIds=[...colliding.matchAll(/(?:^|\s)id="([^"]+)"/g)].map(m=>m[1]);
  assert.equal(new Set(ownedIds).size,ownedIds.length,"Description leaf identities never collide with another component's row control");
});

test("flat track arithmetic matches the exact old nested layout at normal and enlarged text sizes",async()=>{
  const old=(await referenceLibraryCss()).toString("utf8"),next=ui("library.css");
  assert.ok(old.includes("grid-template-columns:minmax(0,1.2fr) minmax(0,1.8fr);align-items:center;gap:.5rem"));
  assert.ok(old.includes("grid-template-columns:minmax(0,1fr) minmax(0,.9fr) minmax(0,1.2fr);gap:.45rem"));
  assert.ok(next.includes("grid-template-columns:minmax(0,calc(40% - .2rem)) .5rem minmax(0,1fr) .45rem minmax(0,.9fr) .45rem minmax(0,1.2fr)"));
  assert.ok(next.includes("grid-template-columns:minmax(0,1fr) .45rem minmax(0,.9fr) .45rem minmax(0,1.2fr);row-gap:.18rem"));
  assert.ok(next.includes(".library-row.component{display:grid;grid-template-columns:minmax(0,1fr);min-inline-size:0;gap:0;padding:0}"));
  assert.ok(next.includes(".library-row.component[data-library-selectable]{grid-template-columns:minmax(0,1fr) 2.9rem}"));
  const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,a+" != "+b);
  // Actual CSS track allocation formulas; actual browser geometry is
  // independently compared with the frozen stylesheet in the hosted suite.
  for(const r of [16,20,24,32])for(const width of [180,241.25,361.5,479.75,600,980]){
    const g=.5*r,h=.45*r,oldName=(width-g)*1.2/3,oldMeta=(width-g)*1.8/3-2*h;
    const newName=.4*width-.2*r,newMeta=width-newName-g-2*h;
    close(oldName,newName);close(oldMeta,newMeta);
    for(const f of [1,.9,1.2])close(oldMeta*f/3.1,newMeta*f/3.1);
    close(newName+g+newMeta+2*h,width);
  }
});

test("native filter parking has an exact opt-in and capability fallback, isolated zero-block layout",()=>{
  const css=ui("library.css"),marker=css.indexOf("\n/* Native Linux filter lifetime boundary:");
  assert.ok(marker>0);
  assert.match(css.slice(marker),/#catalog-list\[data-filter-parking\] > \.library-row\[data-library-row\]\[hidden\]\[inert\]\[data-filter-parked\]/);
  for(const fact of ["display:grid!important","position:absolute","block-size:0","min-block-size:0","max-block-size:0",
    "margin:0","padding:0","border:0","overflow:clip","contain:layout paint","visibility:hidden!important","pointer-events:none!important"])
    assert.ok(css.slice(marker).includes(fact),fact);
  assert.doesNotMatch(css.slice(marker),/overflow:(?:auto|scroll)/);
  assert.match(ui("app.mjs"),/mount\.library\.setFilterParking\(state\.startup==="ready"&&state\.platform==="linux"&&state\.sandbox==="native"\)/);
});

test("actual filter code parks only excluded rows, preserves membership and retires focused owned controls before inert",()=>{
  const start=source.indexOf("  const canParkFiltered="),stop=source.indexOf("  let opened=",start);
  const filterStart=source.indexOf("    filter(query, value, emptyMessage)"),filterEnd=source.indexOf("    refreshDetail:",filterStart);
  assert.ok(start>=0&&stop>start&&filterStart>stop&&filterEnd>filterStart);
  const make=new Function("supports","inert",`
    const HTMLElement=function(){};
    if(inert)HTMLElement.prototype.inert=false;
    const CSS={supports:(key,value)=>supports&&((key==="overflow"&&value==="clip")||(key==="contain"&&value==="layout paint"))};
    const logs=[],body={name:"body"},document={activeElement:body};
    const list=attributes("list"),rows=new Map();
    function attributes(name){
      const values=new Set();
      return {name,values,hasAttribute:key=>values.has(key),
        setAttribute(key){values.add(key);logs.push([name,key,true]);},
        removeAttribute(key){values.delete(key);logs.push([name,key,false]);}};
    }
    function add(id,category){
      const card=attributes(id);card.dataset={libraryRow:id};let hidden=false;
      Object.defineProperty(card,"hidden",{get:()=>hidden,set:v=>{hidden=v;logs.push([id,"hidden",v]);}});
      const button={name:id,closest:()=>card};
      rows.set(id,{item:{id},card,button,visible:true,category,search:id,checked:id==="a"});
    }
    add("a","one");add("b","two");add("c","two");
    let parking=false,opened=null,appliedTerm="",appliedCategory="",visible=3,filterDirty=false;
    const category={value:""},empty={hidden:true,textContent:""},tally={textContent:""};
    const search={name:"search",closest:()=>null,focus(){document.activeElement=this;logs.push(["focus","search"]);}};
    const insideInspector={name:"inspector",closest:()=>null};
    const inspector={contains:node=>node===insideInspector};
    function select(id){opened=id;logs.push(["select",id]);}
    ${source.slice(start,stop)}
    const filter=${"function "+source.slice(filterStart,filterEnd).trim().replace(/,$/,"")};
    function snapshot(){return {visible:[...rows.values()].filter(row=>row.visible).map(row=>row.item.id),
      rows:[...rows.values()].map(row=>({id:row.item.id,hidden:row.card.hidden,parked:row.card.hasAttribute("data-filter-parked"),inert:row.card.hasAttribute("inert"),checked:row.checked})),
      list:list.hasAttribute("data-filter-parking"),focus:document.activeElement.name,tally:tally.textContent,empty:!empty.hidden,opened};}
    return {filter:(q,c="")=>filter(q,c,"No matches"),setFilterParking,snapshot,logs,
      focus(id){document.activeElement=id==="inspector"?insideInspector:id==="search"?search:rows.get(id).button;},
      inspect(id){opened=id;document.activeElement=insideInspector;}};
  `);
  const parked=make(true,true);parked.setFilterParking(true);parked.inspect("a");parked.logs.length=0;
  parked.filter("b");
  assert.deepEqual(parked.snapshot(),{visible:["b"],rows:[
    {id:"a",hidden:true,parked:true,inert:true,checked:true},
    {id:"b",hidden:false,parked:false,inert:false,checked:false},
    {id:"c",hidden:true,parked:true,inert:true,checked:false}],
    list:true,focus:"search",tally:"1 of 3 shown",empty:false,opened:null});
  assert.ok(parked.logs.findIndex(x=>x[0]==="focus")<parked.logs.findIndex(x=>x[0]==="a"&&x[1]==="inert"));
  assert.ok(parked.logs.findIndex(x=>x[0]==="select")<parked.logs.findIndex(x=>x[0]==="a"&&x[1]==="inert"));
  parked.logs.length=0;parked.filter("bb");
  assert.equal(parked.snapshot().empty,true);
  assert.equal(parked.logs.some(x=>x[0]==="focus"),false);
  parked.logs.length=0;parked.filter("");
  assert.deepEqual(parked.snapshot().visible,["a","b","c"]);
  assert.ok(parked.snapshot().rows.every(r=>!r.inert&&!r.parked&&!r.hidden));
  assert.equal(parked.snapshot().rows[0].checked,true);
  parked.focus("a");parked.filter("b");assert.equal(parked.snapshot().focus,"search");
  parked.setFilterParking(false);
  assert.equal(parked.snapshot().list,false);
  assert.ok(parked.snapshot().rows.every(r=>!r.parked&&!r.inert));
  assert.deepEqual(parked.snapshot().visible,["b"]);
  parked.setFilterParking(true);
  assert.deepEqual(parked.snapshot().rows.filter(r=>r.parked).map(r=>r.id),["a","c"]);
  for(const [supports,inert,admit] of [[false,true,true],[true,false,true],[true,true,false]]){
    const fallback=make(supports,inert);fallback.setFilterParking(admit);fallback.filter("b");
    assert.equal(fallback.snapshot().list,false);
    assert.deepEqual(fallback.snapshot().visible,["b"]);
    assert.ok(fallback.snapshot().rows.every(r=>!r.parked&&!r.inert));
  }
  // These two exact ownership guards also refuse programmatic or delayed
  // operations on an excluded row regardless of CSS capabilities.
  assert.match(source,/if\(row\?\.visible&&row\.button===option\)select/);
  assert.match(ui("app.mjs"),/if \(!row\.visible\|\|state\.platform==="linux"/);
});
