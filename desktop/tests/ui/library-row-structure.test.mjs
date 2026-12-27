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
