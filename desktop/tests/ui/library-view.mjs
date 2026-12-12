import assert from "node:assert/strict";

export async function verifyLibraryReplacement(newPage,origin) {
  const page=await newPage({viewport:{width:600,height:550}},null);
  const fixture=origin+"/library-fixture";
  try {
    await page.route(fixture,route=>route.fulfill({contentType:"text/html",body:'<!doctype html><html lang="en">'
      +'<title>Library host data fixture</title><link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/library.css">'
      +'<main id="fixture"></main></html>'}));
    await page.goto(fixture);
    await page.evaluate(async()=>{
      const {createLibrary,libraryFacts,libraryMarkup}=await import("/library-view.mjs");
      const root=document.getElementById("fixture");
      root.innerHTML=libraryMarkup({description:"Check fresh manifest rows",searchLabel:"Search components"});
      const control=createLibrary(root,item=>libraryFacts([["Exact receipt",item.version]]));
      const row=(id,title,version,category)=>({id,title,version,category,label:category,status:"Recorded",
        search:(id+" "+title+" "+category).toLowerCase()});
      const core=version=>row("first",version==="v1"?"First":"Renamed",version,"Core");
      const second=row("second","Second","v2","Gaming");
      const chosen=new Set(["first"]);
      window.applyLibraryFixture=revision=>control.replace(
        revision===1?[core("v1"),second]:revision===2?[core("v3"),second]:[second],chosen);
      window.filterLibraryFixture=value=>control.filter(value,"","No matching components.");
      window.observeStableInspectorRefresh=()=>{
        const inspector=root.querySelector("#library-inspector");
        const dock=root.querySelector(".library-inspector-dock");
        const active=document.activeElement;
        let focusReturns=0;
        const focus=()=>{ focusReturns++; };
        inspector.addEventListener("focusin",focus);
        const observer=new MutationObserver(()=>{});
        observer.observe(dock,{childList:true});
        observer.observe(inspector,{attributes:true,attributeFilter:["hidden"]});
        try {
          window.applyLibraryFixture(1);
          control.refreshDetail();
          const records=observer.takeRecords();
          return {
            added:records.reduce((sum,r)=>sum+r.addedNodes.length,0),
            removed:records.reduce((sum,r)=>sum+r.removedNodes.length,0),
            visibility:records.filter(r=>r.type==="attributes").length,
            sameFocus:document.activeElement===active,
            focusReturns
          };
        } finally {
          observer.disconnect();
          inspector.removeEventListener("focusin",focus);
        }
      };
      window.applyLibraryFixture(1);
      window.observeLibraryRowBindings=()=>{
        const list=root.querySelector("#catalog-list");
        const descriptor=Object.getOwnPropertyDescriptor(Element.prototype,"querySelector");
        const query=descriptor.value,reads=[0,0];
        Object.defineProperty(Element.prototype,"querySelector",{...descriptor,value(selector){
          if (this.parentElement===list) {
            if (selector==="button") reads[0]++;
            else if (selector==="[data-component]") reads[1]++;
          }
          return query.call(this,selector);
        }});
        try {
          const sample=list.firstElementChild;
          const calibrated=Boolean(sample.querySelector("button")&&sample.querySelector("[data-component]"));
          const calibration=reads.splice(0,2,0,0);
          window.applyLibraryFixture(1);
          window.filterLibraryFixture("second");
          window.filterLibraryFixture("");
          const passive=reads.splice(0,2,0,0);
          const row=control.rows.get("first");
          const owned=row.button===query.call(row.card,"button")&&row.checkbox===query.call(row.card,"[data-component]");
          const retained=row.button===query.call(row.card,"button")&&row.checkbox===query.call(row.card,"[data-component]");
          const accessed=reads.splice(0,2,0,0);
          control.replace([core("v1"),second],null);
          const native=control.rows.get("first");
          const noCheckbox=native.checkbox===null&&native.checkbox===null;
          return {calibrated,calibration,passive,owned,retained,accessed,noCheckbox,absent:reads.slice()};
        } finally {
          Object.defineProperty(Element.prototype,"querySelector",descriptor);
          window.applyLibraryFixture(1);
          window.filterLibraryFixture("");
        }
      };
      window.observeLibraryCategory=()=>{
        const select=root.querySelector("#catalog-category");
        const descriptor=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,"value");
        const writes=[];
        Object.defineProperty(select,"value",{...descriptor,set(value){
          writes.push(value);
          descriptor.set.call(this,value);
        }});
        try {
          const filterVisible=(query,category)=>{
            control.filter(query,category,"No matching components.");
            return root.querySelectorAll("#catalog-list .library-row:not([hidden])").length;
          };
          const narrowed=filterVisible("","Core");
          const selected=select.value;
          const unchanged=filterVisible("First","Core");
          const invalid=filterVisible("","unknown category");
          return {narrowed,selected,unchanged,invalid,rejectedSelection:select.value,writes};
        } finally { delete select.value; }
      };
    });
    const list=page.getByRole("list",{name:"Components",exact:true});
    assert.equal(await list.getByRole("listitem").count(),2);
    for (const width of [600,1320]) {
      if (width!==600) await page.setViewportSize({width,height:760});
      const bindings=await page.evaluate(()=>window.observeLibraryRowBindings());
      assert.deepEqual(bindings,{calibrated:true,calibration:[1,1],passive:[0,0],
        owned:true,retained:true,accessed:[1,1],noCheckbox:true,absent:[0,1]},
        "Unread controls do not cost row queries; each real or absent owned binding resolves only once.");
    }
    await page.setViewportSize({width:600,height:550});
    const first=list.getByRole("button",{name:"First",exact:true});
    await first.focus();
    await page.keyboard.press("Enter");
    const detailId=await page.locator("#library-inspector").elementHandle();
    await page.getByRole("region",{name:"First",exact:true}).getByText("v1",{exact:true}).waitFor();
    await page.evaluate(()=>window.applyLibraryFixture(2));
    assert.equal(await first.count(),0);
    const renamed=list.getByRole("button",{name:"Renamed",exact:true});
    assert.equal(await renamed.getAttribute("aria-expanded"),"true");
    assert.equal(await list.getByRole("checkbox",{name:"Select Renamed for review"}).isChecked(),true);
    const toggled=page.getByRole("region",{name:"Renamed",exact:true});
    assert.equal(await detailId.evaluate(el=>el===document.getElementById("library-inspector")),true);
    await toggled.getByText("v3",{exact:true}).waitFor();
    assert.equal(await toggled.getByRole("heading").evaluate(el=>el===document.activeElement),true);

    await page.evaluate(()=>window.filterLibraryFixture("second"));
    assert.equal(await renamed.isVisible(),false);
    assert.equal(await toggled.count(),0);
    assert.equal(await page.getByRole("searchbox").evaluate(el=>el===document.activeElement),true);
    await page.evaluate(()=>window.filterLibraryFixture(""));
    assert.equal(await list.getByRole("checkbox",{name:"Select Renamed for review"}).isChecked(),true);
    await renamed.click();
    await toggled.getByRole("button",{name:"Close details"}).click();
    assert.equal(await renamed.evaluate(el=>el===document.activeElement),true);
    await page.keyboard.press("Enter");
    await page.evaluate(()=>window.applyLibraryFixture(3));
    assert.equal(await toggled.count(),0);
    assert.equal(await page.getByRole("searchbox").evaluate(el=>el===document.activeElement),true);
    assert.equal(await list.getByRole("listitem").count(),1);

    await page.evaluate(()=>window.applyLibraryFixture(1));
    const selection=await page.evaluate(()=>window.observeLibraryCategory());
    assert.deepEqual(selection,{narrowed:1,selected:"Core",unchanged:1,invalid:2,
      rejectedSelection:"",writes:["Core","unknown category"]});

    const unchanged={added:0,removed:0,visibility:0,sameFocus:true,focusReturns:0};
    assert.equal(await page.locator("#library-inspector").isHidden(),true);
    assert.deepEqual(await page.evaluate(()=>window.observeStableInspectorRefresh()),unchanged);
    await page.setViewportSize({width:1320,height:760});
    await first.focus();
    await page.keyboard.press("Enter");
    const heading=page.getByRole("region",{name:"First",exact:true}).getByRole("heading");
    await heading.waitFor();
    assert.equal(await heading.evaluate(el=>el===document.activeElement),true);
    assert.equal(await detailId.evaluate(el=>el.parentElement.className==="library-inspector-dock"),true);
    assert.deepEqual(await page.evaluate(()=>window.observeStableInspectorRefresh()),unchanged);
    assert.equal(await heading.evaluate(el=>el===document.activeElement),true);
  } finally {await page.close();}
}

export const hostLibraryFilters = {
  searchName:"Search components",total:22,
  categorySteps:[["ArrowDown","Foundation",["rocm","rocm-smi"]],["ArrowUp",""]],
  emptyText:"No components match this search or category.",
  keys:[["r",18],["o",4],["c",2,["rocm","rocm-smi"]],["m",2],
    ["-",1,["rocm-smi"]],["x",0,[]],["y",0,[]]],
};

export async function verifyLibraryFilterStatus(page,{searchName,total,emptyText,keys,categorySteps}) {
  const count=page.locator("#library-results-count");
  assert.equal(await page.getByRole("status").and(count).count(),1,"The visible result count is itself the live region.");
  assert.equal(await count.getAttribute("aria-atomic"),"true");
  assert.equal((await count.getAttribute("aria-live"))??"polite","polite");
  const search=page.getByRole("searchbox",{name:searchName,exact:true});
  const category=page.getByRole("combobox",{name:"Category",exact:true});
  for (const input of [search,category])
    assert.equal(await input.getAttribute("aria-controls"),"catalog-list library-results-count");
  assert.equal(await search.inputValue(),"");
  assert.equal(await category.inputValue(),"");

  // Actual app nodes, and a test-only observer instead of assuming that a
  // textContent match means the app published a single status change.
  const witness=await page.evaluateHandle(()=>{
    const get=id=>document.getElementById(id);
    const list=get("catalog-list"), tally=get("library-results-count");
    const search=get("catalog-search"), category=get("catalog-category");
    const rows=[...list.children], selection=get("selection-count")?.closest('[role="status"]');
    const controller=new AbortController();
    const opts={signal:controller.signal};
    let writes=0, other=0, inputs=0, categories=0, untrusted=0, stableSelectionReads=0;
    const guardedSelection=[
      [get("selection-count"),Node.prototype,"textContent"],
      [document.querySelector('[data-action="clear"]'),HTMLButtonElement.prototype,"disabled"],
      [document.querySelector('[data-terminal="update"]'),HTMLButtonElement.prototype,"disabled"]
    ].filter(([node])=>node);
    for (const [node,prototype,key] of guardedSelection) {
      const {get:readProperty,set:writeProperty}=Object.getOwnPropertyDescriptor(prototype,key);
      Object.defineProperty(node,key,{configurable:true,
        get(){stableSelectionReads++;return readProperty.call(this);},
        set(value){writeProperty.call(this,value);}
      });
    }
    const read=(records)=>{
      for (const {target} of records) if (tally.contains(target)) writes++; else other++;
    };
    const observer=new MutationObserver(read);
    for (const node of [tally,get("announcement"),selection].filter(Boolean))
      observer.observe(node,{childList:true,subtree:true,characterData:true});
    search.addEventListener("input",event=>{inputs++; if (!event.isTrusted) untrusted++;},opts);
    category.addEventListener("change",event=>{categories++; if (!event.isTrusted) untrusted++;},opts);
    return {
      snapshot(){
        read(observer.takeRecords());
        const empty=get("catalog-empty");
        return {text:tally.textContent,items:rows.filter(row=>!row.hidden).map(row=>row.dataset.libraryRow),
          empty:empty.hidden?null:empty.textContent, active:document.activeElement.id,
          retained:tally===get("library-results-count") && search===get("catalog-search") &&
            category===get("catalog-category") && list===get("catalog-list") && list.children.length===rows.length &&
            rows.every((row,index)=>row===list.children[index]),
          writes,other,inputs,categories,untrusted,stableSelectionReads,calls:window.fixtureCalls.length,
          dialog:Boolean(document.querySelector("dialog[open]"))};
      },
      stop(){
        observer.disconnect();controller.abort();
        for (const [node,,key] of guardedSelection) delete node[key];
      },
    };
  });
  const snapshot=()=>witness.evaluate(probe=>probe.snapshot());
  try {
    let previous=await snapshot();
    const calls=previous.calls;
    let shown=total, inputs=0, categories=0;
    const verify=(current,visible,active,ids)=>{
      assert.equal(current.text,visible+" of "+total+" shown");
      assert.equal(current.items.length,visible);
      if (ids) assert.deepEqual(current.items,ids);
      assert.equal(current.empty,visible===0?emptyText:null);
      assert.equal(current.active,active);
      assert.equal(current.retained,true,"Filtering must preserve the row, input and live region nodes.");
      assert.equal(current.other,0,"Filtering must not write to the action or selection live region.");
      assert.equal(current.untrusted,0);
      assert.equal(current.calls,calls,"Filtering must not invoke host or installation work.");
      assert.equal(current.dialog,false);
    };
    verify(previous,total,"view");
    await page.keyboard.press("Tab");
    const drive=async(key,visible,active,ids)=>{
      await page.keyboard.press(key);
      const next=await snapshot();
      verify(next,visible,active,ids);
      assert.equal(next.writes-previous.writes,visible===shown?0:1,"Write the one live status only when the visible count changes.");
      assert.equal(next.stableSelectionReads,previous.stableSelectionReads,
        "Filtering must not recalculate the unchanged selection count or action availability.");
      assert.equal(next.inputs,inputs);
      assert.equal(next.categories,categories);
      shown=visible;
      previous=next;
    };

    assert.equal((await snapshot()).active,"catalog-search","Tab from the real route must reach search.");
    for (const [key,visible,ids] of keys) {
      inputs++;
      await drive(key,visible,"catalog-search",ids);
    }
    await drive("ControlOrMeta+a",0,"catalog-search");
    inputs++;
    await drive("Backspace",total,"catalog-search");
    assert.equal(await search.inputValue(),"");

    await drive("Tab",total,"catalog-category");
    for (const [key,value,ids] of categorySteps) {
      categories++;
      await drive(key,ids?.length??total,"catalog-category",ids);
      assert.equal(await category.inputValue(),value);
    }
    assert.equal(await category.inputValue(),"");
  } finally {
    await witness.evaluate(probe=>probe.stop());
    await witness.dispose();
  }
}
