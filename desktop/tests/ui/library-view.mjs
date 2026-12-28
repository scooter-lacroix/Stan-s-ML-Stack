import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {createHash} from "node:crypto";
import {join} from "node:path";
import {esc,indexCatalog} from "../../ui/presentation.mjs";


// Frozen reference for the former 7e8dfc93 library CSS and 16c792be row
// markup. Test pages alone use this reference; no product layout override.
export function legacyRowMarkup(item, selected) {
  const id=esc(item.id), name=esc(item.title), rowId=esc("library-row-"+item.id);
  return '<li class="component library-row" data-library-row="'+id+'"'+(item.native?' data-native-card="'+id+'"':'')+'>'
    +'<div class="library-row-line"><button type="button" class="library-inspect" id="'+rowId+'" data-library-open="'+id+'"'
    +' aria-labelledby="'+rowId+'-name" aria-describedby="'+rowId+'-meta" aria-controls="library-inspector" aria-expanded="false">'
    +'<span class="library-row-name" id="'+rowId+'-name">'+name+'</span><span class="library-row-meta" id="'+rowId+'-meta">'
    +'<span class="library-row-category">'+esc(item.label)+'</span><span class="library-row-version">'+esc(item.version||"Not reported")+'</span>'
    +'<span class="library-row-status">'+esc(item.status||"Not reported")+'</span></span></button>'
    +(selected?'<label class="library-pick"><input type="checkbox" aria-label="Select '+name+' for review" data-component="'+id+'"'
      +(selected.has(item.id)?' checked':'')+'></label>':'')+'</div></li>';
}

export async function libraryFixtureItems() {
  const manifest=JSON.parse(await readFile(new URL("../../../rusty-stack/src/core/fixtures/baseline_manifest.json",import.meta.url),"utf8"));
  return indexCatalog(manifest.components.map(item=>({
    id:item.id,version:item.version,category:item.category,validationTier:item.validation_tier,
    dependencies:item.dependencies??[],exclusiveGroup:item.exclusive_group??"",minRocmVersion:item.min_rocm_version??""
  })));
}

export async function referenceLibraryCss() {
  const css=await readFile(new URL("./library-row-layout-reference.css",import.meta.url));
  const blob=createHash("sha1").update("blob "+css.length+"\0").update(css).digest("hex");
  assert.equal(blob,"7e8dfc93a076df7adf1d60c6774f103757f311ed","Reference is the exact prior product stylesheet, not a guessed layout");
  return css;
}

async function verifyFlatRowLayout(newPage,origin) {
  const items=await libraryFixtureItems(),ids=items.map(item=>item.id);
  assert.equal(items.length,22);
  const gold=items.map(item=>({id:item.id,markup:legacyRowMarkup(item,new Set())}));
  const css=await referenceLibraryCss();
  const output=process.env.QA_OUTPUT;
  if(output)await mkdir(output,{recursive:true});
  async function open(options,legacy){
    const page=await newPage(options);
    let served=false;
    if(legacy)await page.route(origin+"/library.css",route=>{
      served=true;return route.fulfill({contentType:"text/css",body:css});
    });
    try {
      await page.goto(origin+"/#components");
      await page.getByRole("heading",{name:"Component library",exact:true,level:1}).waitFor();
      await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
      const list=page.getByRole("list",{name:"Components",exact:true});
      assert.equal(await list.getByRole("listitem").count(),22);
      assert.equal(await list.getByRole("button").count(),22);
      assert.equal(await list.getByRole("checkbox").count(),22);
      if(legacy){
        assert.equal(served,true);
        // Rebuild only the old noninteractive structure in the reference
        // page, with the exact old markup and existing real owned controls.
        // Do not replace button/input objects or their controller bindings.
        const result=await page.evaluate(golden=>{
          const rows=[...document.querySelector("#catalog-list").children];
          return rows.map((row,i)=>{
            const original=document.createElement("template");
            original.innerHTML=golden[i].markup;
            const old=original.content.firstElementChild,line=old.firstElementChild;
            const button=row.querySelector(":scope > .library-inspect"),pick=row.querySelector(":scope > .library-pick");
            if(!button||!pick||old.dataset.libraryRow!==row.dataset.libraryRow)return false;
            const oldButton=line.querySelector("button");
            button.setAttribute("aria-describedby",oldButton.getAttribute("aria-describedby"));
            button.replaceChildren(...oldButton.childNodes);
            row.removeAttribute("data-library-selectable");
            line.replaceChildren(button,pick);
            row.replaceChildren(line);
            // Compare all exact role/name/description source attributes and
            // old wrapper/text order against the reference's parsed markup.
            const expected=document.createElement("template");expected.innerHTML=golden[i].markup;
            return row.outerHTML===expected.content.firstElementChild.outerHTML;
          });
        },gold);
        assert.equal(result.length,22);
        assert.ok(result.every(Boolean),"Reference uses exact legacy rows with the existing owned controls");
      }
      return page;
    }catch(error){await page.close();throw error;}
  }
  async function settle(page) {
    await page.evaluate(async()=>{
      document.querySelector(".workbench-scroll").scrollTop=0;window.scrollTo(0,0);
      if(document.fonts)await document.fonts.ready;
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    });
  }
  async function snapshot(page,legacy,opened) {
    const result=await page.evaluate(({legacy,opened})=>{
      const box=node=>{const r=node.getBoundingClientRect();return [r.x,r.y,r.width,r.height];};
      const style=node=>{
        const s=getComputedStyle(node);
        return [s.fontFamily,s.fontSize,s.fontWeight,s.lineHeight,s.color,s.backgroundColor,
          s.borderInlineStartWidth,s.borderInlineStartColor,s.overflowWrap,s.fontVariantNumeric];
      };
      const list=document.getElementById("catalog-list"),pane=document.querySelector(".workbench-scroll");
      const allIds=[...document.querySelectorAll("[id]")].map(n=>n.id);
      const rowData=[...list.children].map(row=>{
        const button=row.querySelector(".library-inspect"),label=row.querySelector(".library-pick"),input=label.querySelector("input");
        const fields=["name","category","version","status"].map(name=>button.querySelector(".library-row-"+name));
        return {id:row.dataset.libraryRow,box:box(row),button:box(button),label:box(label),input:box(input),
          fields:fields.map(f=>({geometry:box(f),style:style(f),text:f.textContent})),
          buttonStyle:style(button),labelStyle:style(label),inputStyle:style(input),
          count:1+row.querySelectorAll("*").length,checked:input.checked,
          direct:button.parentElement===row&&label.parentElement===row,
          expanded:button.getAttribute("aria-expanded"),
          describedBy:button.getAttribute("aria-describedby").split(/\s+/).map(id=>document.getElementById(id)?.textContent),
          namedBy:document.getElementById(button.getAttribute("aria-labelledby"))?.textContent};
      });
      const scroll=matchMedia("(min-width:791px)").matches?pane:document.scrollingElement;
      const inspector=document.getElementById("library-inspector");
      return {viewport:[innerWidth,innerHeight],list:box(list),
        scroll:[scroll.scrollWidth,scroll.scrollHeight,scroll.clientWidth,scroll.clientHeight,scroll.scrollTop],
        documentWidth:document.documentElement.scrollWidth,rows:rowData,
        duplicateIds:allIds.length-new Set(allIds).size,focus:document.activeElement.id||"",
        inspector:opened?{box:box(inspector),parent:inspector.parentElement.dataset.libraryRow??inspector.parentElement.className}:null};
    },{legacy,opened});
    assert.deepEqual(result.rows.map(row=>row.id),ids);
    assert.equal(result.duplicateIds,0);
    // Exclude the inline inspector descendants when it is open. Its exact
    // geometry is checked independently below; no element or control hidden.
    assert.ok(result.rows.filter(row=>row.expanded==="false").every(row=>row.count===(legacy?10:8)));
    assert.ok(result.rows.every(row=>row.direct===!legacy));
    // Exact comparison with the legacy page also preserves the existing
    // overflow/scroll extent; do not invent a new baseline at text scale.
    return result;
  }
  function verifyGeometry(reference,candidate,label) {
    assert.deepEqual(candidate.viewport,reference.viewport,label);
    assert.deepEqual(candidate.scroll,reference.scroll,label+" scroll extent/position");
    assert.equal(candidate.documentWidth,reference.documentWidth,label);
    const close=(a,b,where)=>{
      assert.equal(a.length,b.length);
      // Layout units round separately when nesting is removed. A tenth
      // CSS pixel is subpixel; whole-pixel differences never qualify.
      for(let i=0;i<a.length;i++)assert.ok(Math.abs(a[i]-b[i])<=.1,where+" "+i+" "+a[i]+" vs "+b[i]);
    };
    close(candidate.list,reference.list,label+" list");
    for(let i=0;i<reference.rows.length;i++){
      const a=reference.rows[i],b=candidate.rows[i],where=label+" "+a.id;
      for(const key of ["box","button","label","input"])close(b[key],a[key],where+" "+key);
      for(const key of ["buttonStyle","labelStyle","inputStyle","checked","expanded","namedBy"])assert.deepEqual(b[key],a[key],where+" "+key);
      assert.deepEqual(b.describedBy,b.fields.slice(1).map(f=>f.text),where+" ordered leaf descriptions");
      assert.deepEqual(a.describedBy,[a.fields.slice(1).map(f=>f.text).join("")],where+" exact legacy metadata wrapper");
      assert.deepEqual(b.fields.map(f=>f.text),a.fields.map(f=>f.text),where+" metadata");
      for(let j=0;j<4;j++){close(b.fields[j].geometry,a.fields[j].geometry,where+" field "+j);assert.deepEqual(b.fields[j].style,a.fields[j].style,where+" style "+j);}
    }
    assert.equal(candidate.focus,reference.focus,label+" focus");
    assert.equal(Boolean(candidate.inspector),Boolean(reference.inspector),label);
    if(reference.inspector){
      close(candidate.inspector.box,reference.inspector.box,label+" inspector");
      assert.equal(candidate.inspector.parent,reference.inspector.parent,label+" dock");
    }
  }
  // Actual Chromium accessibility data, not inferred from aria attributes.
  async function ax(page){
    const list=page.getByRole("list",{name:"Components",exact:true}),snap=await list.ariaSnapshot();
    const session=await page.context().newCDPSession(page);
    try{
      const {nodes}=await session.send("Accessibility.getFullAXTree");
      const result=items.flatMap(item=>[
        ["button",item.title],["checkbox","Select "+item.title+" for review"]
      ]).map(([role,name])=>{
        const matching=nodes.filter(n=>!n.ignored&&n.role?.value===role&&n.name?.value===name);
        assert.equal(matching.length,1,role+" "+name);
        const n=matching[0];
        return {role,name,description:n.description?.value??"",checked:n.properties?.find(p=>p.name==="checked")?.value?.value??null};
      });
      assert.equal(result.length,44);return {snap,result};
    }finally{await session.detach();}
  }
  async function keyboardAll(page){
    const first=page.getByRole("button",{name:items[0].title,exact:true});
    await first.focus();
    for(let i=0;i<items.length;i++){
      const id=items[i].id;
      assert.equal(await page.evaluate(()=>document.activeElement.dataset.libraryOpen),id);
      await page.keyboard.press("Tab");
      assert.equal(await page.evaluate(()=>document.activeElement.dataset.component),id);
      if(i+1<items.length)await page.keyboard.press("Tab");
    }
  }
  async function openInspector(page){
    const inspect=page.getByRole("button",{name:"ROCm",exact:true});
    await inspect.focus();await page.keyboard.press("Enter");
    const heading=page.getByRole("region",{name:"ROCm",exact:true}).getByRole("heading",{name:"ROCm",exact:true});
    await heading.waitFor();
    assert.equal(await heading.evaluate(node=>node===document.activeElement),true);
  }
  async function closeInspector(page){
    await page.keyboard.press("Escape");
    const inspect=page.getByRole("button",{name:"ROCm",exact:true});
    assert.equal(await inspect.getAttribute("aria-expanded"),"false");
    assert.equal(await inspect.evaluate(node=>node===document.activeElement),true);
    await page.locator("#view").focus();
  }
  async function pickAndInspect(page){
    const row=page.locator('[data-library-row="rocm"]');
    const pick=row.getByRole("checkbox",{name:"Select ROCm for review",exact:true});
    const inspect=row.getByRole("button",{name:"ROCm",exact:true});
    await row.locator(".library-pick").click();assert.equal(await pick.isChecked(),true);
    assert.equal(await inspect.getAttribute("aria-expanded"),"false");
    await row.locator(".library-pick").click();assert.equal(await pick.isChecked(),false);
    await inspect.click();assert.equal(await inspect.getAttribute("aria-expanded"),"true");
    assert.equal(await pick.isChecked(),false);await closeInspector(page);
    await inspect.focus();await page.keyboard.press("Tab");assert.equal(await pick.evaluate(el=>el===document.activeElement),true);
    await page.keyboard.press("Space");assert.equal(await pick.isChecked(),true);
    await page.keyboard.press("Space");assert.equal(await pick.isChecked(),false);
    await page.locator("#view").focus();
  }
  const groups=[
    {tag:"normal",options:{viewport:{width:600,height:480}},
      cases:[[600,480],[620,600],[621,600],[790,700],[791,700],[1149,800],[1150,800],[1600,960]]},
    {tag:"forced-large",options:{viewport:{width:600,height:550},forcedColors:"active",reducedMotion:"reduce"},
      cases:[[600,550],[1600,960]],large:true}
  ];
  for(const group of groups){
    const candidate=await open(group.options,false);let reference;
    try {
      reference=await open(group.options,true);
      if(group.large)for(const page of [candidate,reference])await page.evaluate(()=>{document.documentElement.style.fontSize="200%";});
      for(const [width,height] of group.cases){
        for(const page of [candidate,reference]){
          await page.setViewportSize({width,height});await page.locator("#view").focus();await settle(page);
        }
        const tag=group.tag+"-"+width+"x"+height;
        verifyGeometry(await snapshot(reference,true,false),await snapshot(candidate,false,false),tag);
        if(width===600||width===1600){
          assert.deepEqual(await ax(candidate),await ax(reference),tag+" full accessible names/descriptions/roles/order");
          if(output)for(const [name,page] of [["legacy",reference],["flat",candidate]])await page.screenshot({path:join(output,"catalog-layout-"+name+"-"+tag+".png"),animations:"disabled",caret:"hide"});
        }
        for(const page of [candidate,reference]){await openInspector(page);await settle(page);}
        verifyGeometry(await snapshot(reference,true,true),await snapshot(candidate,false,true),tag+" inspector");
        for(const page of [candidate,reference])await closeInspector(page);
      }
      if(!group.large)for(const page of [candidate,reference]){await keyboardAll(page);await pickAndInspect(page);}
    }finally{await reference?.close();await candidate.close();}
  }
}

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
      window.observeUnselectableRowLayout=()=>{
        control.replace([core("v1"),second],null);
        try {
          return [...root.querySelector("#catalog-list").children].map(row=>{
            const button=row.querySelector(":scope > button");
            const a=row.getBoundingClientRect(),b=button.getBoundingClientRect();
            return {direct:button.parentElement===row,checkbox:Boolean(row.querySelector("input[type=checkbox]")),
              left:Math.abs(a.left-b.left),width:Math.abs(a.width-b.width)};
          });
        } finally {window.applyLibraryFixture(1);window.filterLibraryFixture("");}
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
      const native=await page.evaluate(()=>window.observeUnselectableRowLayout());
      assert.equal(native.length,2);
      assert.ok(native.every(row=>row.direct&&!row.checkbox&&row.left<=.1&&row.width<=.1),
        "An unselectable native row has no empty checkbox track and keeps one full-width inspect control.");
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
  await verifyFlatRowLayout(newPage,origin);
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
