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


async function verifyFilteredRowLifetime(newPage,origin) {
  const exactCss=await readFile(new URL("../../ui/library.css",import.meta.url),"utf8");
  const marker=exactCss.indexOf("\n/* Native Linux filter lifetime boundary:");
  assert.ok(marker>0);
  const prior=Buffer.from(exactCss.slice(0,marker));
  assert.equal(createHash("sha1").update("blob "+prior.length+"\0").update(prior).digest("hex"),
    "892e126cd4c65fcf0908ef6bd4684f287f51449a","exact pre-experiment flat library CSS");
  const items=await libraryFixtureItems(),ids=items.map(item=>item.id);
  const match=items.filter(item=>item.search.includes("rocm")).map(item=>item.id);
  assert.deepEqual(match,["rocm","rocm-smi"]);
  const broad=items.filter(item=>item.search.includes("r")).map(item=>item.id);
  assert.equal(broad.length,18);
  const search=page=>page.getByRole("searchbox",{name:"Search components",exact:true});
  const list=page=>page.getByRole("list",{name:"Components",exact:true});
  const openRoute=async(page,route,title)=>{
    await page.locator("nav [data-route="+route+"]").press("Enter");
    await page.getByRole("heading",{name:title,exact:true,level:1}).waitFor();
    assert.equal(await page.locator("#view").evaluate(node=>document.activeElement===node),true);
  };
  async function open(options,reference){
    const page=await newPage(options);
    try{
      if(reference){
        let served=false;
        await page.route(origin+"/library.css",route=>{
          served=true;return route.fulfill({contentType:"text/css",body:prior});
        });
        // A negative capability receipt exercises the shipped fallback,
        // against the exact preceding flat stylesheet (not a guessed CSS).
        await page.addInitScript(()=>{
          const actual=CSS.supports.bind(CSS);
          CSS.supports=(...args)=>args[0]==="overflow"&&args[1]==="clip"?false:actual(...args);
        });
        await page.goto(origin+"/#components");
        await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
        assert.equal(served,true);
      }else{
        await page.goto(origin+"/#components");
        await page.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
      }
      await page.getByRole("heading",{name:"Component library",exact:true,level:1}).waitFor();
      const supported=await page.evaluate(()=>"inert" in HTMLElement.prototype&&CSS.supports("overflow","clip")&&CSS.supports("contain","layout paint"));
      // This is the designated Chromium qualification, not a fallback-only
      // pass. The intentionally negative reference still exercises fallback.
      assert.equal(supported,!reference,reference?"Explicit unsupported reference":"Chromium must support and exercise parking");
      assert.equal(await page.locator("#catalog-list").evaluate(node=>node.hasAttribute("data-filter-parking")),!reference);
      assert.equal(await list(page).getByRole("button").count(),22);
      assert.equal(await list(page).getByRole("checkbox").count(),22);
      return {page,supported};
    }catch(error){await page.close();throw error;}
  }
  async function setTerm(page,term){
    await search(page).focus();
    await page.keyboard.press("ControlOrMeta+a");await page.keyboard.press("Backspace");
    if(term)await search(page).pressSequentially(term);
    assert.equal(await search(page).inputValue(),term);
  }
  async function snapshot(page,resetScroll=true) {
    return page.evaluate(async reset=>{
      const root=document.getElementById("catalog-list"),pane=document.querySelector(".workbench-scroll");
      const fixed=matchMedia("(min-width:791px)").matches,scroll=fixed?pane:document.scrollingElement;
      if(reset){pane.scrollTop=0;window.scrollTo(0,0);}
      if(document.fonts)await document.fonts.ready;
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const box=node=>{const b=node.getBoundingClientRect();return [b.x,b.y,b.width,b.height];};
      const controls=[...root.children];
      const visible=controls.filter(row=>!row.hidden).map(row=>({
        id:row.dataset.libraryRow,box:box(row),controls:[...row.querySelectorAll(".library-inspect,.library-pick,input,.library-row-name,.library-row-category,.library-row-version,.library-row-status")].map(node=>({box:box(node),text:node.textContent})),
        checked:row.querySelector("input")?.checked,expanded:row.querySelector("button")?.getAttribute("aria-expanded"),
        inert:row.hasAttribute("inert"),parked:row.hasAttribute("data-filter-parked")}));
      const hidden=controls.filter(row=>row.hidden).map(row=>{
        const style=getComputedStyle(row),rect=row.getBoundingClientRect();
        // The children may retain layout boxes, but no visible or interactive
        // descendant belongs to the filtered-out row.
        return {id:row.dataset.libraryRow,display:style.display,position:style.position,visibility:style.visibility,
          pointer:style.pointerEvents,overflow:style.overflow,block:rect.height,inert:row.inert,
          parked:row.hasAttribute("data-filter-parked"),
          descendants:[...row.querySelectorAll("*")].every(el=>{
            const st=getComputedStyle(el);return st.visibility==="hidden"&&st.pointerEvents==="none";
          })};
      });
      const ids=[...document.querySelectorAll("[id]")].map(n=>n.id);
      return {viewport:[innerWidth,innerHeight],scrollType:fixed?"workbench":"document",
        scroll:[scroll.scrollWidth,scroll.scrollHeight,scroll.clientWidth,scroll.clientHeight,scroll.scrollTop],
        documentWidth:document.documentElement.scrollWidth,list:box(root),all:controls.map(row=>row.dataset.libraryRow),
        focus:document.activeElement.id,visible,hidden,dupes:ids.length-new Set(ids).size,
        empty:document.getElementById("catalog-empty").hidden,tally:document.getElementById("library-results-count").textContent};
    },resetScroll);
  }
  function geometry(ref,target,expected,parking,label){
    for(const key of ["viewport","scrollType","scroll","documentWidth","all","focus","dupes","empty","tally"])
      assert.deepEqual(target[key],ref[key],label+" "+key);
    assert.deepEqual(target.all,ids);assert.equal(target.dupes,0);
    assert.deepEqual(target.visible.map(row=>row.id),expected);
    assert.deepEqual(ref.visible.map(row=>row.id),expected);
    assert.equal(target.hidden.length,22-expected.length);
    assert.ok(target.visible.every(row=>!row.inert&&!row.parked));
    assert.ok(ref.hidden.every(row=>row.display==="none"&&!row.inert&&!row.parked));
    if(parking)assert.ok(target.hidden.every(row=>row.display==="grid"&&row.position==="absolute"&&row.visibility==="hidden"&&
      row.pointer==="none"&&row.overflow==="clip"&&row.block===0&&row.inert&&row.parked&&row.descendants),
      label+" excluded rows alone retain zero-block inert noninteractive boxes");
    else assert.deepEqual(target.hidden,ref.hidden,label+" unsupported engine fallback");
    const close=(a,b,where)=>{assert.equal(a.length,b.length,where);for(let i=0;i<a.length;i++)assert.ok(Math.abs(a[i]-b[i])<=.1,where+" "+i+" "+a[i]+" vs "+b[i]);};
    close(target.list,ref.list,label+" list box");
    for(let i=0;i<ref.visible.length;i++){
      const a=ref.visible[i],b=target.visible[i];
      close(b.box,a.box,label+" row "+a.id);
      assert.deepEqual([b.checked,b.expanded],[a.checked,a.expanded],label+" row control state");
      assert.equal(b.controls.length,a.controls.length);
      for(let j=0;j<a.controls.length;j++){
        close(b.controls[j].box,a.controls[j].box,label+" row "+a.id+" control "+j);
        assert.equal(b.controls[j].text,a.controls[j].text);
      }
    }
  }
  async function ax(page){
    const snap=await list(page).ariaSnapshot(),session=await page.context().newCDPSession(page);
    try{
      const {nodes}=await session.send("Accessibility.getFullAXTree");
      const found=items.flatMap(item=>[["button",item.title],["checkbox","Select "+item.title+" for review"]]).map(([role,name])=>{
        const candidates=nodes.filter(n=>!n.ignored&&n.role?.value===role&&n.name?.value===name);
        assert.ok(candidates.length<=1,"no duplicate accessible control");
        return candidates.map(n=>({role,name,description:n.description?.value??"",checked:n.properties?.find(p=>p.name==="checked")?.value?.value??null}))[0]??null;
      }).filter(Boolean);
      return {snap,found};
    }finally{await session.detach();}
  }
  async function verifyTransitionAnchoring(a,b,width,height){
    const pages=[a,b],label=width+"x"+height+" nonzero transition";
    const same=async(expected,stage)=>{
      const reference=await snapshot(b,false),candidate=await snapshot(a,false);
      geometry(reference,candidate,expected,true,label+" "+stage);
      return {reference,candidate};
    };
    const seedScroll=page=>page.evaluate(async()=>{
      const field=document.getElementById("catalog-search"),pane=document.querySelector(".workbench-scroll");
      const scroll=matchMedia("(min-width:791px)").matches?pane:document.scrollingElement;
      field.focus({preventScroll:true});
      const position=Math.min(140,Math.floor((scroll.scrollHeight-scroll.clientHeight)/2));
      if(position<=0)throw Error("The starting catalogue must have real nonzero scroll travel.");
      scroll.scrollTop=position;
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      return {position,actual:scroll.scrollTop,focused:document.activeElement===field};
    });
    const seedBoth=async()=>{
      const reference=await seedScroll(b),candidate=await seedScroll(a);
      assert.deepEqual(candidate,reference,label+" matched nonzero scroll start");
      assert.ok(candidate.actual>0&&candidate.actual===candidate.position&&candidate.focused,label+" real focused nonzero start");
    };
    for(const page of pages)await setTerm(page,"");
    await seedBoth();
    assert.ok((await same(ids,"before trusted narrowing")).candidate.scroll[4]>0);
    for(const page of pages)await page.keyboard.insertText("r");
    await same(broad,"after trusted narrowing");
    // Reseed only while the broader filter is still in place. Clearing
    // itself must retain actual scroll behavior; no reset inside snapshot.
    await seedBoth();
    assert.ok((await same(broad,"before trusted clear")).candidate.scroll[4]>0);
    for(const page of pages){await page.keyboard.press("ControlOrMeta+a");await page.keyboard.press("Backspace");}
    await same(ids,"after trusted clear");

    // A real visible surviving row supplies a separate anchoring witness.
    // Change the same input through an explicit synthetic fixture event
    // without moving its focus or forcing the scroll owner back to the top.
    const anchor=broad.at(-3);
    const anchorStart=page=>page.evaluate(id=>{
      const row=[...document.querySelectorAll("#catalog-list > [data-library-row]")].find(el=>el.dataset.libraryRow===id);
      const control=row?.querySelector("button");
      if(!control||row.hidden)throw Error("Missing surviving owned anchor row");
      control.focus({preventScroll:true});row.scrollIntoView({block:"center"});
    },anchor);
    const update=(page,term)=>page.evaluate(value=>{
      const field=document.getElementById("catalog-search");field.value=value;
      field.dispatchEvent(new Event("input",{bubbles:true}));
    },term);
    for(const page of pages)await anchorStart(page);
    const anchoring=await same(ids,"before focused-row narrowing");
    assert.ok(anchoring.candidate.scroll[4]>0,label+" surviving row begins below the top");
    assert.equal(anchoring.candidate.focus,"library-row-"+anchor);
    for(const page of pages)await update(page,"r");
    const narrowed=await same(broad,"after focused-row narrowing");
    assert.equal(narrowed.candidate.focus,"library-row-"+anchor);
    assert.ok(narrowed.candidate.scroll[4]>0,label+" filtered surviving anchor remains at nonzero travel before clear");
    for(const page of pages)await update(page,"");
    const cleared=await same(ids,"after focused-row clear");
    assert.equal(cleared.candidate.focus,"library-row-"+anchor);
    for(const page of pages)await setTerm(page,"");
  }
  async function verifyNoAction(page,parking){
    const filterWitness=await page.evaluateHandle(()=>{
      const controller=new AbortController(),inputs=[];
      document.addEventListener("input",event=>{
        if(event.target.id==="catalog-search")inputs.push(event.isTrusted);
      },{signal:controller.signal,capture:true});
      return {read:()=>inputs.slice(),stop:()=>controller.abort()};
    });
    try{
      await setTerm(page,"rocm");
      const inputs=await filterWitness.evaluate(witness=>witness.read());
      assert.ok(inputs.length>=4&&inputs.every(Boolean),"actual trusted keyboard search inputs");
    }finally{await filterWitness.evaluate(witness=>witness.stop());await filterWitness.dispose();}
    const hidden=page.locator('#catalog-list [data-library-row="pytorch"]'),row=page.locator('#catalog-list [data-library-row="rocm"]');
    const selected=row.getByRole("checkbox",{name:"Select ROCm for review"});
    assert.equal(await hidden.evaluate(el=>el.hidden),true);
    await search(page).focus();
    assert.deepEqual(await hidden.evaluate(el=>{
      const active=document.activeElement,button=el.querySelector("button"),checkbox=el.querySelector("input");
      button.focus();checkbox.focus();button.click();checkbox.click();
      return {focus:active===document.activeElement,checked:checkbox.checked,opened:button.getAttribute("aria-expanded")};
    }),{focus:true,checked:false,opened:"false"},"filtered controls cannot activate, even through stale programmatic references");
    if(parking)assert.equal(await hidden.evaluate(el=>{
      const rect=el.querySelector("button").getBoundingClientRect();
      const x=rect.x+Math.min(rect.width/2,4),y=rect.y+Math.min(rect.height/2,4);
      const hit=document.elementFromPoint(x,y);
      return !hit||!el.contains(hit);
    }),true,"parked descendants do not own native hit testing");
    await row.locator(".library-pick").click();
    assert.equal(await selected.isChecked(),true);
    await setTerm(page,"pytorch");
    assert.equal(await row.evaluate(el=>el.hidden&&el.querySelector("input").checked),true);
    await page.getByText("1 selection is hidden by filters.",{exact:true}).waitFor();
    await setTerm(page,"");
    assert.equal(await selected.isChecked(),true);
    await row.locator(".library-pick").click();assert.equal(await selected.isChecked(),false);
    // Out-of-band state updates can retire the active row or inspector.
    // Dispatch the same filter input as a fixture control, without claiming
    // that this synthetic change was trusted user input.
    const update=term=>page.evaluate(term=>{
      const field=document.getElementById("catalog-search");field.value=term;
      field.dispatchEvent(new Event("input",{bubbles:true}));
    },term);
    const rocm=row.getByRole("button",{name:"ROCm",exact:true});
    await rocm.press("Enter");
    await page.getByRole("heading",{name:"ROCm",exact:true}).waitFor();
    await update("pytorch");
    assert.equal(await search(page).evaluate(node=>node===document.activeElement),true);
    assert.equal(await row.evaluate(el=>el.hidden&&el.querySelector("button").getAttribute("aria-expanded")==="false"),true);
    await setTerm(page,"");
    // The candidate deliberately restores an affected direct row focus.
    // The exact display:none fallback has its own browser-native behavior;
    // record it after layout settles without inventing equal restoration.
    await rocm.focus();await update("pytorch");
    const directFocus=await row.evaluate(async el=>{
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const focused=document.activeElement;
      return {target:focused===document.getElementById("catalog-search")?"search":
        focused===document.body?"body":focused===document.getElementById("view")?"main":
        focused?.id||focused?.tagName||"none",hiddenOwner:el.contains(focused)};
    });
    assert.equal(directFocus.hiddenOwner,false,"excluded row cannot retain actionable focus");
    if(parking)assert.equal(directFocus.target,"search","parked mode restores the affected row focus before inert");
    await setTerm(page,"");

    // Both arms must reject the same genuinely held pointer. The only
    // synthetic event here changes the same filter input during the press.
    const pointerWitness=await page.evaluateHandle(()=>{
      const controller=new AbortController(),pointer=[],inputs=[];
      for(const type of ["pointerdown","pointerup"])document.addEventListener(type,event=>{
        pointer.push({type,trusted:event.isTrusted,row:event.target.closest("[data-library-row]")?.dataset.libraryRow??null});
      },{signal:controller.signal,capture:true});
      document.addEventListener("input",event=>{
        if(event.target.id==="catalog-search")inputs.push(event.isTrusted);
      },{signal:controller.signal,capture:true});
      return {read:()=>({pointer,inputs}),stop:()=>controller.abort()};
    });
    try{
      await rocm.hover();await page.mouse.down();
      try{await update("pytorch");}finally{await page.mouse.up();}
      const held=await pointerWitness.evaluate(witness=>witness.read());
      assert.deepEqual(held.pointer.map(event=>[event.type,event.trusted]),[["pointerdown",true],["pointerup",true]]);
      assert.equal(held.pointer[0].row,"rocm","the press was on the exact now-excluded row");
      assert.deepEqual(held.inputs,[false],"the filter change is explicitly synthetic, pointer events are trusted");
    }finally{await pointerWitness.evaluate(witness=>witness.stop());await pointerWitness.dispose();}
    assert.equal(await row.evaluate(el=>el.hidden&&el.querySelector("button").getAttribute("aria-expanded")==="false"),true);
    assert.equal(await page.locator("#catalog-list [data-library-open][aria-expanded=true]").count(),0);
    await setTerm(page,"");
    await setTerm(page,"rocm");
    const old=await page.locator("#catalog-list").evaluateHandle(root=>[root,...root.querySelectorAll("*")]);
    try{
      await openRoute(page,"overview","Control room");
      assert.equal(await old.evaluate(nodes=>nodes.every(el=>!el.isConnected)),true);
      await openRoute(page,"components","Component library");
      assert.equal(await old.evaluate(nodes=>nodes.every(el=>!el.isConnected)),true);
      await setTerm(page,"");
      assert.equal(await list(page).getByRole("button").count(),22);
      assert.equal(await list(page).getByRole("checkbox").count(),22);
      assert.equal(await page.locator("#catalog-list [data-filter-parked],#catalog-list [inert]").count(),0);
    }finally{await old.dispose();}
    return directFocus;
  }
  const groups=[
    {options:{viewport:{width:600,height:480}},cases:[[600,480],[620,600],[621,600],[790,700],[791,700],[1149,800],[1150,800],[1600,960]]},
    {options:{viewport:{width:600,height:550},forcedColors:"active",reducedMotion:"reduce"},cases:[[600,550],[1600,960]],large:true}
  ];
  for(const group of groups){
    const candidate=await open(group.options,false);let reference;
    try{
      reference=await open(group.options,true);
      const a=candidate.page,b=reference.page;
      if(group.large)for(const page of [a,b])await page.evaluate(()=>{document.documentElement.style.fontSize="200%";});
      const retained=await a.locator("#catalog-list").evaluateHandle(root=>[...root.children].map(row=>[row,row.querySelector("button"),row.querySelector("input")]));
      try{
        for(const [width,height] of group.cases){
          for(const page of [a,b])await page.setViewportSize({width,height});
          for(const [term,expected] of [["rocm",match],["not-found-qa",[]],["",ids]]){
            for(const page of [a,b])await setTerm(page,term);
            const label=width+"x"+height+" "+(group.large?"large forced colors ":"")+term;
            geometry(await snapshot(b),await snapshot(a),expected,candidate.supported,label);
            assert.equal(await retained.evaluate(saved=>saved.every(([r,b,c],i)=>{
              const row=document.getElementById("catalog-list").children[i];
              return row===r&&row.querySelector("button")===b&&row.querySelector("input")===c;
            })),true,label+" same exact row and owned control objects");
            for(const page of [a,b]){
              assert.equal(await list(page).getByRole("button").count(),expected.length);
              assert.equal(await list(page).getByRole("checkbox").count(),expected.length);
            }
            if(width===600||width===1600)assert.deepEqual(await ax(a),await ax(b),label+" actual accessible names/roles/descriptions/state");
            // Native Tab traversal visits each and only each currently
            // matching row, in the same order as the actual manifest.
            if(!expected.length)for(const page of [a,b]){
              await search(page).focus();
              for(let i=0;i<6;i++){
                await page.keyboard.press("Tab");
                assert.equal(await page.evaluate(()=>Boolean(document.activeElement.closest("#catalog-list [data-library-row]"))),false);
              }
            }
            if(term==="rocm")for(const page of [a,b]){
              await page.getByRole("button",{name:"ROCm",exact:true}).focus();
              for(let i=0;i<expected.length;i++){
                assert.equal(await page.evaluate(()=>document.activeElement.dataset.libraryOpen),expected[i]);
                await page.keyboard.press("Tab");
                assert.equal(await page.evaluate(()=>document.activeElement.dataset.component),expected[i]);
                await page.keyboard.press("Tab");
              }
              assert.equal(await page.evaluate(()=>Boolean(document.activeElement.closest("#catalog-list [data-library-row]"))),false);
            }
          }
        }
      }finally{await retained.dispose();}
      if(!group.large)for(const [width,height] of [[600,480],[1149,800],[1600,960]]){
        for(const page of [a,b])await page.setViewportSize({width,height});
        await verifyTransitionAnchoring(a,b,width,height);
        // Verify the actual admitted prototype's compact-inline inspector,
        // just-below-dock breakpoint, and wide dock. The fallback is a
        // separate paired control, never a substitute for those cases.
        const parkedFocus=await verifyNoAction(a,true),fallbackFocus=await verifyNoAction(b,false);
        console.log("Filter direct-row focus "+width+"x"+height+": parked="+parkedFocus.target+", display:none fallback="+fallbackFocus.target);
      }
    }finally{await reference?.page.close();await candidate.page.close();}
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
  await verifyFilteredRowLifetime(newPage,origin);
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
