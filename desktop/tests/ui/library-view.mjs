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
      window.applyLibraryFixture(1);
      window.observeLibraryCategory=()=>{
        const select=root.querySelector("#catalog-category");
        const descriptor=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,"value");
        const writes=[];
        Object.defineProperty(select,"value",{...descriptor,set(value){
          writes.push(value);
          descriptor.set.call(this,value);
        }});
        try {
          const narrowed=control.filter("","Core","No matching components.");
          const selected=select.value;
          const unchanged=control.filter("First","Core","No matching components.");
          const invalid=control.filter("","unknown category","No matching components.");
          return {narrowed,selected,unchanged,invalid,rejectedSelection:select.value,writes};
        } finally { delete select.value; }
      };
    });
    const list=page.getByRole("list",{name:"Components",exact:true});
    assert.equal(await list.getByRole("listitem").count(),2);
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
  } finally {await page.close();}
}
