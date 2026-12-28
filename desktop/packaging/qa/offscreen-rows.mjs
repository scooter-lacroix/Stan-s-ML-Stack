// Private, opt-in CSSOM diagnostic. None of these helpers ships in the UI.
// A fixed viewport and exact catalog are qualified before use; a resize or
// text/manifest change requires a new rule set, never a guessed intrinsic size.
import assert from "node:assert/strict";
import {inflateSync} from "node:zlib";

export const inject=(fn,...args)=>"return ("+fn.toString()+")("+args.map(v=>JSON.stringify(v)).join(",")+");";
export const rowSelector="#catalog-list > .library-row[data-library-row]";
const validId=/^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export function intrinsicRule(id,height) {
  assert.match(id,validId);
  assert.ok(Number.isFinite(height)&&height>0&&height<=2048);
  return '#catalog-list > .library-row[data-library-row="'+id+'"]:not([hidden]):not(:has(> .library-row-line > .library-inspect[aria-expanded="true"], > .library-row-line input:checked)) > .library-row-line:not(:focus-within){content-visibility:auto;contain-intrinsic-block-size:'+height+'px}';
}

// Serialized into the owned WebView, not an external page. In timing setup
// never read descendant geometry of an offscreen line after installing rules.
export function catalogState() {
  const list=document.getElementById("catalog-list");
  const pane=document.querySelector(".workbench-scroll");
  const view=document.getElementById("view");
  const search=document.getElementById("catalog-search");
  const category=document.getElementById("catalog-category");
  const tally=document.getElementById("library-results-count");
  if (location.hash!=="#components" || !list || !pane || !view || !search || !category || !tally ||
      view.parentElement!==pane || document.querySelectorAll("#catalog-list").length!==1) return null;
  const scroller=["auto","scroll"].includes(getComputedStyle(pane).overflowY)?pane:document.scrollingElement;
  const box=node=>{const r=node.getBoundingClientRect();return [r.x,r.y,r.width,r.height];};
  const rows=[...list.children].map(row=>{
    const line=row.querySelector(":scope > .library-row-line");
    const button=line?.querySelector(":scope > .library-inspect");
    const pick=line?.querySelector("input[type=checkbox]");
    if (!row.matches("li.component.library-row[data-library-row]") || !line || !button ||
        !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(row.dataset.libraryRow) ||
        row.querySelectorAll(":scope > .library-row-line").length!==1 ||
        button.dataset.libraryOpen!==row.dataset.libraryRow) return null;
    const style=getComputedStyle(line);
    const zero=["padding-top","padding-right","padding-bottom","padding-left","border-top-width",
      "border-right-width","border-bottom-width","border-left-width"].every(k=>parseFloat(style.getPropertyValue(k))===0);
    return {id:row.dataset.libraryRow,hidden:row.hidden,line:box(line),row:box(row),
      contract:zero&&style.display==="flex"&&style.writingMode==="horizontal-tb"&&style.transform==="none",
      contentVisibility:style.getPropertyValue("content-visibility"),
      intrinsic:style.getPropertyValue("contain-intrinsic-block-size"),
      name:button.getAttribute("aria-labelledby"),description:button.getAttribute("aria-describedby"),
      expanded:button.getAttribute("aria-expanded"),text:line.textContent,
      selected:pick?.checked??null,checkbox:pick?.getAttribute("aria-label")??null};
  });
  if (rows.some(row=>!row)) return null;
  // This checks actual skip semantics; mere computed 'auto' is NOT proof.
  // checkVisibility is only called off-sample; unsupported API is explicit.
  const visibleProof=rows.map((record,i)=>{
    const button=list.children[i].querySelector(":scope > .library-row-line > .library-inspect");
    if (typeof button.checkVisibility!=="function") return null;
    const skipped=button.checkVisibility({contentVisibilityAuto:true});
    const ordinary=button.checkVisibility({contentVisibilityAuto:false});
    return {skipped:ordinary&&!skipped,ordinary};
  });
  const region=scroller===pane?pane.getBoundingClientRect():{top:0,bottom:innerHeight,left:0,right:innerWidth};
  const viewportRows=rows.filter(row=>!row.hidden&&row.row[1]+row.row[3]>Math.max(0,region.top)&&row.row[1]<Math.min(innerHeight,region.bottom)
    &&row.row[0]+row.row[2]>Math.max(0,region.left)&&row.row[0]<Math.min(innerWidth,region.right)).map(row=>row.id);
  const focused=document.activeElement;
  const inspector=document.getElementById("library-inspector");
  const lineFocus=focused?.closest(".library-row-line");
  return {width:innerWidth,height:innerHeight,dpr:devicePixelRatio,
    cssSupport:CSS.supports("content-visibility","auto")&&CSS.supports("contain-intrinsic-block-size","1px")&&
      CSS.supports("selector(:has(> input:checked))"),
    colors:matchMedia("(forced-colors: active)").matches,
    motion:matchMedia("(prefers-reduced-motion: reduce)").matches,
    textScale:getComputedStyle(document.documentElement).fontSize,
    query:search.value,category:category.value,tally:tally.textContent,focus:focused?.id||focused?.getAttribute("data-component")||"",
    focusedLine:lineFocus?.parentElement?.dataset.libraryRow??null,
    scroll:{kind:scroller===pane?"workbench":"document",top:scroller.scrollTop,
      height:scroller.scrollHeight,width:scroller.scrollWidth,clientHeight:scroller.clientHeight,clientWidth:scroller.clientWidth,
      horizontal:window.scrollX,windowY:window.scrollY},
    list:box(list),search:box(search),rows,visibleProof,viewportRows,
    inspector:inspector&&!inspector.hidden?{text:inspector.textContent,
      parent:inspector.parentElement.dataset.libraryRow??inspector.parentElement.className,
      title:document.getElementById("library-inspector-title")?.textContent,geometry:box(inspector)}:null,
    hiddenSelected:document.getElementById("library-hidden-selected")?.textContent??"",
    dialogOpen:!!document.querySelector("dialog[open]")};
}
export function qualifyBaseline(state,ids) {
  assert.ok(state?.cssSupport,"required CSS declarations/selectors unavailable");
  assert.deepEqual(state.rows.map(row=>row.id),ids,"exact catalog fixture");
  assert.equal(new Set(ids).size,ids.length);
  assert.ok(ids.length>0&&ids.every(id=>validId.test(id)));
  assert.ok(state.scroll.width<=state.scroll.clientWidth&&state.scroll.horizontal===0,"actual catalog has no horizontal overflow");
  assert.equal(state.query,"");assert.equal(state.category,"");assert.equal(state.dialogOpen,false);
  assert.ok(state.inspector===null||state.inspector.title==='Component details');assert.equal(state.scroll.top,0);
  assert.ok(state.rows.every(row=>row.contract&&!row.hidden&&row.expanded==="false"&&!row.selected&&
    row.contentVisibility==="visible"&&row.line[2]>0&&row.line[3]>0&&row.line[3]<=2048),
    "all original row lines must be rendered, unselected, closed and measurable");
  return state.rows.map(row=>intrinsicRule(row.id,row.line[3]));
}

export function installRules(css) {
  if(window.__rustyQaOffscreenRows || !Array.isArray(css) || !css.length)return false;
  const matches=[...document.styleSheets].filter(sheet=>sheet.href===new URL("./app.css",document.baseURI).href);
  if(matches.length!==1||matches[0].disabled)return false;
  const sheet=matches[0],before=sheet.cssRules.length,rules=[];
  window.__rustyQaOffscreenRows={sheet,before,rules};
  for(const text of css) {
    const at=sheet.insertRule(text,sheet.cssRules.length);
    const rule=sheet.cssRules[at];
    rules.push(rule);
    if(rule.style.getPropertyValue("content-visibility")!=="auto"||
       !/^\d+(?:\.\d+)?px$/.test(rule.style.getPropertyValue("contain-intrinsic-block-size")))return false;
  }
  return true;
}

export function restoreRules() {
  const state=window.__rustyQaOffscreenRows;
  if(!state)return true;
  const {sheet,before,rules}=state;
  for(let i=sheet.cssRules.length-1;i>=0;i--)if(rules.includes(sheet.cssRules[i]))sheet.deleteRule(i);
  if(sheet.cssRules.length!==before||[...sheet.cssRules].some(rule=>rules.includes(rule)))return false;
  delete window.__rustyQaOffscreenRows;
  return true;
}
const shape=state=>({...state,visibleProof:undefined,rows:state.rows.map(({contentVisibility,intrinsic,...row})=>row)});
export function assertParity(reference,actual) {
  assert.ok(reference&&actual,"catalog snapshot missing");
  assert.deepEqual(shape(actual),shape(reference),"row geometry, scroll, identity, focus or catalog semantics changed");
}
export function proveCandidate(state) {
  assert.ok(state?.rows.length);
  const eligible=state.rows.filter(row=>!row.hidden&&!row.selected&&row.expanded==="false"&&row.id!==state.focusedLine);
  assert.ok(eligible.length&&eligible.every(row=>row.contentVisibility==="auto"&&
    /^\d+(?:\.\d+)?px$/.test(row.intrinsic)&&Math.abs(parseFloat(row.intrinsic)-row.line[3])<0.001),"candidate applied exact block-size to every eligible row");
  assert.ok(state.rows.filter(row=>!eligible.includes(row)).every(row=>row.contentVisibility==="visible"),
    "hidden/focused/selected/expanded rows retain ordinary rendering");
  const visible=new Set(state.viewportRows);
  assert.ok(state.visibleProof.every((proof,i)=>!visible.has(state.rows[i].id)||
    (proof===null||proof.ordinary&&!proof.skipped)),"viewport-visible row cannot be skipped");
  const skip=state.visibleProof.filter((proof,i)=>proof?.skipped&&eligible.includes(state.rows[i])&&!visible.has(state.rows[i].id)).length;
  return {skip,eligible:eligible.length,supported:state.visibleProof.every(p=>p!==null)};
}

// Native and Chromium PNGs: support only their observed standard RGB/RGBA
// 8-bit, noninterlaced frames. Reject unknown encodings instead of calling an
// unavailable pixel witness a pass. Pixels are decoded without screenshot
// comparisons during timing.
export function pngPixels(data) {
  assert.equal(data.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  let cursor=8,header,packed=[],ended=false;
  while(cursor+12<=data.length) {
    const size=data.readUInt32BE(cursor),kind=data.toString("ascii",cursor+4,cursor+8),start=cursor+8,end=start+size;
    assert.ok(end+4<=data.length);
    if(kind==="IHDR"){assert.equal(size,13);assert.ok(!header);header=data.subarray(start,end);}
    if(kind==="IDAT")packed.push(data.subarray(start,end));
    cursor=end+4;
    if(kind==="IEND"){assert.equal(size,0);ended=true;break;}
  }
  assert.ok(header&&packed.length&&ended&&cursor===data.length);
  const width=header.readUInt32BE(0),height=header.readUInt32BE(4),channels=header[9]===2?3:header[9]===6?4:0;
  assert.ok(width>0&&height>0&&width<=4096&&height<=4096&&channels&&header[8]===8&&
    header[10]===0&&header[11]===0&&header[12]===0);
  const stride=width*channels,raw=inflateSync(Buffer.concat(packed),{maxOutputLength:(stride+1)*height});
  assert.equal(raw.length,(stride+1)*height);
  const rgba=Buffer.alloc(width*height*4),decoded=Buffer.alloc(stride*height);
  for(let y=0;y<height;y++){
    const base=y*(stride+1),filter=raw[base];assert.ok(filter<=4);
    for(let x=0;x<stride;x++){
      const pos=y*stride+x,a=x>=channels?decoded[pos-channels]:0,b=y?decoded[pos-stride]:0,c=y&&x>=channels?decoded[pos-stride-channels]:0;
      const p=a+b-c,pa=Math.abs(p-a),pb=Math.abs(p-b),pc=Math.abs(p-c),paeth=pa<=pb&&pa<=pc?a:pb<=pc?b:c;
      decoded[pos]=(raw[base+1+x]+[0,a,b,Math.floor((a+b)/2),paeth][filter])&255;
    }
    for(let x=0;x<width;x++){
      const src=y*stride+x*channels,dst=(y*width+x)*4;
      rgba[dst]=decoded[src];rgba[dst+1]=decoded[src+1];rgba[dst+2]=decoded[src+2];rgba[dst+3]=channels===4?decoded[src+3]:255;
    }
  }
  return {width,height,rgba};
}
export function comparePng(a,b) {
  const x=pngPixels(a),y=pngPixels(b);assert.equal(x.width,y.width);assert.equal(x.height,y.height);
  let changedPixels=0,maxChannelDelta=0;
  for(let i=0;i<x.rgba.length;i+=4){
    let changed=false;
    for(let k=0;k<4;k++){const delta=Math.abs(x.rgba[i+k]-y.rgba[i+k]);if(delta)changed=true;maxChannelDelta=Math.max(maxChannelDelta,delta);}
    if(changed)changedPixels++;
  }
  return {width:x.width,height:x.height,changedPixels,maxChannelDelta};
}
