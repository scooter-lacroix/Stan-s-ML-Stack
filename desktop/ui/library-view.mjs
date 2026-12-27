// One connected list and one inspector per mounted library. The inspector
// docks beside the list on wide windows and moves below the chosen row on
// compact windows. No duplicate details, connected off-route copy or timer.
import {esc} from "./presentation.mjs";

const sideBySide = "(min-width: 1150px)";
const keyOf = id => "library-row-"+id;

export function libraryMarkup({description, searchLabel, query="", extras="", context="", selection=""}) {
  return '<section class="component-library" aria-labelledby="page-title">'
    +'<header class="library-title"><p class="eyebrow">02 / Library</p><h1 id="page-title">Component library</h1><p>'+esc(description)+'</p></header>'
    +'<div class="library-tools"><div><label for="catalog-search">'+esc(searchLabel)+'</label>'
    +'<input id="catalog-search" aria-controls="catalog-list library-results-count" type="search" maxlength="100" value="'+esc(query)+'" placeholder="Name, ID or category"></div>'
    +'<div><label for="catalog-category">Category</label><select id="catalog-category" aria-controls="catalog-list library-results-count"><option value="">All categories</option></select></div>'
    +(extras?'<div class="library-tools-extra">'+extras+'</div>':'')+'</div>'+context+selection
    +'<div class="library-layout"><div class="library-index"><div class="library-index-cap"><h2>Components</h2><span id="library-results-count" role="status" aria-atomic="true"></span></div>'
    +'<p class="library-read-key">'+(selection?'Catalog version and validation tier below are not installed status.':'Recipe version and the latest local observation are shown below.')+'</p>'
    +'<ul id="catalog-list" class="library-list" role="list" aria-label="Components"></ul>'
    +'<p id="catalog-empty" class="library-empty" hidden></p></div><div class="library-inspector-dock"></div></div></section>';
}

function rowMarkup(item, selected) {
  const id=esc(item.id), name=esc(item.title), rowId=esc(keyOf(item.id));
  // Description leaves have their own namespace, not component row IDs.
  const categoryId=esc("library-field-category-"+item.id),versionId=esc("library-field-version-"+item.id),statusId=esc("library-field-status-"+item.id);
  // A single row grid and a single inspect grid keep both native controls
  // and all text, without remounting a row-line or nested metadata wrapper.
  return '<li class="component library-row" data-library-row="'+id+'"'+(selected?' data-library-selectable':'')
    +(item.native?' data-native-card="'+id+'"':'')+'>'
    +'<button type="button" class="library-inspect" id="'+rowId+'" data-library-open="'+id+'"'
    +' aria-labelledby="'+rowId+'-name" aria-describedby="'+categoryId+' '+versionId+' '+statusId+'" aria-controls="library-inspector" aria-expanded="false">'
    +'<span class="library-row-name" id="'+rowId+'-name">'+name+'</span>'
    +'<span class="library-row-category" id="'+categoryId+'">'+esc(item.label)+'</span>'
    +'<span class="library-row-version" id="'+versionId+'">'+esc(item.version||"Not reported")+'</span>'
    +'<span class="library-row-status" id="'+statusId+'">'+esc(item.status||"Not reported")+'</span></button>'
    +(selected?'<label class="library-pick"><input type="checkbox" aria-label="Select '+name+' for review" data-component="'+id+'"'
      +(selected.has(item.id)?' checked':'')+'></label>':'')+'</li>';
}

export function libraryFacts(pairs) {
  return '<dl class="library-facts">'+pairs.filter(([,value])=>value).map(([key,value])=>'<div><dt>'+esc(key)+'</dt><dd>'+esc(value)+'</dd></div>').join("")+'</dl>';
}

// Most visits only browse and filter. Bind row controls on first use, and
// discard those bindings with the row when its manifest is replaced.
class LibraryRow {
  #button;
  #checkbox;
  constructor(item,card) {
    this.item=item;
    this.title=item.title;
    this.search=item.search;
    this.category=item.category;
    this.card=card;
    this.visible=true;
  }
  get button() {
    if (this.#button===undefined) this.#button=this.card.querySelector("button");
    return this.#button;
  }
  get checkbox() {
    if (this.#checkbox===undefined) this.#checkbox=this.card.querySelector("[data-component]");
    return this.#checkbox;
  }
}

export function createLibrary(root, details, detailChanged = null, retained = null) {
  const list=root.querySelector("#catalog-list");
  const empty=root.querySelector("#catalog-empty");
  const tally=root.querySelector("#library-results-count");
  const search=root.querySelector("#catalog-search");
  const category=root.querySelector("#catalog-category");
  const dock=root.querySelector(".library-inspector-dock");
  const media=matchMedia(sideBySide);
  const controller=new AbortController();
  // A retained shell is accepted only after the caller remounts its exact
  // nodes. A fresh controller owns every listener, never the previous visit.
  if (retained && (retained.list!==list || retained.search!==search ||
      retained.category!==category || retained.dock!==dock || retained.inspector.parentNode!==dock)) {
    throw new Error("Retained component library does not match its mounted nodes");
  }
  const inspector=retained?.inspector??document.createElement("section");
  if (!retained) {
    inspector.className="library-inspector";
    inspector.id="library-inspector";
    inspector.setAttribute("aria-labelledby","library-inspector-title");
    dock.append(inspector);
  }
  const rows=retained?.rows??new Map();
  let parking=false;
  // Only an explicitly admitted native Linux catalogue can opt into the
  // filtered-row layout lifetime. Unsupported engines retain display:none.
  const canParkFiltered=typeof HTMLElement!=="undefined"&&"inert" in HTMLElement.prototype&&
    typeof CSS!=="undefined"&&typeof CSS.supports==="function"&&CSS.supports("overflow","clip")&&CSS.supports("contain","layout paint");
  function parkExcluded(row,parked) {
    if(parked) {
      row.card.setAttribute("inert","");
      row.card.setAttribute("data-filter-parked","");
    } else {
      row.card.removeAttribute("data-filter-parked");
      row.card.removeAttribute("inert");
    }
  }
  function setFilterParking(requested) {
    const enabled=requested===true&&canParkFiltered;
    if(enabled===parking&&list.hasAttribute("data-filter-parking")===enabled)return;
    parking=enabled;
    if(enabled)list.setAttribute("data-filter-parking","");
    else list.removeAttribute("data-filter-parking");
    // A capability change may occur after a filter was already applied.
    // Rows stay logically hidden while acquiring/releasing their parking box.
    for(const row of rows.values())if(!row.visible)parkExcluded(row,enabled);
  }
  let opened=null, body=retained?.body??"";
  let optionsKey=retained?.optionsKey??"", appliedTerm="", appliedCategory="",
    visible=retained?rows.size:0, filterDirty=false;

  function dockInspector() {
    const row=rows.get(opened)?.card;
    const wide=media.matches;
    const parent=wide||!row ? dock : row;
    if (inspector.parentNode!==parent) {
      const active=document.activeElement;
      const retained=inspector.contains(active);
      parent.append(inspector);
      if (retained && active.isConnected && document.activeElement!==active) active.focus({preventScroll:true});
    }
    const hidden=!opened&&!wide;
    if (inspector.hidden!==hidden) inspector.hidden=hidden;
  }

  function paintDetail() {
    const row=rows.get(opened);
    const next=row ? '<header class="library-detail-head"><div><p>COMPONENT / '+esc(row.item.label)+'</p>'
      +'<h2 id="library-inspector-title" tabindex="-1">'+esc(row.title)+'</h2></div>'
      +'<button type="button" class="library-close" data-library-close id="library-close">Close details</button></header>'
      +details(row.item) : '<div class="library-unselected"><h2 id="library-inspector-title">Component details</h2>'
      +'<p>Choose a component to see its details.</p></div>';
    const changed=next!==body;
    if (changed) { inspector.innerHTML=next; body=next; }
    dockInspector();
    if (changed && detailChanged) detailChanged(inspector,row?.item);
  }

  function select(id, moveFocus) {
    rows.get(opened)?.button.setAttribute("aria-expanded","false");
    rows.get(opened)?.button.removeAttribute("aria-current");
    opened=id;
    if (id) {
      rows.get(id)?.button.setAttribute("aria-expanded","true");
      rows.get(id)?.button.setAttribute("aria-current","true");
    }
    paintDetail();
    if (moveFocus) inspector.querySelector("#library-inspector-title")?.focus();
  }

  function dismiss() {
    const origin=rows.get(opened);
    select(null,false);
    const target=origin?.visible?origin.button:search;
    target.focus();
  }

  root.addEventListener("click",event=>{
    const option=event.target.closest("[data-library-open],[data-library-close]");
    if (!option || !root.contains(option)) return;
    if (option.hasAttribute("data-library-close")) dismiss();
    else {
      const row=rows.get(option.dataset.libraryOpen);
      if(row?.visible&&row.button===option)select(option.dataset.libraryOpen,true);
    }
  },{signal:controller.signal});
  root.addEventListener("keydown",event=>{
    if (event.key==="Escape" && opened && inspector.contains(event.target) && !event.defaultPrevented) {
      event.preventDefault(); dismiss();
    }
  },{signal:controller.signal});
  media.addEventListener("change",dockInspector);
  paintDetail();

  return {
    rows,
    setFilterParking,
    open(id) { if (!rows.get(id)?.visible) return false; select(id,true); return true; },
    replace(items, selected) {
      // Restore focus to the same control when it still exists, never to
      // a different component after the manifest removes the active one.
      const active=document.activeElement;
      const previous=active?.closest("[data-library-row]")?.dataset.libraryRow;
      const inDetails=inspector.contains(active);
      const focusKey=inDetails?active.id:"";
      const wasCheckbox=previous&&active.hasAttribute("data-component");
      // Protect the compact inspector from the row swap. Moving it again
      // when it is already docked would unnecessarily detach focused content.
      if (inspector.parentNode!==dock) dock.append(inspector);
      list.innerHTML=items.map(item=>rowMarkup(item,selected)).join("");
      rows.clear();
      const options=new Map();
      for (const [position,item] of items.entries()) {
        const card=list.children[position];
        rows.set(item.id,new LibraryRow(item,card));
        options.set(item.category,item.label);
      }
      // New owned rows are visible; filter is their only hidden-state writer.
      appliedTerm=appliedCategory="";
      filterDirty=false;
      visible=rows.size;
      const key=JSON.stringify([...options]);
      if (key!==optionsKey) {
        const current=category.value;
        category.innerHTML='<option value="">All categories</option>'+[...options].map(([id,label])=>
          '<option value="'+esc(id)+'">'+esc(label)+'</option>').join("");
        category.value=options.has(current)?current:"";
        optionsKey=key;
      }
      select(rows.has(opened)?opened:null,false);
      if (active!==document.activeElement) {
        const same=focusKey?document.getElementById(focusKey):null;
        const retained=inDetails
          ? opened&&(inspector.contains(same)?same:inspector.querySelector("#library-inspector-title"))
          : previous&&rows.get(previous)?.[wasCheckbox?"checkbox":"button"];
        if (inDetails||previous) (retained||search).focus();
      }
    },
    update(item) {
      const row=rows.get(item.id);
      if (!row) return;
      const previous=row.item;
      row.item=item;
      if (row.category!==item.category) {
        row.category=item.category;
        filterDirty=true;
      }
      if (previous.status!==item.status) row.card.querySelector(".library-row-status").textContent=item.status||"Not reported";
    },
    filter(query, value, emptyMessage) {
      let chosenCategory=category.value;
      if (chosenCategory!==value) {
        category.value=value;
        chosenCategory=category.value;
      }
      const term=query.trim().toLowerCase();
      const total=rows.size;
      if (filterDirty || term!==appliedTerm || chosenCategory!==appliedCategory) {
        if (chosenCategory || term || visible!==total) {
          // An extended normalized term and a category that did not broaden
          // cannot reveal a previously hidden row in this same definition.
          const narrowing=!filterDirty && term.startsWith(appliedTerm) &&
            (!appliedCategory || chosenCategory===appliedCategory);
          // Capture ownership before inert can synchronously retire focus.
          // A search/category interaction already owns focus and keeps it.
          const active=parking?document.activeElement:null;
          const activeCard=active?.closest("[data-library-row]");
          const focusedCard=activeCard&&rows.get(activeCard.dataset.libraryRow)?.card===activeCard?activeCard:null;
          const focusedInspector=Boolean(active&&inspector.contains(active));
          const inspectedRow=focusedInspector?rows.get(opened):null;
          visible=0;
          for (const row of rows.values()) {
            if (narrowing && !row.visible) continue;
            const match=(!chosenCategory||row.category===chosenCategory)&&(!term||row.search.includes(term));
            if (row.visible!==match) {
              if(parking&&!match) {
                const retireFocus=focusedCard===row.card||inspectedRow===row;
                if(retireFocus&&document.activeElement===active)search.focus({preventScroll:true});
                // Move a compact or wide inspector out of a parked row
                // before it becomes inert; retain the existing one inspector.
                if(opened===row.item.id)select(null,false);
                if(retireFocus&&document.activeElement===document.body)search.focus({preventScroll:true});
                parkExcluded(row,true);
              }
              row.visible=match;
              row.card.hidden=!match;
              if(parking&&match)parkExcluded(row,false);
            }
            if (match) visible++;
          }
        }
        appliedTerm=term;
        appliedCategory=chosenCategory;
        filterDirty=false;
      }
      const found=visible>0;
      if (empty.hidden!==found) empty.hidden=found;
      if (!found && empty.textContent!==emptyMessage) empty.textContent=emptyMessage;
      // The visible tally is also the one polite result message. With no
      // catalog, the separate empty-state guidance is the source of truth.
      const count=total?visible+" of "+total+" shown":"";
      if (tally.textContent!==count) tally.textContent=count;
      if (visible!==total && opened && !rows.get(opened).visible) {
        const relocate=inspector.contains(document.activeElement);
        select(null,false);
        if (relocate) search.focus({preventScroll:true});
      }
    },
    refreshDetail:paintDetail,
    retentionSnapshot() {
      // Only an unfiltered, unselected shell with a blank inspector is
      // eligible. This contains nodes and row facts, not an active listener,
      // owner callback, open inspector, timer or pending action.
      if (opened || inspector.parentNode!==dock || filterDirty || appliedTerm || appliedCategory ||
          search.value || category.value || visible!==rows.size || !rows.size ||
          list.querySelector("input:checked")) return null;
      return {list,search,category,dock,inspector,rows,body,optionsKey};
    },
    dispose() {
      controller.abort();
      media.removeEventListener("change",dockInspector);
    },
  };
}
