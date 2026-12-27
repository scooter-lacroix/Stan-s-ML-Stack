// QA-only witness of exact connected DOM node identity. No layout reads,
// user content, selectors/IDs from the renderer, or per-frame work.
export const routeIdentityLimit=24;

// Serialized into the existing disposable recorder; keep this self-contained.
// The cap exceeds the 16 possible new nodes in four stock route cycles.
export function makeRouteIdentity(limit) {
  const ids=new WeakMap();
  let next=1,overflow=false;
  const identify=node=>{
    if(!node||typeof node!=="object")return null;
    const old=ids.get(node);
    if(old!==undefined)return old;
    if(next>limit){overflow=true;return null;}
    ids.set(node,next);
    return next++;
  };
  return (route,title)=>{
    if(overflow||!title?.isConnected||title.id!=="page-title"||
      (route!=="components"&&route!=="overview"))return null;
    const titleId=identify(title);
    if(titleId===null)return null;
    if(route==="overview")return {titleId,catalogRootId:null,firstRowId:null};
    // The product title is inside the library's own header; the matched
    // control has a standalone title. Only the product has a catalog row.
    const root=title.parentElement?.parentElement;
    if(!root?.classList?.contains("component-library"))
      return {titleId,catalogRootId:null,firstRowId:null};
    const list=title.ownerDocument.getElementById("catalog-list"),first=list?.firstElementChild;
    if(root.parentElement?.id!=="view"||!list||!root.contains(list)||
      !first?.hasAttribute("data-library-row")||first.parentElement!==list)return null;
    const catalogRootId=identify(root),firstRowId=identify(first);
    return overflow?null:{titleId,catalogRootId,firstRowId};
  };
}

const id=value=>Number.isSafeInteger(value)&&value>=1&&value<=routeIdentityLimit;
export function readRouteIdentity(raw) {
  if(!raw||typeof raw!=="object"||Array.isArray(raw)||Object.keys(raw).length!==3||
    !Object.hasOwn(raw,"titleId")||!Object.hasOwn(raw,"catalogRootId")||!Object.hasOwn(raw,"firstRowId")||
    !id(raw.titleId))return null;
  const {titleId,catalogRootId,firstRowId}=raw;
  if(catalogRootId===null&&firstRowId===null)return {titleId,catalogRootId,firstRowId};
  if(!id(catalogRootId)||!id(firstRowId)||new Set([titleId,catalogRootId,firstRowId]).size!==3)return null;
  return {titleId,catalogRootId,firstRowId};
}

// Final successful titles only. A changed identity is not a paint measurement;
// matching the three witnesses does not assert every descendant stayed intact.
export function qualifyRouteIdentity(host,cycles) {
  const surface=host.identitySurface;
  if(surface!=="product"&&surface!=="control")return {status:"unavailable",reason:"route-identity-surface"};
  const slots=new Set(),roles=new Map(),visits=[];
  const bind=(value,role)=>{
    if(roles.has(value)&&roles.get(value)!==role)return false;
    roles.set(value,role);return true;
  };
  let previous=null,controlTitle=null;
  for(const cycle of cycles){
    const componentSlot=cycle["click-components"].title,overviewSlot=cycle["click-overview"].title;
    slots.add(componentSlot);slots.add(overviewSlot);
    const components=readRouteIdentity(host.commands[componentSlot]?.witness?.routeIdentity);
    const overview=readRouteIdentity(host.commands[overviewSlot]?.witness?.routeIdentity);
    if(!components||!overview||overview.catalogRootId!==null||
      (surface==="product"?components.catalogRootId===null:components.catalogRootId!==null))
      return {status:"unavailable",reason:"route-identity-shape"};
    if(surface==="product"){
      if(!bind(components.titleId,"components-title")||!bind(components.catalogRootId,"components-root")||
        !bind(components.firstRowId,"components-row")||!bind(overview.titleId,"overview-title"))
        return {status:"unavailable",reason:"route-identity-alias"};
    }else{
      controlTitle??=components.titleId;
      if(components.titleId!==controlTitle||overview.titleId!==controlTitle)
        return {status:"unavailable",reason:"route-identity-control-title"};
    }
    const same=previous?{
      title:components.titleId===previous.components.titleId,
      catalogRoot:surface==="product"?components.catalogRootId===previous.components.catalogRootId:null,
      firstRow:surface==="product"?components.firstRowId===previous.components.firstRowId:null,
      overviewTitle:overview.titleId===previous.overview.titleId
    }:null;
    visits.push({components,overview,sameAsPrevious:same});
    previous={components,overview};
  }
  // A positive identity must come from the successful final title sample,
  // not a failed poll, a focus command or an arbitrary response field.
  if(host.commands.some((cmd,i)=>!slots.has(i)&&cmd.witness?.routeIdentity!==undefined))
    return {status:"unavailable",reason:"route-identity-unexpected-sample"};
  return {status:"observed",surface,visits,
    note:"Identity of three connected nodes at the final successful title sample; not a descendant, layout or causal witness."};
}
