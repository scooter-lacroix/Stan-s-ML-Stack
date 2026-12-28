import test from "node:test";import assert from "node:assert/strict";
import {validCoreInventory} from "../../ui/core-inventory.mjs";
import {validWorkspaceOffer} from "../../ui/core-python-workspace.mjs";
import {componentSummary,parseCheckReport} from "../../ui/reports.mjs";
test("a named workspace review never accepts renderer-selected version, destination, or ambiguous consent",()=>{
 const offer={state:"canPrepare",id:"ab".repeat(16),destination:"~/.mlstack/envs/desktop-workspace",pythonVersion:"3.12"};
 assert.equal(validWorkspaceOffer(offer),true);
 for(const extra of [{destination:"~/.mlstack/global"},{pythonVersion:null},{id:null},{state:"existingUnmanaged"},{pythonVersion:"3.11"},{id:"not-a-native-token"}])assert.equal(validWorkspaceOffer({...offer,...extra}),false);
 for(const state of ["previouslyPrepared","existingUnmanaged","interrupted","unverified","pythonUnavailable","destinationUnavailable"])assert.equal(validWorkspaceOffer({...offer,id:null,state,pythonVersion:null}),true);
});
test("only the actual historical wrapper id is qualified; CLI reported counts are unchanged",()=>{
 for(const present of [true,false]){
 const rows=[{component_id:"ml-stack-core",label:"ML Stack Core",installed:present},{component_id:"other-id",label:"ML Stack Core",installed:false}];
 const r=parseCheckReport("verify",JSON.stringify({mode:"full",items:rows,total:2,passed:+present,failed:2-(+present),all_passed:false}));
 assert.deepEqual(r.items,[{label:"Legacy Python wrapper",installed:present,legacyWrapper:true},{label:"ML Stack Core",installed:false}]);assert.equal(r.detected,+present);assert.equal(componentSummary(r).title,"Components not detected");
 const only={kind:"verify",items:[r.items[0]]};assert.match(componentSummary(only).summary,/No modern component was checked/);assert.equal(componentSummary(only).title,present?"Component check finished":"Optional wrapper not detected");
 }
});


test("SDK inventory admits exact distinct release slots and actual metadata versions only",()=>{
 const missing={state:"notObserved",version:null};
 const env={state:"notObserved",packages:[]};
 const result={rocmDefault:missing,rocmPinned:missing,managedDefault:env,desktopWorkspace:env,mpiWorkspace:env,rocmUserSpace:[
  {slot:"stable",release:"7.14.0",state:"observed",version:"7.14.0"},
  {slot:"latest",release:"7.14.1",state:"observed",version:"7.14.1+local.1"},
  {slot:"preview",release:"10.1.0",state:"unverified",version:null},
 ]};
 assert.equal(validCoreInventory(result),true);
 const changed=overrides=>({...result,rocmUserSpace:result.rocmUserSpace.map((row,i)=>i===2?{...row,...overrides}:row)});
 // Actual observed version may differ from fixed directory release; this
 // is descriptive metadata, not a recipe match or runtime verification.
 assert.equal(validCoreInventory(changed({state:"observed",version:"10.1.1"})),true);
 for(const row of [
  {slot:"latest"},{slot:"unknown"},{release:"7.14.1"},{release:"../path"},{release:"01.1.0"},{release:"10.1.0\n"},
  {release:"10.1.0+local"},{release:10},{state:"ready"},{state:"observed",version:null},
  {state:"notObserved",version:"10.1.0"},{state:"observed",version:"10.1.0<bad>"},{path:"/some/path"},
 ]) assert.equal(validCoreInventory(changed(row)),false,JSON.stringify(row));
 assert.equal(validCoreInventory({...result,rocmUserSpace:undefined}),false);
 assert.equal(validCoreInventory({...result,rocmUserSpace:[...result.rocmUserSpace,result.rocmUserSpace[0]]}),false);
});
