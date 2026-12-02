import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {test} from "node:test";
import {fileURLToPath} from "node:url";
import {runNavigationTyping} from "./native-workload.mjs";

test("native workload retains the exact navigation, native input and clear actions in order",async()=>{
  const seen=[];
  await runNavigationTyping({
    navigate:async(...args)=>seen.push(["navigate",...args]),
    element:async selector=>{seen.push(["element",selector]);return "/owned/catalog";},
    api:async(...args)=>seen.push(["api",...args]),
    xdo:(...args)=>seen.push(["xdo",...args])
  });
  const cycle=[["navigate","components","Explore components."],["element","#catalog-search"],
    ["api","POST","/owned/catalog/value",{text:"rocm"}],["xdo","key","ctrl+a","BackSpace"],
    ["navigate","overview","Your ML workstation."]];
  assert.deepEqual(seen,[...cycle,...cycle,...cycle,...cycle]);
});

test("Sysprof helper cannot pass preflight without the separate namespace identities and clean environment",()=>{
  const file=fileURLToPath(new URL("./sysprof-owned.mjs",import.meta.url));
  assert.throws(()=>execFileSync(process.execPath,[file,"preflight"],{
    env:{PATH:process.env.PATH??"",HOME:"/not-the-private-home"},
    stdio:"pipe",timeout:2000
  }),error=>error.status===1);
});
