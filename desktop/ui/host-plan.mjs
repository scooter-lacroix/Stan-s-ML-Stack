import {verifyInstallCommand} from "./advanced-install.mjs";

export const targetsByScope = Object.freeze({linux:"linux","flatpak-host":"flatpakHost",wsl2:"wsl2"});

const utf8=new TextEncoder();
export function scopeTarget(raw,scope) {
  if (!raw || !Object.hasOwn(targetsByScope,scope) || raw.kind!==targetsByScope[scope]) return null;
  if (raw.kind!=="wsl2") return Object.keys(raw).length===1?{kind:raw.kind}:null;
  const name=raw.distribution;
  // Match the native, deliberately bounded IPC identity; never truncate a distro name.
  return Object.keys(raw).length===2 && typeof name==="string" && name.length>0 && name.length<=1024
    && name.trim()===name && !/[\u0000-\u001f\u007f-\u009f]/u.test(name) && utf8.encode(name).length<=1024
    ? {kind:"wsl2",distribution:name} : null;
}
export const sameHost=(a,b)=>a?.kind===b?.kind && a?.distribution===b?.distribution;
export function validatedPlan(request,plan,scope) {
  const manual = plan?.disposition==="manualOnly";
  const runnable = request.kind==="setup" || request.kind==="install" || request.kind==="update";
  const supported = manual ? request.kind==="install" || request.kind==="uninstall" || request.kind==="reinstall"
    : plan?.disposition==="terminal" && runnable;
  const target = plan?.target;
  const validTarget = manual ? target===null
    : scopeTarget(target,scope);
  if (!supported || !Object.hasOwn(targetsByScope,scope) || !validTarget
      || ![plan.commands,plan.effects,plan.cautions].every(list => Array.isArray(list) && list.length && list.every(item=>typeof item==="string" && item.trim()))) {
    throw new Error("The host returned an unexpected plan. Nothing was run.");
  }
  if (request.kind==="install") verifyInstallCommand(request,plan);
  return plan;
}
