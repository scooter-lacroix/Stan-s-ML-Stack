import {verifyInstallCommand} from "./advanced-install.mjs";

export const targetsByScope = Object.freeze({linux:"linux","flatpak-host":"flatpakHost",wsl2:"wsl2"});

export function validatedPlan(request,plan,scope) {
  const manual = plan?.disposition==="manualOnly";
  const runnable = request.kind==="setup" || request.kind==="install" || request.kind==="update";
  const supported = manual ? request.kind==="install" || request.kind==="uninstall" || request.kind==="reinstall"
    : plan?.disposition==="terminal" && runnable;
  const target = plan?.target;
  const validTarget = manual ? target===null
    : target && target.kind===targetsByScope[scope] && (target.kind!=="wsl2"
      || (typeof target.distribution==="string" && target.distribution.trim()===target.distribution && target.distribution.length>0));
  if (!supported || !Object.hasOwn(targetsByScope,scope) || !validTarget
      || ![plan.commands,plan.effects,plan.cautions].every(list => Array.isArray(list) && list.length && list.every(item=>typeof item==="string" && item.trim()))) {
    throw new Error("The host returned an unexpected plan. Nothing was run.");
  }
  if (request.kind==="install") verifyInstallCommand(request,plan);
  return plan;
}
