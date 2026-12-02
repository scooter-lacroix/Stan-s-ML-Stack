export const targetsByScope = Object.freeze({linux:"linux","flatpak-host":"flatpakHost",wsl2:"wsl2"});
export function validatedPlan(request,plan,scope) {
  const expected = request.kind==="setup" || request.kind==="install" || request.kind==="update" ? "terminal" : "manualOnly";
  const target = plan?.target;
  const validTarget = expected==="manualOnly" ? target===null
    : target && target.kind===targetsByScope[scope] && (target.kind!=="wsl2"
      || (typeof target.distribution==="string" && target.distribution.trim()===target.distribution && target.distribution.length>0));
  if (plan?.disposition !== expected || !validTarget
      || ![plan.commands,plan.effects,plan.cautions].every(list => Array.isArray(list) && list.length && list.every(item=>typeof item==="string"))) {
    throw new Error("The host returned an unexpected plan. Nothing was run.");
  }
  return plan;
}
