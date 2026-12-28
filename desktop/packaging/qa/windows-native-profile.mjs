// Match scoped Windows browser metadata without touching or exposing a
// different profile. The caller separately resolves the matched filesystem
// path to prevent a junction from redirecting the disposable profile.
import assert from "node:assert/strict";
import {win32 as windowsPath} from "node:path";

function canonicalPath(value) {
  if (typeof value!=="string") return null;
  const path = value.replace(/^\\\\\?\\UNC\\/i,"\\\\").replace(/^\\\\\?\\/,"");
  if (!/^(?:[a-z]:[\\/]|\\\\[^\\/]+\\[^\\/]+(?:[\\/]|$))/i.test(path)) return null;
  if (path.split(/[\\/]+/).some(part=>part==="." || part==="..")) return null;
  return windowsPath.resolve(path).toLowerCase();
}

export function classifyOwnedProfile(allocated,browserDataDir) {
  const root=canonicalPath(allocated), observed=canonicalPath(browserDataDir);
  if (!root || !observed) return null;
  if (observed===root) return "root";
  return observed===windowsPath.join(root,"EBWebView").toLowerCase() ? "EBWebView" : null;
}

const validTicks = value => typeof value==="string" && /^[1-9]\d{16,17}$/.test(value);
export function validateProfileProof(proof,ownerPid) {
  const {allocatedAtMs,before,after}=proof ?? {};
  assert.ok(Number.isInteger(ownerPid) && ownerPid>0 && Number.isFinite(allocatedAtMs) &&
    [before,after].every(record=>record && record.parentPid===ownerPid &&
      Number.isInteger(record.browserPid) && record.browserPid>0 && record.browserPid!==ownerPid &&
      validTicks(record.browserStartTicks) && validTicks(record.ownerStartTicks) &&
      ["root","EBWebView"].includes(record.location) && Number.isFinite(record.localStateBirthMs) &&
      Number.isFinite(record.checkedAtMs) && record.localStateBirthMs>=allocatedAtMs &&
      record.localStateBirthMs<=record.checkedAtMs &&
      Number.isInteger(record.localStateBytes) && record.localStateBytes>0),
  "Owned WebView2 browser metadata did not prove a fresh private profile.");
  assert.ok(after.browserPid===before.browserPid && after.browserStartTicks===before.browserStartTicks &&
    after.ownerStartTicks===before.ownerStartTicks && after.location===before.location &&
    after.checkedAtMs-before.checkedAtMs>=8000,
  "Owned WebView2 profile or browser identity changed during the capture.");
}
