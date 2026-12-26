import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {validArtifact,artifactDetails} from "../../ui/inference-eval.mjs";

const obj="v 0 0 0\nv 2 0 0\nv 2 3 0\nv 0 3 0\nv 0 0 1\nv 2 0 1\nv 2 3 1\nv 0 3 1\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 4 8 7 3\nf 1 5 8 4\nf 2 3 7 6\n";
const artifact=content=>({format:"wavefrontObj",bytes:Buffer.byteLength(content),sha256:createHash("sha256").update(content).digest("hex"),content});
const current={fixedWorkload:{schema:"objTenV3"}},prior={fixedWorkload:{schema:"agenticTenV2"}};
const full={score:{passed:4,checks:4},artifact:artifact(obj)};
const partial={score:{passed:3,checks:4}};

test("the production artifact view accepts only the expected current full OBJ result",()=>{
  assert.equal(validArtifact(current,"watertight-obj",full),true);
  assert.equal(validArtifact(current,"watertight-obj",{score:full.score}),false);
  assert.equal(validArtifact(current,"watertight-obj",partial),true);
  assert.equal(validArtifact(current,"watertight-obj",{...partial,artifact:full.artifact}),false);
  assert.equal(validArtifact(current,"dashboard-markup",full),false);
  assert.equal(validArtifact(prior,"watertight-box",full),false);
  assert.equal(validArtifact(prior,"watertight-box",{score:full.score}),true);
  assert.equal(validArtifact({},"watertight-box",{score:full.score}),true);
});
test("the production renderer refuses arbitrary content and oversized body without interpreting it",()=>{
  for(const content of [obj+"mtllib ../../other.mtl\n",obj+"<script>doSomething()</script>",obj.replace("v 0 0 0","v NaN 0 0"),
    obj.replace("v 0 0 0","v 0\r0 0"),obj+"x".repeat(1024),obj+"\n".repeat(35)]){
    assert.equal(validArtifact(current,"watertight-obj",{...full,artifact:artifact(content)}),false,content);
  }
  assert.equal(validArtifact(current,"watertight-obj",{...full,artifact:{...full.artifact,bytes:1}}),false);
  const bounded=obj+" ".repeat(1024-obj.length);
  assert.equal(validArtifact(current,"watertight-obj",{...full,artifact:artifact(bounded)}),true);
});
test("the exact production HTML output is escaped, scrollable, and retains inspection identity",()=>{
  const html=artifactDetails(full.artifact,"fixture-receipt",2);
  assert.match(html,/data-eval-history-part="artifact:fixture-receipt:2"/);
  assert.match(html,/Verified OBJ body · 124 ASCII bytes/);
  assert.ok(html.includes(full.artifact.sha256));
  assert.match(html,/<pre class="output">v 0 0 0/);
  assert.match(html,/not rendered or exported as a separate file/);
  // Defense in depth: even direct calls with rejected input escape the text.
  const unsafe=artifactDetails(artifact("<script>danger()</script>"),null,1);
  assert.ok(!unsafe.includes("<script>"));
  assert.ok(unsafe.includes("&lt;script&gt;"));
});
const listing=process.env.RUSTY_EVAL_REOPENED_JSON;
test("reopened native fixture wire matches current renderer contract", {skip:!listing},()=>{
  const data=JSON.parse(listing),row=data.page.reports[0];
  assert.equal(data.suite.version,"rusty-local-eval/3");
  assert.equal(row.identity.origin,"fixture");
  assert.equal(data.page.ranking,null);
  const confirmed=row.cases[6],rejected=row.cases[16];
  assert.equal(validArtifact(row.identity,confirmed.taskId,confirmed.reading),true);
  assert.equal(confirmed.reading.artifact.sha256,createHash("sha256").update(confirmed.reading.artifact.content).digest("hex"));
  assert.equal(validArtifact(row.identity,rejected.taskId,rejected.reading),true);
  assert.equal(rejected.reading.artifact,undefined);
});
