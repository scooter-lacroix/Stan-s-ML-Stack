import assert from "node:assert/strict";
import test from "node:test";
import {CAPTURE_DURATION_MS,EDGE_ACQUISITION_MS,createFrameRecorder} from "../../ui/frame-timing.mjs";

function fixture() {
  let now=0,route="checks",focused=true,hidden=false,seq=0,latestFrame,deadline,report;
  const recorder=createFrameRecorder({
    now:()=>now,id:()=>String(++seq).padStart(24,"0"),route:()=>route,focused:()=>focused,hidden:()=>hidden,
    requestFrame:callback=>{
      assert.equal(latestFrame,undefined,"there must be only one scheduled frame");
      latestFrame=callback;
      return "raf";
    },
    cancelFrame:id=>{assert.equal(id,"raf");latestFrame=undefined;},
    scheduleDeadline:(callback,ms)=>{
      assert.equal(ms,CAPTURE_DURATION_MS+EDGE_ACQUISITION_MS);
      assert.equal(deadline,undefined);
      deadline=callback;
      return "stop";
    },
    cancelDeadline:id=>{assert.equal(id,"stop");deadline=undefined;},
    onResult:result=>{report=result;}
  });
  return {
    recorder,
    at(ms){now=ms;},
    setRoute(value){route=value;},
    setFocus(value){focused=value;},
    setHidden(value){hidden=value;},
    frame(stamp){const callback=latestFrame;assert.ok(callback);latestFrame=undefined;callback(stamp);},
    timeout(){const callback=deadline;assert.ok(callback);now=CAPTURE_DURATION_MS+EDGE_ACQUISITION_MS;callback();},
    pending:()=>({frame:!!latestFrame,deadline:!!deadline}),
    report:()=>report
  };
}

test("keeps exact raw frames and matches a genuine route/input timeline without trimming",()=>{
  const f=fixture(),r=f.recorder;
  assert.deepEqual(f.pending(),{frame:false,deadline:false});
  assert.equal(r.start(),true);
  assert.equal(r.start(),false);
  f.frame(10);f.frame(20);
  f.at(21);r.keyboard("activate");
  f.at(22);r.routeRequest("components",true);
  f.at(25);f.setRoute("components");r.routeArrived("checks","components",true);
  f.frame(35);f.frame(70);
  f.at(71);r.catalogEdit(true);
  f.frame(80);f.frame(100);
  f.at(8004);f.frame(8000);
  assert.deepEqual(f.pending(),{frame:false,deadline:false});
  const report=f.report();
  assert.equal(report.status,"completed");
  assert.equal(report.captureId,"000000000000000000000001");
  assert.equal(report.startedAtMs,0);
  assert.equal(report.endedAtMs,8004);
  assert.equal(report.startRoute,"checks");
  assert.equal(report.endRoute,"components");
  assert.deepEqual(report.frameTimestampsMs,[10,20,35,70,80,100,8000]);
  assert.equal(report.full.intervalCount,6);
  assert.equal(report.full.p95Ms,7900,"a real long idle/stall interval must remain visible");
  assert.deepEqual(report.coverage,{status:"complete",targetEndAtMs:8000,firstFrameAtMs:10,lastFrameAtMs:8000,
    leadingGapMs:10,trailingGapMs:0,observedDurationMs:7990});
  assert.deepEqual(report.events.map(event=>[event.id,event.kind,event.atMs,event.route,event.focused]),[
    [1,"keyboard",21,"checks",true],[2,"route-request",22,"checks",true],
    [3,"route-arrived",25,"components",true],[4,"catalog-edit",71,"components",true]
  ]);
  assert.equal(report.events[2].requestId,2);
  assert.equal(report.events[2].viewFocused,true);
  assert.deepEqual(report.active,{
    status:"ok",firstFrameIndex:1,lastFrameIndex:4,intervalCount:3,
    p50Ms:15,p95Ms:35,p99Ms:35,maxMs:35,over20Ms:1,over34Ms:1,
    fromMs:21,toMs:71,firstEventId:1,lastEventId:4,actionCount:3,matchedRouteCount:1,
    unmatchedRouteRequests:0,unmatchedRouteArrivals:0,unfocusedEvents:0
  });
  assert.equal(r.start(),true);
  r.finish("cancelled");
  assert.notEqual(f.report().captureId,report.captureId);
});

test("hidden, focus-lost, cancellation and no callback produce explicit results and clear both handles",()=>{
  for (const mode of ["hidden","focus-lost","cancelled","unavailable"]) {
    const f=fixture(),r=f.recorder;
    assert.equal(r.start(),true);
    if(mode==="unavailable") f.timeout();
    else r.finish(mode);
    assert.equal(f.report().status,mode);
    assert.equal(f.report().full.status,"insufficient-frames");
    assert.equal(f.report().active.status,"no-actions");
    assert.deepEqual(f.pending(),{frame:false,deadline:false});
    assert.equal(r.isRecording(),false);
    const report=f.report();
    r.finish("completed");
    assert.strictEqual(f.report(),report);
  }
  const hidden=fixture();
  hidden.setHidden(true);
  assert.equal(hidden.recorder.start(),false);
  assert.equal(hidden.report().status,"hidden");
  const background=fixture();
  background.setFocus(false);
  assert.equal(background.recorder.start(),false);
  assert.equal(background.report().status,"focus-lost");
});

test("missing action boundary or an unpaired actual route cannot produce active metrics",()=>{
  const f=fixture(),r=f.recorder;
  r.start();
  f.at(5);r.keyboard("focus-navigation");
  f.frame(10);
  f.at(12);r.keyboard("scroll-navigation");
  f.frame(20);
  f.at(8000);f.frame(8000);
  assert.equal(f.report().full.status,"ok");
  assert.equal(f.report().active.status,"uncovered-actions");
  assert.equal(f.report().active.p95Ms,null);

  const mismatch=fixture(),m=mismatch.recorder;
  m.start();mismatch.frame(10);
  mismatch.at(11);m.routeRequest("overview",true);
  mismatch.at(12);mismatch.setRoute("components");m.routeArrived("checks","components",true);
  mismatch.setFocus(false);mismatch.at(13);m.catalogEdit(true);
  mismatch.frame(20);mismatch.timeout();
  const active=mismatch.report().active;
  assert.equal(active.status,"unmatched-events");
  assert.equal(active.unmatchedRouteRequests,1);
  assert.equal(active.unmatchedRouteArrivals,1);
  assert.equal(active.unfocusedEvents,1);
  assert.equal(active.intervalCount,0);
});

test("bounded trace stops explicitly rather than silently censoring input or frames",()=>{
  const frames=fixture();frames.recorder.start();
  for (let n=1;n<=4097;n++) frames.frame(n);
  assert.equal(frames.report().status,"overflow");
  assert.equal(frames.report().frameTimestampsMs.length,4096);
  assert.deepEqual(frames.pending(),{frame:false,deadline:false});

  const actions=fixture();actions.recorder.start();
  for(let n=1;n<=513;n++){
    actions.at(n);
    actions.recorder.keyboard("scroll-navigation");
  }
  assert.equal(actions.report().status,"overflow");
  assert.equal(actions.report().events.length,512);
  assert.deepEqual(actions.pending(),{frame:false,deadline:false});
});

test("decreasing, stalled, or mixed duplicate timestamps are preserved but unavailable",()=>{
  for (const timestamps of [[10,9],[10,10],[16,16,32]]) {
    const f=fixture();f.recorder.start();
    timestamps.forEach(stamp=>f.frame(stamp));f.timeout();
    assert.deepEqual(f.report().frameTimestampsMs,timestamps);
    assert.equal(f.report().status,"unavailable");
    assert.equal(f.report().full.status,"invalid-clock");
    assert.equal(f.report().full.p95Ms,null);
  }
});


test("two good-looking early intervals do not represent a stalled eight-second capture",()=>{
  const f=fixture();f.recorder.start();
  f.frame(16);f.frame(32);f.timeout();
  const report=f.report();
  assert.equal(report.status,"incomplete");
  assert.equal(report.endedAtMs,8250);
  assert.deepEqual(report.frameTimestampsMs,[16,32]);
  assert.equal(report.full.status,"incomplete-coverage");
  assert.equal(report.full.p95Ms,null);
  assert.equal(report.observed.p95Ms,16);
  assert.deepEqual(report.coverage,{status:"before-deadline",targetEndAtMs:8000,firstFrameAtMs:16,lastFrameAtMs:32,
    leadingGapMs:16,trailingGapMs:7968,observedDurationMs:16});
  assert.deepEqual(f.pending(),{frame:false,deadline:false});
});

test("late first or final callback explicitly reports which edge could not be acquired",()=>{
  for (const [first,last,now,status] of [[251,8000,8001,"late-start"],[16,8260,8261,"late-close"],[16,8000,8260,"late-close"]]) {
    const f=fixture();f.recorder.start();
    f.frame(first);f.at(now);f.frame(last);
    assert.equal(f.report().status,"incomplete");
    assert.equal(f.report().coverage.status,status);
    assert.deepEqual(f.report().frameTimestampsMs,[first,last]);
    assert.equal(f.report().full.intervalCount,0);
    assert.equal(f.report().observed.intervalCount,1);
  }
});

test("last-callback and watchdog finalizers check focus and visibility before claiming full coverage",()=>{
  for(const interruption of ["hidden","focus-lost"]){
    for(const edge of ["frame","deadline"]){
      const f=fixture();f.recorder.start();
      f.frame(16);f.frame(32);
      if(interruption==="hidden") f.setHidden(true);
      else f.setFocus(false);
      // Focus or visibility has changed but no DOM event has been delivered.
      if(edge==="frame"){f.at(8001);f.frame(8000);}
      else f.timeout();
      assert.equal(f.report().status,interruption);
      assert.equal(f.report().coverage.status,"interrupted");
      assert.equal(f.report().full.p95Ms,null);
      assert.deepEqual(f.pending(),{frame:false,deadline:false});
    }
  }
});
