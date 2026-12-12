// This is a functional UIA observation, not a frame or presentation trace.
// Never persist native errors, raw provider fields, PIDs, or HWNDs from it.
const rejected = reason => ({verified:false,reason});
const validHwnd = value => typeof value==="string" && /^0x[1-9a-f][0-9a-f]*$/i.test(value);
const ownedViewport = (view,pid) => view?.withinWorkArea===true &&
  Number.isInteger(pid) && pid>0 && view.identity?.pid===pid &&
  view.identity.title==="Rusty Stack" && validHwnd(view.identity.hwnd);

export async function observeCatalogScroll({pid,inspectWindow,uiAutomation}) {
  let stage="before-window";
  try {
    const before=await inspectWindow();
    if(!ownedViewport(before,pid)) return rejected("owned-window-unverified");

    stage="catalog-navigation";
    const route=await uiAutomation("Catalog");
    if(route?.route!=="Catalog" || route.heading!=="Component library" ||
       !Array.isArray(route.nativeKeys) || route.nativeKeys.length!==2 || route.nativeKeys[0]!=="Tab" || route.nativeKeys[1]!=="Enter") {
      return rejected("owned-catalog-unverified");
    }

    stage="catalog-scroll";
    const motion=await uiAutomation("Scroll");
    if(motion?.route!=="Scroll" || motion.foregroundVerified!==true || motion.windowPid!==pid ||
       !validHwnd(motion.hwnd) || motion.hwnd.toLowerCase()!==before.identity.hwnd.toLowerCase()) return rejected("owned-scroll-identity-unverified");
    if(motion.observedMovement!==true || !Number.isInteger(motion.presses) ||
       motion.presses<20 || motion.presses>100 || !Number.isInteger(motion.elapsedMs) ||
       motion.elapsedMs<4500 || motion.elapsedMs>15000) return rejected("owned-scroll-movement-unverified");

    stage="after-window";
    const after=await inspectWindow();
    if(!ownedViewport(after,pid) || after.identity.hwnd!==before.identity.hwnd)
      return rejected("owned-window-changed");
    return {verified:true,source:"owned-native-catalog-keyboard-scroll",observedMovement:true,
      presses:motion.presses,elapsedMs:motion.elapsedMs};
  } catch {
    return rejected(stage+"-unavailable");
  }
}
