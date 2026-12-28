// Keep the native acceptance and isolated profiler workloads identical.
export async function runNavigationTyping({navigate,element,api,xdo}) {
  for (let i=0;i<4;i++) {
    await navigate("components","Component library");
    const field=await element("#catalog-search");
    await api("POST",field+"/value",{text:"rocm"});
    xdo("key","ctrl+a","BackSpace");
    await navigate("overview","Control room");
  }
}
