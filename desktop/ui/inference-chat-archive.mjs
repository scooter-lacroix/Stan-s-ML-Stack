// Read-only earlier transcript. The original message records stay in one
// bounded session array, in order. Only a small visible page gets DOM nodes.
export const archiveMarkup=`
  <details id="inference-chat-archive" hidden>
    <summary id="inference-chat-archive-title">Earlier messages</summary>
    <p class="quiet">These are the original messages, kept here for reading. Future prompts use your reviewed note in their place.</p>
    <ol id="inference-chat-archive-items" aria-label="Earlier conversation messages"></ol>
    <div class="actions">
      <button class="button ghost" id="inference-chat-archive-back" type="button">Previous earlier messages</button>
      <button class="button ghost" id="inference-chat-archive-next" type="button">Next earlier messages</button>
      <p id="inference-chat-archive-page" role="status"></p>
    </div>
  </details>`;

const pageSize=4;
export function createChatArchive({records,renderRow,restoreFocus}) {
  let nodes=null, page=0, count=0, mountedVersion=-1, readPage=-1, resumeOpen=false;
  function paint(refresh=false){
    if(!nodes)return;
    if(!nodes.details.open||!count){
      if(readPage!==-1){nodes.list.replaceChildren();nodes.page.textContent="";readPage=-1;}
      return;
    }
    if(readPage===page&&!refresh)return;
    readPage=page;
    const start=page*pageSize,end=Math.min(start+pageSize,count);
    const fragment=document.createDocumentFragment();
    const items=records();
    for(let i=start;i<end;i++)fragment.append(renderRow(items[i]));
    nodes.list.start=start+1;
    nodes.list.replaceChildren(fragment);
    nodes.back.setAttribute("aria-disabled",String(page===0));
    nodes.next.setAttribute("aria-disabled",String(end===count));
    nodes.page.textContent="Messages "+(start+1)+" to "+end+" of "+count+".";
  }
  function update(value){
    if(!nodes||mountedVersion===value)return;
    const hideFocused=!value&&nodes.details.contains(document.activeElement);
    count=value;
    mountedVersion=value;
    nodes.details.hidden=!value;
    nodes.title.textContent=value?"Earlier messages ("+value+", reading only)":"Earlier messages";
    if(!value){resumeOpen=false;nodes.details.open=false;}
    page=Math.min(page,Math.max(0,Math.ceil(value/pageSize)-1));
    paint(true);
    if(hideFocused)restoreFocus();
  }
  return {
    mount(root,signal){
      const get=id=>root.querySelector("#inference-chat-archive"+id);
      nodes={details:get(""),title:get("-title"),list:get("-items"),back:get("-back"),next:get("-next"),page:get("-page")};
      mountedVersion=-1;readPage=-1;
      nodes.details.addEventListener("toggle",()=>paint(),{signal});
      // Only the same in-memory conversation can resume its reading view.
      if(resumeOpen)nodes.details.open=true;
      nodes.back.addEventListener("click",event=>{
        if(event.isTrusted&&page>0){page--;paint();}
      },{signal});
      nodes.next.addEventListener("click",event=>{
        if(event.isTrusted&&(page+1)*pageSize<count){page++;paint();}
      },{signal});
    },
    update,
    reset(){
      page=0;resumeOpen=false;
      update(0);
    },
    unmount(){
      if(nodes)resumeOpen=count>0&&nodes.details.open;
      nodes=null;count=0;mountedVersion=-1;readPage=-1;
    }
  };
}
