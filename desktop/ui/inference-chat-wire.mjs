// One local, typed native chat reservation/channel for both generation and
// context measurement. No caller chooses an endpoint, credential or process.
const identifier=/^chat-[a-f0-9]{32}$/;
export const terminalGraceMs=4000;
export const cancelUnconfirmed="The local runtime did not confirm cancellation. The request may have already ended.";

export function chatWire(invoke,createChannel){
  return {
    async reserve(request,context){
      const receipt=await invoke("inference_chat_begin",context?{request,context}:{request});
      if(typeof receipt?.requestId!=="string"||!identifier.test(receipt.requestId)){
        throw new Error("The local runtime returned an invalid request identifier.");
      }
      return receipt.requestId;
    },
    stream(requestId,receive){
      const events=createChannel();
      events.onmessage=receive;
      return invoke("inference_chat_stream",{requestId,events});
    },
    async cancel(requestId){
      const outcome=await invoke("inference_chat_cancel",{requestId});
      if(outcome!=="releasedBeforeStream"&&outcome!=="stopRequested"&&outcome!=="notActive"){
        throw new Error(cancelUnconfirmed);
      }
      return outcome;
    }
  };
}
