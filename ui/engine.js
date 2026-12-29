// Talks to the local lowbit engine. The page works without one, as a planner with example GPUs.
//
// The engine serves this folder and these addresses on 127.0.0.1 only. It must refuse
// requests whose Host or Origin is not local, so other websites cannot reach it.
//   GET  /api/state               {version, gpus:[{id,name,memory,bandwidth}], running:{model,bits,context,gpu}|null,
//                                  max_context, models:[{id,bits}]}
//                                 memory in bytes, bandwidth in GB/s as measured on this GPU,
//                                 models are the ones already on this computer
//   POST /api/start               {gpu,model,bits,context,keep_free}  answers with the new state
//   POST /api/stop                answers with the new state
//   POST /v1/chat/completions     OpenAI format, stream:true
(()=>{
/** Errors may come as text, {error:"..."} or the OpenAI form {error:{message:"..."}}. */
async function reason(r){
  const text=await r.text();try{const e=JSON.parse(text).error;return String(e.message||e)}catch{}
  return (r.headers.get('content-type')||'').includes('html')||!text?'error '+r.status:text.slice(0,300)
}
const parse=data=>{try{return JSON.parse(data)}catch{throw Error('the engine sent something this page cannot read')}}
async function call(path,body){
  const r=await fetch(path,{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json'}:{},body:body&&JSON.stringify(body)})
  if(!r.ok)throw Error(await reason(r))
  if(!(r.headers.get('content-type')||'').includes('json'))throw Error('No engine at this address')
  return r.json()
}
/** Yields pieces of the answer as they are written. */
async function* chat(messages,signal){
  const r=await fetch('/v1/chat/completions',{method:'POST',signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({messages,stream:true})})
  if(!r.ok)throw Error(await reason(r))
  const reader=r.body.pipeThrough(new TextDecoderStream()).getReader();let rest=''
  for(;;){
    const {value,done}=await reader.read();if(done)throw Error('the engine closed the connection')
    const lines=(rest+value).split('\n');rest=lines.pop()
    for(const line of lines){if(!line.startsWith('data:'))continue;const data=line.slice(5).trim();if(data==='[DONE]')return;const part=parse(data);if(part.error)throw Error(String(part.error.message||part.error));const text=part.choices?.[0]?.delta?.content;if(text)yield text}
  }
}
window.engine={state:()=>call('/api/state'),start:plan=>call('/api/start',plan),stop:()=>call('/api/stop',{}),chat}
})()
