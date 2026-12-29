const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)],{clamp,paint}=kit
const GB=2**30,esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))

/* ---- Facts. Every number on the page comes from here or from the engine. ---- */
// Dimensions from the published model configurations.
const MODELS=[
  {id:'qwen3-0.6b',name:'Qwen3 0.6B',layers:28,hidden:1024,ffn:3072,heads:16,kv:8,tied:true,text:'Tiny. Good for testing the setup.'},
  {id:'qwen3-1.7b',name:'Qwen3 1.7B',layers:28,hidden:2048,ffn:6144,heads:16,kv:8,tied:true,text:'Small and quick, for simple questions.'},
  {id:'qwen3-4b',name:'Qwen3 4B',layers:36,hidden:2560,ffn:9728,heads:32,kv:8,tied:true,text:'The model this project measures.'},
  {id:'qwen3-8b',name:'Qwen3 8B',layers:36,hidden:4096,ffn:12288,heads:32,kv:8,tied:false,text:'Smarter, and twice the size of 4B.'}]
const VOCAB=151936,HEAD=128
// loss, code: rise in perplexity of Qwen3 4B on WikiText-2 and on Python (HumanEval), from RESULTS.md.
// The 2-bit weights were measured on WikiText-2 only.
// reach: share of memory speed the kernel reached on a Tesla T4 for a Llama-3-8B-shaped model.
const FORMATS=[
  {bits:16,reach:1,loss:0,code:0,use:'Reference only',tone:''},
  {bits:4,reach:.96,loss:2.3,code:6.7,use:'Everyday use',tone:'good'},
  {bits:3,reach:.90,loss:9.2,code:24.2,use:'When 4-bit does not fit',tone:'warn'},
  {bits:2,reach:.86,loss:50.7,code:null,use:'Experiments only',tone:'bad'}]
// Example hardware for planning without an engine. The T4 is measured. No laptop was measured, so
// their published speeds are scaled by what the T4 really reached: 242 of its published 320 GB/s.
const REAL=242/320
const EXAMPLES=[
  {id:'4050',name:'RTX 4050 Laptop',memory:6*GB,bandwidth:Math.round(192*REAL),source:'estimated from a published 192'},
  {id:'4060',name:'RTX 4060 Laptop',memory:8*GB,bandwidth:Math.round(256*REAL),source:'estimated from a published 256'},
  {id:'t4',name:'Tesla T4',memory:16*GB,bandwidth:242,source:'measured'}]
const CONTEXTS=[1024,2048,4096,8192,16384,32768]

const weights=(m,bits)=>{
  const body=m.layers*(2*m.hidden*HEAD*(m.heads+m.kv)+3*m.hidden*m.ffn),words=VOCAB*m.hidden*(m.tied?1:2)
  return bits===16?(body+words)*2:body*(bits+.5)/8+words*4.5/8}
// The conversation's memory, plus the working space to read it 512 tokens at a time (see Model::load in run/qwen.cu).
const work=(m,context)=>2*Math.max(m.ffn,m.heads*HEAD)*m.hidden+6*m.heads/m.kv*512*context+1024*(4*m.hidden+(4*m.heads+2*m.kv)*HEAD+3*m.ffn)
const talk=(m,context)=>m.layers*2*m.kv*HEAD*context*2+work(m,context)
const speed=(gpu,m,f)=>f.reach*gpu.bandwidth*1e9/weights(m,f.bits)
const gb=x=>(x/GB).toFixed(1)+' GB',words=c=>c>=1000?Math.round(c*.75/100)/10+'k words':c+' words'

/* ---- State ---- */
let live=null,busy=false,gpus=EXAMPLES
const saved=(()=>{try{return JSON.parse(localStorage.lowbit||'{}')}catch{return {}}})()
const plan={gpu:'4060',model:'qwen3-4b',bits:4,context:2,keep:.5,paused:false,...saved}
if(!FORMATS.some(f=>f.bits===plan.bits))plan.bits=4
if(!CONTEXTS[plan.context])plan.context=2
const store=()=>{try{localStorage.lowbit=JSON.stringify(plan)}catch{}}
const now=()=>{
  const gpu=gpus.find(g=>g.id===plan.gpu)||gpus[0],model=MODELS.find(m=>m.id===plan.model)||MODELS[2],format=FORMATS.find(f=>f.bits===plan.bits)
  const w=weights(model,format.bits),c=talk(model,CONTEXTS[plan.context]),k=plan.keep*GB
  return {gpu,model,format,w,c,k,left:gpu.memory-w-c-k}}
// The running model is the one on the page only if all of its choices match.
const isRunning=s=>{const r=live?.running;return !!r&&r.model===s.model.id&&r.bits===s.format.bits&&r.context===CONTEXTS[plan.context]&&(r.gpu===undefined||r.gpu===s.gpu.id)}
const fits=(gpu,m,bits)=>weights(m,bits)+talk(m,CONTEXTS[plan.context])+plan.keep*GB<=gpu.memory

/* ---- Memory page ---- */
const choice=(group,items,label,pick,index)=>{group.setAttribute('role','radiogroup');group.innerHTML=items.map(label).join('');let ready=false;kit.radios(group,n=>{if(ready)pick(n)});ready=true
  group.choose=n=>[...group.children].forEach((b,i)=>{b.setAttribute('aria-checked',i===n);b.tabIndex=i===n?0:-1});group.choose(index)}
choice($('#bits'),FORMATS,f=>`<button>${f.bits}-bit</button>`,n=>{plan.bits=FORMATS[n].bits;render()},FORMATS.findIndex(f=>f.bits===plan.bits))
$('#ctx').value=plan.context;$('#keep').value=plan.keep
$('#ctx').oninput=e=>{plan.context=+e.target.value;render()}
$('#keep').oninput=e=>{plan.keep=+e.target.value;render()}

function render(){
  store()
  const s=now(),{gpu,model,format}=s,ok=s.left>=0,tps=speed(gpu,model,format),running=live?.running
  $('#fit-title').textContent=ok?`${model.name} fits, with ${gb(s.left)} to spare.`:`${model.name} needs ${gb(-s.left)} more.`
  const smaller=FORMATS.find(f=>f.bits<format.bits&&f.bits>2&&fits(gpu,model,f.bits))
  $('#fit-text').textContent=ok?`${live?'On your':'With the example'} ${gpu.name}, the model takes ${gb(s.w)} of ${gb(gpu.memory)}.`:smaller?`It fits in ${smaller.bits}-bit weights. Choose them below.`:'Choose a smaller model, or a shorter conversation.'
  $('#bits').choose(FORMATS.indexOf(format))
  $('#bits-hint').textContent=format.bits===16?'The original weights, before they are made smaller.':`${format.use}. Predicts articles ${format.loss}% worse than the original${format.code?`, and code ${format.code}% worse`:''}${model.id==='qwen3-4b'?'':', measured on Qwen3 4B'}.`
  $('#speed').textContent=ok?Math.round(tps):'0';$('#speed-label').textContent=ok?'tokens a second at most, estimated':'tokens a second until it fits'
  $('#ctx-out').textContent=`${CONTEXTS[plan.context].toLocaleString('en')} tokens, about ${words(CONTEXTS[plan.context])}`;$('#ctx').setAttribute('aria-valuetext',$('#ctx-out').textContent)
  $('#keep-out').textContent=plan.keep.toFixed(2)+' GB';$('#keep').setAttribute('aria-valuetext',$('#keep-out').textContent)
  $('#left').textContent=ok?`${gb(s.left)} left over.`:`${gb(-s.left)} too much.`;$('#left').className=ok?'':'state-bad'
  $('#board').setAttribute('aria-label',`Memory of the ${gpu.name}: ${gb(s.w)} model, ${gb(s.c)} conversation, ${gb(s.k)} kept free, ${ok?gb(s.left)+' unused':gb(-s.left)+' too much'}.`)
  // The main action always says what it will do.
  const start=$('#start'),same=isRunning(s),long=live&&CONTEXTS[plan.context]>live.max_context,made=!live?.models||live.models.some(m=>m.id===model.id&&m.bits===format.bits)
  start.disabled=busy||(!!live&&!same&&(!ok||format.bits===16||!model.tied||long||!made))
  start.textContent=!live?'Connect a GPU':same?'Stop the model':running?running.model===model.id&&running.bits===format.bits?'Restart with these choices':`Switch to ${model.name}`:`Start ${model.name}`
  $('#start-hint').textContent=busy?'Loading the model into the GPU.':!live?'':same?'Running now.':!ok?'It does not fit yet.':format.bits===16?'The engine runs 4, 3 and 2-bit weights.':!model.tied?'The text generator does not support this model yet.':long?`The engine remembers up to ${live.max_context.toLocaleString('en')} tokens. Choose a shorter conversation.`:!made?`Not on this computer yet. Make it in a terminal: lowbit compress ${model.id} --bits ${format.bits}`:''
  $('#steps').innerHTML=[['#/connect','GPU',gpu.name,live?'connected':'example'],['#/models','Model',model.name,ok?'fits':'too big'],['#/','Weights',format.bits+'-bit',format.use.toLowerCase()],['#/','Conversation',CONTEXTS[plan.context].toLocaleString('en')+' tokens',gb(s.c)]].map(([to,n,v,t])=>`<a href="${to}">${n}<b>${esc(v)}</b><span>${esc(t)}</span></a>`).join('')
  $('#trade-text').textContent=`${model.name} on ${live?'your':'the example'} ${gpu.name}, in each size.`
  $('#trade').innerHTML=FORMATS.map(f=>{const fit=fits(gpu,model,f.bits);return `<tr${f===format?' data-on':''}><th scope="row">${f.bits}-bit</th><td>${gb(weights(model,f.bits))}<small class="${fit?'':'state-bad'}">${fit?'Fits':'Does not fit'}</small></td><td>${fit?Math.round(speed(gpu,model,f))+' tokens/s':'Not possible'}</td><td>${f.loss?`+${f.loss}% on articles<small>${f.code?`+${f.code}% on code`:'Code not measured'}</small>`:'None'}</td><td class="${f.tone&&'state-'+f.tone}">${f.use}</td></tr>`}).join('')
  $('#trade-source').textContent=`Speed is an estimate, not a test of this model: memory speed of ${gpu.bandwidth} GB/s (${gpu.source||'measured on this GPU'}), times the share our kernel reached on a Tesla T4. Real text generation is slower, because attention over the conversation and the other steps are left out. Lost accuracy is the rise in perplexity of Qwen3 4B with GPTQ weights, on WikiText-2 articles and HumanEval Python code.`
  renderModels();renderEngine();renderChat();board.change(s,ok?tps:0)
}

/* The object: the GPU's memory. One cell is 1/16 GB. The reader has to cross every
   cell of the model to write one token, so a smaller model is a shorter trip. */
const board=(()=>{
  const canvas=$('#board'),pen=canvas.getContext('2d'),COLS=16,SLOW=100
  const C=Object.fromEntries(['canvas','surface','accent','soft','control','edge','face','feature','bad','well'].map(n=>[n,paint('--'+n)]))
  const PIECES=['The ','GPU ','reads ','every ','weight ','once ','to ','write ','each ','piece ','of ','text. ']
  const home={yaw:-.52,pitch:.62};let view={...home},w=0,h=0,look,time=0,at=0,written=0,data={w:0,c:0,k:0,cells:128,tps:0},shown={w:0,c:0,k:0},picked=-1
  const rows=()=>data.cells/COLS,spill=()=>clamp(Math.ceil((shown.w+shown.c+shown.k-data.cells)/COLS),0,5)
  const place=(x,y,z)=>{const R=rows()+spill(),a=(x-COLS/2),b=(z-R/2),c=Math.cos(view.yaw),s=Math.sin(view.yaw),span=Math.hypot(COLS,R),k=Math.min(w*.92/span,h*.74/span/Math.max(.55,Math.sin(view.pitch)))
    return [w/2+(a*c-b*s)*k,h*.53+((a*s+b*c)*Math.sin(view.pitch)-y*Math.cos(view.pitch))*k]}
  // Even rows run forward and odd rows run back, so the reader never jumps.
  const spot=i=>{const r=Math.floor(i/COLS),q=i%COLS;return [r%2?COLS-1-q:q,r+(i>=data.cells?.8:0)]}
  const kind=i=>i<shown.w?'model':i<shown.w+shown.c?'talk':i>=data.cells-shown.k&&i<data.cells?'kept':'free'
  const hand=kit.drag(canvas,{turn(x,y){view.yaw+=x*.005;view.pitch=clamp(view.pitch+y*.004,.3,1.25)},home(){view={...home}},changed:()=>run(),tap(px,py){
    let best=[34];for(let i=0;i<data.cells;i++){const [x,z]=spot(i),p=place(x+.5,.2,z+.5),d=Math.hypot(p[0]-px,p[1]-py);if(d<best[0])best=[d,i]}
    picked=best[1]??-1;const k=picked<0?'':kind(picked),m=now().model;$('#cell').textContent=k==='model'?`This cell holds part of layer ${Math.min(m.layers,1+Math.floor(picked/shown.w*(m.layers+1)))} of ${m.layers}.`:k==='talk'?'This cell remembers the conversation.':k==='kept'?'This cell stays free for your screen.':k?'This cell is unused.':'';run()}})
  addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();look=[e.clientX-r.left,e.clientY-r.top]},{passive:true})
  const quad=(points,fill,alpha,line)=>{pen.beginPath();points.forEach(p=>pen.lineTo(...p));pen.closePath();if(fill){pen.globalAlpha=alpha;pen.fillStyle=fill;pen.fill()}if(line){pen.globalAlpha=.55;pen.strokeStyle=line;pen.lineWidth=1;pen.stroke()}}
  function draw(_,step){
    const quiet=kit.still(),moving=!plan.paused&&!quiet;let settling=false
    for(const k of ['w','c','k']){const d=data[k]-shown[k];if(Math.abs(d)>.05&&!quiet){shown[k]+=d*Math.min(1,step*7||.02);settling=true}else shown[k]=data[k]}
    if(moving){time+=step;if(data.tps){at+=step*data.tps/SLOW;if(at>=1){at%=1;written++;$('#written').textContent=PIECES.slice(0,(written-1)%PIECES.length+1).join('')}}}
    const coasting=hand.glide(),R=rows();pen.clearRect(0,0,w,h);if(!w)return false
    quad([place(-.5,-.25,-.5),place(COLS+.5,-.25,-.5),place(COLS+.5,-.25,R+.5),place(-.5,-.25,R+.5)],C.surface,1,C.control)
    const reader=data.tps?at*shown.w:0,total=Math.min(data.cells+spill()*COLS,Math.max(data.cells,Math.ceil(shown.w+shown.c+shown.k)))
    const s=Math.sin(view.yaw),c=Math.cos(view.yaw),list=Array.from({length:total},(_,i)=>{const [x,z]=spot(i);return [x*s+z*c,i,x,z]}).sort((a,b)=>a[0]-b[0])
    const [rx,rz]=spot(clamp(Math.floor(reader),0,Math.max(0,Math.ceil(shown.w)-1))),along=Math.floor(rz)%2?-(reader%1):reader%1,ball=[clamp(rx+.5+along,.5,COLS-.5),rz+.5];let placed=!data.tps
    const face=()=>{placed=true;const [x,y]=place(ball[0],1.05+(moving?.12*Math.abs(Math.sin(time*9)):0),ball[1]),r=clamp(w/34,13,22);pen.globalAlpha=1;pen.fillStyle=C.face;pen.beginPath();pen.arc(x,y,r,0,7);pen.fill();pen.strokeStyle=C.soft;pen.lineWidth=2;pen.stroke();kit.drawFace(pen,x,y,r,{look:look&&[look[0]-0,look[1]-0],mood:plan.bits===2?.2:plan.bits===3?.7:1,blink:moving&&time%4.3<.13,ink:C.feature})}
    const depth=ball[0]*s+ball[1]*c
    for(const [far,i,x,z] of list){
      if(!placed&&far>depth+.4)face()
      const k=kind(i),over=i>=data.cells,behind=reader-i,lit=k==='model'&&behind>=0&&behind<7&&data.tps?1-behind/7:0,tall=over?.35:k==='model'?.42+lit*.3:k==='talk'?.24:k==='kept'?.06:0
      const g=.08,a=[x+g,z+g],b=[x+1-g,z+g],d=[x+1-g,z+1-g],e=[x+g,z+1-g],top=[a,b,d,e].map(v=>place(v[0],tall,v[1]))
      if(over){quad(top,C.bad,.22,C.bad);continue}
      if(k==='free'||k==='kept'){quad(top,k==='kept'?C.control:C.well,k==='kept'?.3:.8,C.control);if(i===picked)quad(top,null,1,C.soft);continue}
      const fill=k==='model'?C.accent:C.soft
      for(const [p,q,n] of [[a,b,-c],[b,d,s],[d,e,c],[e,a,-s]])if(n>0)quad([place(p[0],tall,p[1]),place(q[0],tall,q[1]),place(q[0],0,q[1]),place(p[0],0,p[1])],C.canvas,1),quad([place(p[0],tall,p[1]),place(q[0],tall,q[1]),place(q[0],0,q[1]),place(p[0],0,p[1])],fill,k==='model'?.42:.2)
      quad(top,C.canvas,1);quad(top,fill,k==='model'?.9+lit*.1:.42,i===picked||lit>.6?C.soft:null)
    }
    if(!placed)face();pen.globalAlpha=1
    return settling||coasting||hand.held()||(moving&&!!data.tps)
  }
  const run=kit.loop(canvas,draw)
  new ResizeObserver(()=>{const r=Math.min(2,devicePixelRatio||1);w=canvas.clientWidth;h=canvas.clientHeight;canvas.width=w*r;canvas.height=h*r;pen.setTransform(r,0,0,r,0,0);draw(0,0);run()}).observe(canvas)
  const label=()=>{$('#pause').textContent=plan.paused?'Play':'Pause';$('#pause').hidden=kit.still()};label()
  $('#pause').onclick=()=>{plan.paused=!plan.paused;store();label();run()}
  return {change(s,tps){data={w:s.w/GB*16,c:s.c/GB*16,k:s.k/GB*16,cells:Math.round(s.gpu.memory/GB)*16,tps};if(!written)$('#written').textContent=tps?'One trip writes one token. Shown 100 times slower.':'';picked=-1;$('#cell').textContent='';run()}}
})()

/* ---- Models ---- */
function renderModels(){
  const {gpu,format}=now(),bits=format.bits===16?4:format.bits;$('#models-text').textContent=`${gpu.name}, ${gb(gpu.memory)}. Sizes are for ${bits}-bit weights.`
  $('#models').innerHTML=MODELS.map(m=>{const size=weights(m,bits),best=FORMATS.find(f=>f.bits<16&&f.bits>2&&fits(gpu,m,f.bits)),on=m.id===plan.model
    return `<li><div><h2>${m.name}</h2><p>${m.text}</p></div><div><div class="fill" aria-hidden="true"><i style="width:${Math.min(100,size/gpu.memory*100)}%"></i></div><p>${gb(size)}. ${!best?'<span class="state-bad">Does not fit in 4 or 3-bit.</span>':`<span class="state-good">Fits in ${best.bits}-bit.</span>`}${m.tied?'':' Planning only: the generator cannot run it yet.'}</p></div><button type="button" class="button quiet" data-model="${m.id}"${on?' aria-pressed="true"':''}>${on?'Chosen':'Choose'}<span class="sr"> ${m.name}</span></button></li>`}).join('')
}
$('#models').onclick=e=>{const b=e.target.closest('[data-model]');if(b)chooseModel(b.dataset.model)}
function chooseModel(id){plan.model=id;const {gpu,model}=now(),best=FORMATS.find(f=>f.bits<16&&f.bits>2&&fits(gpu,model,f.bits));plan.bits=best?.bits??3;render();location.hash='#/'}

/* ---- Start and stop ---- */
$('#start').onclick=async()=>{
  if(!live){location.hash='#/connect';return}
  const s=now(),same=isRunning(s);let error=''
  busy=true;render()
  try{live=await(same?engine.stop():engine.start({gpu:s.gpu.id,model:s.model.id,bits:s.format.bits,context:CONTEXTS[plan.context],keep_free:s.k}))}catch(e){error=`The engine could not do that: ${e.message}. Your choices are kept.`;await connect()}
  busy=false;render();if(error)$('#start-hint').textContent=error
}

/* ---- Chat ---- */
const EXAMPLE=[['you','Why does a smaller model answer faster?'],['it','The GPU reads every weight once for each token. Fewer bytes to read means less waiting.']]
let talkLog=[],writing=null
function renderChat(){
  const on=live?.running,name=on&&MODELS.find(m=>m.id===on.model)?.name;$('#chat-text').textContent=on?`${name||on.model} in ${on.bits}-bit, running on your GPU.`:'This is an example conversation. Start a model to have your own.'
  $('#chat').innerHTML=(on||talkLog.length?talkLog:EXAMPLE).map(([who,t])=>`<li${who==='you'?' data-kind="you"':''}><span class="sr">${who==='you'?'You':'Model'}: </span>${esc(t)}</li>`).join('')
  $('#send').disabled=!on||!!writing;$('#stop').hidden=!writing;$('#new').hidden=!!writing||!talkLog.length;if(!writing)$('#ask-hint').textContent=on?'Enter sends, Shift and Enter starts a new line.':live?'Start a model on the Memory page first.':'Connect a GPU first. You can already write your message.'
}
$('#message').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#ask').requestSubmit()}}
$('#stop').onclick=()=>writing?.abort()
$('#new').onclick=()=>{talkLog=[];renderChat();$('#message').focus()}
$('#ask').onsubmit=async e=>{
  e.preventDefault();const text=$('#message').value.trim();if(!text||!live?.running||writing)return
  talkLog.push(['you',text]);const sent=talkLog.map(([who,t])=>({role:who==='you'?'user':'assistant',content:t}));$('#message').value='';talkLog.push(['it','']);writing=new AbortController();$('#ask-hint').textContent='Writing.';renderChat();let error=''
    try{for await(const piece of engine.chat(sent,writing.signal)){talkLog.at(-1)[1]+=piece;$('#chat').lastElementChild.append(piece)}}catch(x){if(x.name!=='AbortError')error=`The answer stopped: ${x.message}.`}
  // Nothing was written: take the message back, so sending it again does not repeat it.
  if(!talkLog.at(-1)[1]){talkLog.splice(-2);if(!$('#message').value)$('#message').value=text;if(error)error+=' Your message is back in the box.'}
  writing=null;if(error)await connect();renderChat();if(error)$('#ask-hint').textContent=error
}

/* ---- Connect ---- */
let drawnGpus
function renderEngine(){
  if(drawnGpus!==gpus){drawnGpus=gpus;$('#gpus-title').textContent=live?'Found on this computer':'Example GPUs, for planning';$('#connect-text').textContent=live?'Choose the GPU that runs your model.':'This page plans with an example GPU until the engine is running.'
    choice($('#gpus'),gpus,g=>`<button><b>${esc(g.name)}</b><span class="more"><span class="small">${gb(g.memory)}, reads ${esc(g.bandwidth)} GB a second, ${esc(g.source||'measured here')}</span></span></button>`,n=>{plan.gpu=gpus[n].id;render()},Math.max(0,gpus.findIndex(g=>g.id===plan.gpu)))
    $('#engine').innerHTML=live?`<h2>The engine is running.</h2><p>Version ${esc(live.version)}. It found ${gpus.length} GPU${gpus.length===1?'':'s'}.</p>`:`<h2>No engine here yet.</h2><p>The engine is the program that runs models on your NVIDIA GPU and answers this page. Start it in a terminal with <code>lowbit serve</code>, then open the address it prints. Until then you can plan here.</p><p>Your choices are saved in this browser.</p><button type="button" class="button quiet" id="retry">Look again</button>`}
  $('#preview').hidden=!!live;$('#preview').innerHTML='<b>Planning mode.</b> No engine is connected, so the GPU is an example and nothing is running.'
}
$('#engine').onclick=async e=>{if(e.target.id!=='retry')return;e.target.textContent='Looking';await connect();const b=$('#retry');if(b){b.textContent='Still not found';setTimeout(()=>b.textContent='Look again',1800)}}
const ssh=()=>{const v=$('#host').value.trim(),ok=/^\w[\w.-]*@[\w.:-]+$/.test(v);$('#host-hint').textContent=v&&!ok?'Write it as user@address, for example you@192.168.1.20.':'';$('#ssh').textContent=`ssh -N -L 8765:127.0.0.1:8765 ${ok?v:'you@gpu-computer'}\n\nThen open http://127.0.0.1:8765`}
$('#host').oninput=ssh;ssh();kit.copy($('#copy-ssh'),()=>$('#ssh').textContent.split('\n')[0])
const TASK=`Install lowbit-gemv on this computer, start it, and tell me if my GPU works with it. You are inside a copy of the project.

1. Run nvidia-smi. Stop and tell me if there is no NVIDIA GPU.
2. Run nvcc --version. If it is missing, explain how to install the CUDA Toolkit for my system and wait for my OK before installing anything.
3. Create a Python virtual environment in .venv, activate it, and run: pip install -e .
4. Run: lowbit build
5. Build and run the self-test. Every line must say PASS:
   nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test
6. Run: lowbit doctor
   It may only be missing a model. Fix anything else it reports.
7. Look at the free GPU memory and ask me which model I want. "lowbit models" lists them. Making one downloads it, so tell me the download size and wait for my OK. Then run:
   pip install -e ".[compress]"
   lowbit compress MODEL --bits 4
   Check that PyTorch sees the GPU first. Compressing needs much more GPU memory than running, so if it does not fit, tell me.
8. Run: lowbit serve MODEL
   Leave it running and give me the address it prints.

Do not change any source files. If a step fails, show me the exact error.`
const AGENTS=[['Claude Code','Paste it as your message, or keep it in CLAUDE.md.','For Claude Code'],['Codex','Paste it as your message, or keep it in AGENTS.md.','For Codex']]
choice($('#agents'),AGENTS,a=>`<button><b>${a[0]}</b><span class="more"><span>${a[1]}</span></span></button>`,n=>{$('#agent-file').textContent=AGENTS[n][2]},0);$('#agent-file').textContent=AGENTS[0][2];$('#agent-text').textContent=TASK;kit.copy($('#copy-agent'),()=>TASK)

async function connect(){
  try{const s=await engine.state();if(!Array.isArray(s.gpus)||!s.gpus.length)throw Error();live=s;gpus=s.gpus}catch{live=null;gpus=EXAMPLES}
  if(!gpus.some(g=>g.id===plan.gpu))plan.gpu=gpus[0].id
  render()
}

/* ---- Pages: every page has an address, and Back works ---- */
const TITLES={'/':'Memory','/models':'Models','/chat':'Chat','/connect':'Connect'}
let page
function route(){
  if(location.hash&&!location.hash.startsWith('#/'))return
  const next=TITLES[location.hash.slice(1)]?location.hash.slice(1):'/',first=page===undefined;if(next===page)return;page=next
  all('[data-page]').forEach(s=>{s.hidden=s.dataset.page!==page;s.classList.toggle('enter',!first&&!s.hidden)})
  all('.app-header nav a').forEach(a=>a.hash.slice(1)===page?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'))
  document.title=TITLES[page]+' - lowbit';if(!first){scrollTo({top:0,behavior:'instant'});$('#main').focus({preventScroll:true})}
}
addEventListener('hashchange',route)
$('.skip').onclick=e=>{e.preventDefault();$('#main').focus()}
$('#steps').onclick=e=>{const a=e.target.closest('a');if(a?.hash==='#/'){e.preventDefault();const n=[...$('#steps').children].indexOf(a),to=n===2?$('#bits [aria-checked=true]'):$('#ctx');to.scrollIntoView({block:'center',behavior:kit.still()?'instant':'smooth'});to.focus({preventScroll:true})}}

/* ---- Quick search ---- */
const mac=/Mac|iPhone|iPad/.test(navigator.platform);if(mac)$('#find kbd').textContent='⌘ K'
const ACTIONS=[...Object.entries(TITLES).map(([p,n])=>[n,'Page',()=>location.hash='#'+p]),...MODELS.map(m=>[m.name,'Choose model',()=>chooseModel(m.id)]),...FORMATS.map(f=>[f.bits+'-bit weights','Weight size',()=>{plan.bits=f.bits;render();location.hash='#/'}])]
let results=[],mark=0
const list=()=>{const q=$('#query').value.toLowerCase().trim();results=ACTIONS.filter(([n,k])=>(n+' '+k).toLowerCase().includes(q));mark=clamp(mark,0,Math.max(0,results.length-1));$('#found').innerHTML=results.map(([n,k],i)=>`<li role="option" id="r${i}" aria-selected="${i===mark}">${n}<span>${k}</span></li>`).join('')||'<li role="option" aria-disabled="true">Nothing found. Try a model name.</li>';results.length?$('#query').setAttribute('aria-activedescendant','r'+mark):$('#query').removeAttribute('aria-activedescendant');$('#r'+mark)?.scrollIntoView({block:'nearest'})}
const openFind=()=>{if($('#palette').open)return;$('#query').value='';mark=0;$('#palette').showModal();list()},go=n=>{const r=results[n];if(r){$('#palette').close();r[2]()}}
$('#find').onclick=openFind;addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();openFind()}})
$('#query').oninput=()=>{mark=0;list()};$('#query').onkeydown=e=>{const by={ArrowDown:1,ArrowUp:-1}[e.key];if(by&&results.length){e.preventDefault();mark=(mark+by+results.length)%results.length;list()}else if(e.key==='Enter'){e.preventDefault();go(mark)}}
$('#found').onclick=e=>{const li=e.target.closest('li[id]');if(li)go(+li.id.slice(1))};$('#palette').onclick=e=>{if(e.target===e.currentTarget)e.currentTarget.close()}

kit.buddy($('#mascot'));route();render();connect()
