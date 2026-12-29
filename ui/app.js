const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)],{clamp,paint}=kit
/* ---- State ---- */
// up: the engine answers. live: it also has a GPU to use.
let up=null,live=null,busy=false,gpus=EXAMPLES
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
const onKaggle=gpu=>gpu.id.startsWith('kaggle:')
const haveModels=gpu=>onKaggle(gpu)?up?.kaggle?.models:live?.models
const isRunning=s=>{const r=live?.running;return !!r&&r.model===s.model.id&&r.bits===s.format.bits&&r.context===CONTEXTS[plan.context]&&(r.gpu===undefined||r.gpu===s.gpu.id)}
const fits=(gpu,m,bits)=>weights(m,bits)+talk(m,CONTEXTS[plan.context])+plan.keep*GB<=gpu.memory

/* ---- Memory page ---- */
const choice=(group,items,label,pick,index)=>{group.setAttribute('role','radiogroup');group.innerHTML=items.map(label).join('');let ready=false;kit.radios(group,n=>{if(ready)pick(n)});ready=true
  group.choose=n=>[...group.children].forEach((b,i)=>{b.setAttribute('aria-checked',i===n);b.tabIndex=i===n?0:-1});group.choose(index)}
choice($('#bits'),FORMATS,f=>`<button>${f.bits}-bit</button>`,n=>{plan.bits=FORMATS[n].bits;render()},FORMATS.findIndex(f=>f.bits===plan.bits))
$('#ctx').value=plan.context;$('#keep').value=plan.keep
$('#ctx').oninput=e=>{plan.context=+e.target.value;render()}
$('#keep').oninput=e=>{plan.keep=+e.target.value;render()}

const nameOf=id=>MODELS.find(m=>m.id===id)?.name||id
function makeHint(j,model,format){
  if(j&&!j.done)return `Making ${nameOf(j.model)} in ${j.bits}-bit on Kaggle, ${Math.floor(j.seconds/60)} min so far. ${j.model==='qwen3-4b'?'This one took about 24 minutes in our test. ':''}Keep the Kaggle session open.`
  if(j?.error&&j.model===model.id&&j.bits===format.bits)return `Making it failed: ${j.error}`
  return `Your Kaggle session does not have it yet. ${model.id==='qwen3-4b'?'Making it took about 24 minutes in our test.':'Smaller models take less time than the 24 minutes Qwen3 4B took.'} To keep it for next time, save a version of the notebook with its output, then add it as an input.`}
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
  const start=$('#start'),same=isRunning(s),long=live&&CONTEXTS[plan.context]>live.max_context,kaggle=onKaggle(gpu),have=haveModels(gpu),making=up?.kaggle?.making,made=!live||!have||have.some(m=>m.id===model.id&&m.bits===format.bits)
  start.disabled=busy||(!!live&&!same&&(!ok||format.bits===16||!model.tied||long||!made&&(!kaggle||!!making&&!making.done)))
  start.textContent=!live?'Connect a GPU':same?'Stop the model':!made&&kaggle&&ok&&model.tied&&!long&&format.bits<16?`Make ${model.name} on Kaggle`:running?running.model===model.id&&running.bits===format.bits?'Restart with these choices':`Switch to ${model.name}`:`Start ${model.name}`
  $('#start-hint').textContent=busy?'Loading the model into the GPU.':!live?'':same?'Running now.':!ok?'It does not fit yet.':format.bits===16?'The engine runs 4, 3 and 2-bit weights.':!model.tied?'The text generator does not support this model yet.':long?`The engine remembers up to ${live.max_context.toLocaleString('en')} tokens. Choose a shorter conversation.`:!made&&kaggle?makeHint(making,model,format):!made?`Not on this computer yet. Make it in a terminal: lowbit compress ${model.id} --bits ${format.bits}`:''
  $('#steps').innerHTML=[['#/connect','GPU',gpu.name,live?'connected':'example'],['#/models','Model',model.name,ok?'fits':'too big'],['#/','Weights',format.bits+'-bit',format.use.toLowerCase()],['#/','Conversation',CONTEXTS[plan.context].toLocaleString('en')+' tokens',gb(s.c)]].map(([to,n,v,t])=>`<a href="${to}">${n}<b>${esc(v)}</b><span>${esc(t)}</span></a>`).join('')
  $('#trade-text').textContent=`${model.name} on ${live?'your':'the example'} ${gpu.name}, in each size.`
  $('#trade').innerHTML=FORMATS.map(f=>{const fit=fits(gpu,model,f.bits);return `<tr${f===format?' data-on':''}><th scope="row">${f.bits}-bit</th><td>${gb(weights(model,f.bits))}<small class="${fit?'':'state-bad'}">${fit?'Fits':'Does not fit'}</small></td><td>${fit?Math.round(speed(gpu,model,f))+' tokens/s':'Not possible'}</td><td>${f.loss?`+${f.loss}% on articles<small>${f.code?`+${f.code}% on code`:'Code not measured'}</small>`:'None'}</td><td class="${f.tone&&'state-'+f.tone}">${f.use}</td></tr>`}).join('')
  $('#trade-source').textContent=`Speed is an estimate, not a test of this model: memory speed of ${gpu.bandwidth} GB/s (${gpu.source||'measured on this GPU'}), times the share our kernel reached on a Tesla T4. Real text generation is slower, because attention over the conversation and the other steps are left out. Lost accuracy is the rise in perplexity of Qwen3 4B with GPTQ weights, on WikiText-2 articles and HumanEval Python code.`
  renderModels();renderEngine();renderChat()
  if(!written)$('#written').textContent=ok?'One trip writes one token. Shown 100 times slower.':'';$('#cell').textContent='';board.change(cells(s,ok?tps:0))
}

const PIECES=['The ','GPU ','reads ','every ','weight ','once ','to ','write ','each ','piece ','of ','text. ']
let written=0
const board=memoryBoard($('#board'),{
  moving:()=>!plan.paused,mood:()=>plan.bits===2?.2:plan.bits===3?.7:1,
  wrote(n){written=n;$('#written').textContent=PIECES.slice(0,(n-1)%PIECES.length+1).join('')},
  tap(k,i,size){const m=now().model;$('#cell').textContent=k==='model'?`This cell holds part of layer ${Math.min(m.layers,1+Math.floor(i/size*(m.layers+1)))} of ${m.layers}.`:k==='talk'?'This cell remembers the conversation.':k==='kept'?'This cell stays free for your screen.':k?'This cell is unused.':''}})
{
  const label=()=>{$('#pause').textContent=plan.paused?'Play':'Pause';$('#pause').hidden=kit.still()};label()
  $('#pause').onclick=()=>{plan.paused=!plan.paused;store();label();board.run()}
}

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
  const s=now(),same=isRunning(s),make=!same&&onKaggle(s.gpu)&&!haveModels(s.gpu).some(m=>m.id===s.model.id&&m.bits===s.format.bits);let error=''
  busy=true;render()
  try{take(await(same?engine.stop():make?engine.make(s.model.id,s.format.bits):engine.start({gpu:s.gpu.id,model:s.model.id,bits:s.format.bits,context:CONTEXTS[plan.context],keep_free:s.k})))}catch(e){error=`The engine could not do that: ${e.message}. Your choices are kept.`;await connect()}
  busy=false;render();if(error)$('#start-hint').textContent=error
}

/* ---- Chat ---- */
const EXAMPLE=[['you','Why does a smaller model answer faster?'],['it','The GPU reads every weight once for each token. Fewer bytes to read means less waiting.']]
let talkLog=[],writing=null
function renderChat(){
  const on=live?.running,name=on&&MODELS.find(m=>m.id===on.model)?.name;$('#chat-text').textContent=on?`${name||on.model} in ${on.bits}-bit, running on ${String(on.gpu).startsWith('kaggle:')?'Kaggle':'your GPU'}.`:'This is an example conversation. Start a model to have your own.'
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
  const look=JSON.stringify([gpus,!!up,up?.problem]);if(drawnGpus!==look){drawnGpus=look;$('#gpus-title').textContent=live?'Your GPUs':'Example GPUs, for planning';$('#connect-text').textContent=live?'Choose the GPU that runs your model.':'Use the NVIDIA GPU in this computer. Without one, run it on your Kaggle account.'
    choice($('#gpus'),gpus,g=>`<button><b>${esc(g.name)}</b><span class="more"><span class="small">${gb(g.memory)}, reads ${esc(g.bandwidth)} GB a second, ${esc(g.source||'measured here')}</span></span></button>`,n=>{plan.gpu=gpus[n].id;render()},Math.max(0,gpus.findIndex(g=>g.id===plan.gpu)))
    $('#engine').innerHTML=live?`<h2>The engine is running.</h2><p>Version ${esc(live.version)}. It has ${gpus.length} GPU${gpus.length===1?'':'s'} to use.</p>${live.gpus.every(onKaggle)&&up.problem?`<p class="small">This computer: ${esc(up.problem)}.</p>`:''}`:up?`<h2>The engine is running, without a GPU.</h2><p>This computer: ${esc(up.problem||'no GPU found')}.</p><p>You can still plan here, and run models on your own Kaggle account.</p><a class="button quiet" href="#/kaggle">Use Kaggle</a>`:`<h2>This page is not connected to the engine.</h2><p>The engine is the lowbit program on this computer. Start it in a terminal with <code>lowbit serve</code>, then open the address it prints.</p><p>It uses your NVIDIA GPU. Without one, start it anyway and use the Kaggle page.</p><p>Until then you can plan here. Your choices are saved in this browser.</p><button type="button" class="button quiet" id="retry">Look again</button>`}
  $('#preview').hidden=!!live;$('#preview').innerHTML=`<b>Planning mode.</b> ${up?'No GPU is connected yet':'No engine is connected'}, so the GPU is an example and nothing is running.`
  renderKaggle()
}
$('#engine').onclick=async e=>{if(e.target.id!=='retry')return;e.target.textContent='Looking';await connect();const b=$('#retry');if(b){b.textContent='Still not found';setTimeout(()=>b.textContent='Look again',1800)}}
const ssh=()=>{const v=$('#host').value.trim(),ok=/^\w[\w.-]*@[\w.:-]+$/.test(v);$('#host-hint').textContent=v&&!ok?'Write it as user@address, for example you@192.168.1.20.':'';$('#ssh').textContent=`ssh -N -L 8765:127.0.0.1:8765 ${ok?v:'you@gpu-computer'}\n\nThen open http://127.0.0.1:8765`}
$('#host').oninput=ssh;ssh();kit.copy($('#copy-ssh'),()=>$('#ssh').textContent.split('\n')[0])
const AGENTS=[['Claude Code','Paste it as your message, or keep it in CLAUDE.md.','For Claude Code'],['Codex','Paste it as your message, or keep it in AGENTS.md.','For Codex']]
choice($('#agents'),AGENTS,a=>`<button><b>${a[0]}</b><span class="more"><span>${a[1]}</span></span></button>`,n=>{$('#agent-file').textContent=AGENTS[n][2]},0);$('#agent-file').textContent=AGENTS[0][2];$('#agent-text').textContent=TASK;kit.copy($('#copy-agent'),()=>TASK)

/* ---- Kaggle ---- */
let linkError='',watching
function renderKaggle(){
  $('#live').hidden=!up?.live
  const k=up?.kaggle,on=k?.status==='ready',wait=k?.status==='connecting'
  $('#kaggle-go').disabled=!up||wait;$('#kaggle-go').textContent=wait?'Connecting':on||k?'Connect again':'Connect Kaggle';$('#kaggle-off').hidden=!k
  $('#link').disabled=!up||wait
  const text=linkError||(!up?'Start the engine with lowbit serve first. It works on a computer without a GPU too.':wait?k.step+'.':on?'Connected. Your Kaggle GPUs are in the list above. Kaggle ends a session that stays idle.':k?.error?`Not connected: ${k.error}.`:'')
  if($('#kaggle-status').textContent!==text)$('#kaggle-status').textContent=text
  $('#kaggle-status').classList.toggle('state-bad',!!linkError||k?.status==='failed')
}
$('#kaggle-form').onsubmit=async e=>{
  e.preventDefault();const link=$('#link').value.trim();linkError=link?'':'Paste the link first.';if(!link)return renderKaggle()
  $('#link').value=''
  try{take(await engine.kaggle(link))}catch(x){linkError=`That did not work: ${x.message}.`}
  render()
}
$('#kaggle-off').onclick=async()=>{linkError='';try{take(await engine.leaveKaggle())}catch(x){linkError=x.message+'.'}render()}

/** Uses a new state of the engine. */
function take(s){
  if(!s||!Array.isArray(s.gpus))throw Error('the engine sent something this page cannot read')
  const before=up?.kaggle?.status;up=s;live=s.gpus.length?s:null;gpus=live?s.gpus:EXAMPLES
  if(before==='connecting'&&s.kaggle?.status==='ready')plan.gpu=s.gpus.find(onKaggle).id
  if(!gpus.some(g=>g.id===plan.gpu))plan.gpu=(gpus.find(g=>g.id===live?.running?.gpu)||gpus[0]).id
  // Look again while something is happening on Kaggle.
  clearTimeout(watching);const k=s.kaggle,soon=k?.status==='connecting'?1000:k?.making&&!k.making.done?10000:0
  if(soon)watching=setTimeout(connect,soon)
}
async function connect(){
  try{take(await engine.state())}catch{up=live=null;gpus=EXAMPLES;if(!gpus.some(g=>g.id===plan.gpu))plan.gpu=gpus[0].id}
  render()
}

/* ---- Pages: every page has an address, and Back works ---- */
const TITLES={'/':'Memory','/models':'Models','/chat':'Chat','/kaggle':'Kaggle','/connect':'Connect'}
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
