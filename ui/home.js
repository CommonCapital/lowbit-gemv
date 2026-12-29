const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)],{clamp,smooth,paint}=kit

all('svg.buddy').forEach(b=>kit.buddy(b));kit.spy($('.nav nav'));kit.dotWord($('.dot-word'),'lowbit')

/* ---- The story. One function gives the text, the chart and the board their numbers. ---- */
{
  const gpu=EXAMPLES.find(g=>g.id==='4060'),model=MODELS.find(m=>m.id==='qwen3-4b'),four=FORMATS.find(f=>f.bits===4)
  const big=weights(model,16),small=weights(model,4),c=talk(model,4096),k=.5*GB
  // squeeze: 0 is the original, 1 is 4-bit. The hero shows the result, then the original comes back to be squeezed.
  const squeeze=p=>p<.13?1:p<.4?1-smooth((p-.13)/.1):smooth((p-.4)/.32)
  const state=p=>{const q=squeeze(p),w=big+(small-big)*q,left=gpu.memory-w-c-k;return {gpu,w,c,k,q,left,bits:16*w/big,tps:left<0?0:four.reach*gpu.bandwidth*1e9/w}}
  const box=$('.story'),beats=[$('.hero'),...all('.beats .beat')],told=$('.told'),show=(e,t)=>{if(e.textContent!==t)e.textContent=t}
  $('#all').setAttribute('points',`0,${60-big/gpu.memory*56} 300,${60-small/gpu.memory*56}`)
  $('#done').setAttribute('points',$('#all').getAttribute('points'))
  $('#meter-source').textContent=`Calculated for Qwen3 4B, with 4,096 tokens of conversation and 0.5 GB for your screen. The walk shows at most ${Math.round(state(1).tps)} tokens a second on an ${gpu.name}, an estimate, 100 times slower.`
  let beat=-1,mood=1
  const board=memoryBoard($('#gpu'),{spare:1,mood:()=>mood,
    layout:(w,h)=>w<=820?h<620?[w/2,h*.265,w*.86,h*.24]:[w/2,h*.29,w*.9,h*.36]:[w*.71,h*.4,w*.54,h*.5],
    frame(){
      const p=kit.progress(box),s=state(p),next=p<.13?0:p<.4?1:s.q<.98?2:3,fits=s.left>=0
      if(next!==beat){beat=next;kit.show(beats,beat);told.toggleAttribute('data-on',beat>0);told.inert=!beat}
      mood=fits?1:.2
      show($('#answer'),fits?`Yes, ${gb(s.left)} to spare`:`No, ${gb(-s.left)} too big`);$('.ask').toggleAttribute('data-done',fits)
      show($('#bits-now'),s.bits.toFixed(1));show($('#size-now'),gb(s.w));$('#done').style.clipPath=`inset(-4px ${100-s.q*100}% -4px 0)`
      return cells(s,s.tps)}})
  addEventListener('scroll',board.run,{passive:true})
}

/* ---- The race. Tokens a second for 512 tokens, from RESULTS.md, the round with the smaller lead. ---- */
const RACES=[[['lowbit int4',78.2],['llama.cpp Q4_0',64.4],['llama.cpp Q4_K_M',58.7]],[['lowbit int3',88.4],['llama.cpp Q3_K_M',49.6],['llama.cpp Q3_K_S',44.5]]]
const run=()=>{const r=$('#lanes');delete r.dataset.seen;void r.offsetWidth;r.dataset.seen=''}
const lanes=n=>{const [ours,...rest]=RACES[n];$('#lead').textContent=`Writes ${(ours[1]/rest.find(r=>r[0].endsWith('K_M'))[1]).toFixed(1)}x faster than llama.cpp.`;$('#lanes').innerHTML=RACES[n].map(([name,tps],i)=>`<div class="lane"${i?'':' data-ours'}><div class="lane-name"><b>${name}</b><span>${(512/tps).toFixed(1)} s</span></div><div class="lane-track"><div class="lane-ball" style="animation-duration:${(512/tps).toFixed(2)}s"><svg class="buddy" data-mood="${i?.7:1}"></svg></div></div></div>`).join('');all('#lanes .buddy').forEach(b=>kit.buddy(b))}
const tabs=(group,pick)=>{const list=[...group.children];list.forEach((b,i)=>b.onclick=()=>{list.forEach((x,k)=>x.setAttribute('aria-pressed',k===i));pick(i)})}
lanes(0);kit.seen($('#lanes'));tabs($('#race-size'),n=>{lanes(n);run()});$('#again').onclick=run;$('#again').hidden=kit.still()

/* ---- The toy. Rise in perplexity in percent, [lowbit, llama.cpp], from RESULTS.md. ---- */
const TEXTS=['Articles','Python','JavaScript','Chat'],LOSS={4:[[2.3,2.9],[6.7,5.4],[3.9,3.7],[2.3,1.9]],3:[[9.2,12.7],[24.2,23.7],[14.7,15.7],[9.5,11.0]],2:[[50.7,51.7]]},SIZES=[4,3,2]
{
  let size=0,text=0
  const judge=()=>{
    const pair=LOSS[SIZES[size]][text],[ours,theirs]=pair||[],mood=!pair?.5:ours<5?1:ours<12?.7:ours<20?.5:.1
    $('#loss').textContent=pair?`+${ours}%`:'?';$('#loss-label').textContent=pair?'worse at guessing the next word':'not measured yet'
    $('.track').style.setProperty('--score',pair?clamp(1-ours/30):.3);kit.buddy($('#judge'),mood)
    $('#verdict').textContent=!pair?'We only tested 2-bit on articles. It did badly there.':`${ours<5?'Close to the original.':ours<12?'Somewhat worse than the original.':ours<30?'Clearly worse than the original.':'Too far. Only for experiments.'} llama.cpp at the same size: +${theirs}%.`}
  const pick=(group,names,then)=>{group.setAttribute('role','radiogroup');group.innerHTML=names.map(n=>`<button>${n}</button>`).join('');kit.radios(group,then)}
  pick($('#size'),SIZES.map(b=>b+'-bit'),n=>{size=n;judge()});pick($('#text'),TEXTS,n=>{text=n;judge()})
}

/* ---- Screens ---- */
const VIEWS=[['memory','Every cell is a piece of your GPU memory. Change the size and watch the model shrink.','#/'],['models','Each model, and the largest weights that fit your card.','#/models'],['connect','Choose the GPU, or hand the installation to a coding agent.','#/connect']]
const view=n=>{const [name,text,to]=VIEWS[n];$('#screen').href='app.html'+to;$('#screen img').src=`shot-${name}.jpg`;$('#screen img').alt=`Open the ${name} page of the app`;$('#shown').textContent=text};tabs($('#views'),view);view(0)

/* ---- Three ways in ---- */
const SETUP='pip install -e .\nlowbit build\nlowbit doctor\n\n# Downloads the model and makes it smaller\npip install -e ".[compress]"\nlowbit compress qwen3-4b --bits 4\n\n'
const WAYS=[['In your browser','Plan the memory, start a model and talk to it on a page.','Browser, from a copy of the project',SETUP+'# Starts the engine and opens the page\nlowbit serve --open'],
  ['In the terminal','Chat where you already work. Other programs can use the same engine.','Terminal, from a copy of the project',SETUP+'# Talk to it\nlowbit chat'],
  ['With a coding agent','Say "set up lowbit" in the project folder. Claude Code and Codex find the built-in skill. Or paste this message.','Message for Claude Code or Codex',TASK]]
$('#way').innerHTML=WAYS.map(([n,t])=>`<button><b>${n}</b><span class="more"><span>${t}</span></span></button>`).join('')
kit.radios($('#way'),n=>{$('#way-title').textContent=WAYS[n][2];$('#commands').textContent=WAYS[n][3];$('#commands').scrollTop=0});kit.copy($('#copy'),()=>$('#commands').textContent)
