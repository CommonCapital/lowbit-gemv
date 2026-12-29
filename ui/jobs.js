/* Jobs on the person's own Kaggle account. The engine uploads only after a yes for the files shown here. */
const KINDS=[['check','Test the connection','A tiny private notebook without a GPU. It takes a minute or two once Kaggle starts it.'],
  ['make','Make a model','Downloads a model on Kaggle and makes it smaller. It stays in your notebook there. Uses GPU hours: 24 minutes for Qwen3 4B in our test.'],
  ['ask','Ask questions','A model you made answers your list, and the answers come back here. Uses GPU hours.']]
const JOB_STATES={starting:'Uploading',unsure:'Checking',queued:'Waiting at Kaggle',running:'Running',unknown:'Unknown state',fetching:'Getting the result',done:'Done',failed:'Failed',refused:'Not started',cancelled:'Cancelled'}
let jobKind=0,jobPlan=null,jobTimer,jobList=[]
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e}
const minutes=s=>s<90?Math.round(s)+' s':Math.round(s/60)+' min'

function pickKind(n){jobKind=n;$('#job-model').hidden=n===0;$('#job-ask').hidden=n!==2}
choice($('#kinds'),KINDS,([,n,t])=>`<button type="button"><b>${n}</b><span class="more"><span class="small">${t}</span></span></button>`,pickKind,0);pickKind(0)
$('#job-which').innerHTML=MODELS.filter(m=>m.tied).map(m=>`<option value="${m.id}">${m.name}</option>`).join('');$('#job-which').value=MODELS.some(m=>m.tied&&m.id===plan.model)?plan.model:'qwen3-4b'
try{$('#job-user').value=localStorage.lowbitKaggleName||''}catch{}
kit.copy($('#copy-install'),()=>$('#install').textContent)

function describe(j){const s=j.settings;return s.kind==='check'?'Connection test':`${s.kind==='make'?'Make':'Ask'} ${nameOf(s.model)}, ${s.bits}-bit`}
function drawJob(j){
  const li=el('li'),head=el('div',null,'job-head');li.dataset.id=j.id
  head.append(el('b',describe(j)),el('span',JOB_STATES[j.state]||j.state,j.state==='done'?'state-good':['failed','refused'].includes(j.state)?'state-bad':''));li.append(head)
  if(j.detail)li.append(el('p',j.detail,'small'))
  const r=j.result
  if(r?.answers)r.answers.forEach((a,i)=>{const d=el('details');d.append(el('summary',j.settings.questions[i]),el('p',a.text+(a.cut?' (stopped at the length limit)':''),'answer'),el('p',`${a.tokens} tokens, ${Math.round(a.tokens/Math.max(a.seconds,.001))} tokens a second on ${r.gpu}`,'small'));li.append(d)})
  else if(r?.bytes)li.append(el('p',`${gb(r.bytes)}, made in ${minutes(r.seconds)}. It is in the notebook's output on Kaggle.`,'small'))
  else if(r?.python)li.append(el('p',`Kaggle works. It ran Python ${r.python} on ${r.cpus} CPUs.`,'small'))
  const foot=el('div',null,'job-foot')
  if(j.state!=='refused'){const a=el('a',j.open?'Open or cancel it on Kaggle':'Open it on Kaggle');a.href=j.link;a.target='_blank';a.rel='noreferrer';foot.append(a)}
  if(j.result?.bytes){const b=el('button','Ask it questions','button quiet');b.type='button';b.dataset.ask=j.id;foot.append(b)}
  if(!j.open){const b=el('button','Remove from list','button quiet');b.type='button';b.dataset.forget=j.id;foot.append(b)}
  li.append(foot);return li
}
let drawnJobs=''
function takeJobs(s){
  jobList=s.jobs;$('#job-setup').hidden=s.installed;$('#install').textContent=s.install.join('\n');$('#job-preview').disabled=false
  $('#jobs-note').textContent=s.paused?`Kaggle asked to wait. lowbit looks again in ${Math.ceil(s.paused/60)} min.`:s.jobs.length?'':'No jobs yet.'
  const look=JSON.stringify(s.jobs);if(look!==drawnJobs){drawnJobs=look;$('#jobs').replaceChildren(...s.jobs.map(drawJob));$('#sources').replaceChildren(...s.jobs.filter(j=>j.result?.bytes).map(j=>{const o=el('option',describe(j));o.value=j.notebook;return o}))}
  // This asks the engine on this computer. The engine asks Kaggle at most every 20 seconds.
  clearTimeout(jobTimer);if(s.jobs.some(j=>j.open))jobTimer=setTimeout(loadJobs,3000)
}
async function loadJobs(){
  try{takeJobs(await engine.jobs())}catch{$('#job-preview').disabled=true;$('#jobs-note').textContent='';$('#job-hint').textContent='Start the engine with lowbit serve first. It works without a GPU too.'}
}
$('#jobs').onclick=async e=>{
  const id=e.target.dataset.forget,ask=e.target.dataset.ask
  if(ask){const j=jobList.find(j=>j.id===ask);$('#kinds').children[2].click();$('#job-which').value=j.settings.model;$('#job-bits').value=j.settings.bits;$('#job-source').value=j.notebook;$('#job-questions').focus()}
  if(id)try{takeJobs(await engine.forgetJob(id))}catch(x){$('#jobs-note').textContent=x.message+'.'}
}
$('#job-form').onsubmit=async e=>{
  e.preventDefault();const kind=KINDS[jobKind][0],username=$('#job-user').value.trim()
  if(!username){$('#job-hint').textContent='Write your Kaggle username first.';return $('#job-user').focus()}
  try{localStorage.lowbitKaggleName=username}catch{}
  const job={kind,username};if(kind!=='check')Object.assign(job,{model:$('#job-which').value,bits:+$('#job-bits').value})
  if(kind==='ask')Object.assign(job,{source:$('#job-source').value.trim(),questions:$('#job-questions').value.split('\n').map(q=>q.trim()).filter(Boolean)})
  $('#job-preview').disabled=true;$('#job-hint').textContent='Checking the job and your sign-in.'
  try{jobPlan=await engine.previewJob(job);showConsent();$('#job-hint').textContent=''}catch(x){$('#job-hint').textContent=x.message+'.'}
  $('#job-preview').disabled=false
}
function showConsent(){
  const p=jobPlan;$('#consent-hint').textContent='';$('#consent-yes').disabled=false
  $('#consent-facts').replaceChildren(...[['Goes to',`${p.notebook}, a private notebook in your account`],['GPU',p.gpu?'T4 x2. It uses your weekly GPU hours':'None'],['Internet in the notebook',p.internet?'On, to download the model':'Off'],['Stops after',minutes(p.longest)+' at most'],['Command',p.command]].flatMap(([a,b])=>[el('dt',a),el('dd',b)]))
  $('#consent-files').replaceChildren(...p.files.map(f=>{const d=el('details'),pre=el('pre',f.text);pre.tabIndex=0;d.append(el('summary',`${f.name}, ${Math.max(1,Math.round(new Blob([f.text]).size/1024))} KB`),pre);return d}))
  $('#consent').showModal();$('#consent-no').focus()
}
$('#consent-no').onclick=()=>$('#consent').close()
$('#consent').onclose=()=>{jobPlan=null}
$('#consent-yes').onclick=async()=>{
  const p=jobPlan;if(!p)return;$('#consent-yes').disabled=true;$('#consent-hint').textContent='Starting.'
  try{takeJobs(await engine.startJob(p.id,p.digest));$('#consent').close();$('#job-hint').textContent='Started. You can close this page: lowbit follows the job while it runs.'}catch(x){$('#consent-hint').textContent=x.message+'.'}
}
loadJobs()
