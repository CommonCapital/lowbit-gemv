// Signature UI kit: plain JavaScript, no dependencies. Defines window.kit.
(()=>{
const still=()=>matchMedia('(prefers-reduced-motion: reduce)').matches
const clamp=(x,low=0,high=1)=>Math.min(high,Math.max(low,x))
const smooth=x=>{x=clamp(x);return x*x*(3-2*x)}
const token=name=>getComputedStyle(document.documentElement).getPropertyValue(name).trim()
/** A token as a color a canvas understands, also when it is a color-mix(). */
function paint(name){const e=document.createElement('i');e.style.color=`var(${name})`;document.body.append(e);const c=getComputedStyle(e).color;e.remove();return c}

/** Draw only while the element is on screen. `frame(now,seconds)` returns true to keep going. */
function loop(element,frame){
  let id=0,last=0,seen=false
  const tick=now=>{id=0;const s=last?Math.min(.05,(now-last)/1000):0;last=now;if(frame(now,s))run()}
  function run(){if(!id&&seen&&!document.hidden)id=requestAnimationFrame(tick)}
  new IntersectionObserver(([e])=>{seen=e.isIntersecting;last=0;run()}).observe(element)
  document.addEventListener('visibilitychange',run)
  return run
}
/** How far a tall box has been scrolled past, 0 to 1. */
const progress=box=>{const r=box.getBoundingClientRect();return clamp(-r.top/Math.max(1,r.height-innerHeight))}
/** Show the beat with this number, and keep the others out of reach of the keyboard. */
const show=(beats,n)=>beats.forEach((b,i)=>{b.toggleAttribute('data-on',i===n);b.inert=i!==n})

/** Turn by drag with inertia, arrow keys and Home. `tap(x,y)` is a click without a drag. */
function drag(element,{turn,tap,home,changed}){
  let from,moved=0,vx=0,vy=0
  element.addEventListener('pointerdown',e=>{if(e.button)return;from=[e.clientX,e.clientY];moved=vx=vy=0;element.setPointerCapture(e.pointerId);element.dataset.held=''})
  element.addEventListener('pointermove',e=>{if(!from)return;const x=e.clientX-from[0],y=e.clientY-from[1];from=[e.clientX,e.clientY];moved+=Math.abs(x)+Math.abs(y);vx=vx*.6+x*.4;vy=vy*.6+y*.4;turn(x,y);changed()})
  const end=e=>{if(!from)return;from=undefined;delete element.dataset.held
    if(moved<6&&e.type==='pointerup'){vx=vy=0;const r=element.getBoundingClientRect();tap?.(e.clientX-r.left,e.clientY-r.top)}
    if(still())vx=vy=0
    changed()}
  element.addEventListener('pointerup',end);element.addEventListener('pointercancel',end)
  element.addEventListener('keydown',e=>{const step={ArrowLeft:[-24,0],ArrowRight:[24,0],ArrowUp:[0,-24],ArrowDown:[0,24]}[e.key];if(step){e.preventDefault();turn(...step);changed()}else if(e.key==='Home'){e.preventDefault();home?.();changed()}})
  return {held:()=>!!from,/** Call each frame. True while it still coasts. */glide(){if(from||Math.abs(vx)+Math.abs(vy)<.05)return false;vx*=.94;vy*=.94;turn(vx,vy);return true}}
}

/** The character's body on a canvas: a chip with three legs on each side, 2r wide. */
function drawChip(pen,x,y,r,{fill,legs,edge}){
  const b=r*.8;pen.fillStyle=legs
  for(const i of [-1,0,1])for(const s of [-1,1]){pen.fillRect(x+i*b*.56-r*.1,s>0?y+b-1:y-r*1.04,r*.2,r*.24+1);pen.fillRect(s>0?x+b-1:x-r*1.04,y+i*b*.56-r*.1,r*.24+1,r*.2)}
  pen.fillStyle=fill;pen.beginPath();pen.roundRect(x-b,y-b,2*b,2*b,r*.26);pen.fill();pen.strokeStyle=edge;pen.lineWidth=r*.1;pen.stroke()
}
/** Eyes and mouth on a canvas object. mood: 0 worried, 1 happy. */
function drawFace(pen,x,y,r,{look,mood=.7,blink,ink}){
  const dx=look?look[0]-x:0,dy=look?look[1]-y:r,far=Math.hypot(dx,dy)||1,t=Math.min(1,far/120)*r,a=x+dx/far*t*.34,b=y+dy/far*t*.28-r*.06
  pen.fillStyle=pen.strokeStyle=ink;pen.lineCap='round';pen.lineWidth=r*.13
  for(const s of [-1,1]){pen.beginPath();if(blink){pen.moveTo(a+s*r*.3-r*.12,b);pen.lineTo(a+s*r*.3+r*.12,b);pen.stroke()}else if(mood>.9){pen.arc(a+s*r*.3,b+r*.08,r*.14,Math.PI*1.1,Math.PI*1.9);pen.stroke()}else{pen.ellipse(a+s*r*.3,b,r*.11,r*.19,0,0,7);pen.fill()}}
  pen.lineWidth=r*.09;pen.beginPath();mood>.5?pen.arc(a,b+r*.2,r*.2,Math.PI*.15,Math.PI*.85):pen.arc(a,b+r*.52,r*.13,Math.PI*1.2,Math.PI*1.8);pen.stroke()
}

const watching=new Set();let pointer,looking=0
addEventListener('pointermove',e=>{pointer=[e.clientX,e.clientY];looking||=requestAnimationFrame(()=>{looking=0
  for(const [b,r] of [...watching].map(b=>[b,b.getBoundingClientRect()])){const dx=pointer[0]-r.x-r.width/2,dy=pointer[1]-r.y-r.height/2,far=Math.hypot(dx,dy)||1,t=Math.min(1,far/140);b.style.setProperty('--look-x',(dx/far*t*5).toFixed(2)+'px');b.style.setProperty('--look-y',(dy/far*t*4).toFixed(2)+'px')}})},{passive:true})
/** Fill <svg class="buddy" data-mood=".7"> with the character. Call again to change its mood. */
function buddy(svg,mood=Number(svg.dataset.mood??.7)){
  svg.setAttribute('viewBox','0 0 40 40');svg.setAttribute('aria-hidden','true');watching.add(svg)
  svg.innerHTML=`<path d="M11 1v38M20 1v38M29 1v38M1 11h38M1 20h38M1 29h38" stroke="var(--accent)" stroke-width="3.4"/><rect x="5" y="5" width="30" height="30" rx="5" fill="var(--face)"/><g class="face">${mood>.9?'<path class="line" d="M11 19q3.5-5 7 0M22 19q3.5-5 7 0"/>':'<g class="eyes"><ellipse cx="14.5" cy="18" rx="2.2" ry="3.6"/><ellipse cx="25.5" cy="18" rx="2.2" ry="3.6"/></g>'}<path class="line" d="${mood>.6?'M15.5 25q4.5 4.5 9 0':mood>.3?'M16 27h8':'M16 28.5q4-3.5 8 0'}"/></g>`
}

/** Mark an element with data-seen the first time it comes into view. */
function seen(element,then){const o=new IntersectionObserver(([e])=>{if(!e.isIntersecting)return;o.disconnect();element.dataset.seen='';then?.()},{threshold:.35});o.observe(element)}
/** Copy text and say so on the button. */
function copy(button,text){const name=button.textContent;let timer;button.setAttribute('aria-live','polite');button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(text());button.textContent='Copied'}catch{button.textContent='Select the text to copy it'}clearTimeout(timer);timer=setTimeout(()=>button.textContent=name,1800)})}
/** Arrow keys inside a role="radiogroup" of buttons. `pick(index)` runs on every choice. */
function radios(group,pick){
  const all=[...group.children],choose=n=>{all.forEach((b,i)=>{b.setAttribute('aria-checked',i===n);b.tabIndex=i===n?0:-1});pick(n)}
  all.forEach((b,i)=>{b.type='button';b.setAttribute('role','radio');b.addEventListener('click',()=>choose(i));b.addEventListener('keydown',e=>{const by={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];if(!by)return;e.preventDefault();const n=(i+by+all.length)%all.length;choose(n);all[n].focus()})})
  choose(0)
}
/** A name in dots that move away from the pointer and settle back. */
function dotWord(canvas,text){
  const pen=canvas.getContext('2d'),dim=paint('--quiet'),bright=paint('--soft');let dots=[],w=0,h=0,gap=5,at
  canvas.setAttribute('role','img');canvas.setAttribute('aria-label',text)
  const run=loop(canvas,now=>{
    pen.clearRect(0,0,w,h);const a=new Path2D(),b=new Path2D();let busy=false
    for(let i=0;i<dots.length;i+=6){
      if(at){const dx=dots[i+2]-at[0],dy=dots[i+3]-at[1],far=Math.hypot(dx,dy);if(far<90){const push=(1-far/90)*2.6/(far||1);dots[i+4]+=dx*push;dots[i+5]+=dy*push}}
      dots[i+4]=(dots[i+4]+(dots[i]-dots[i+2])*.045)*.84;dots[i+5]=(dots[i+5]+(dots[i+1]-dots[i+3])*.045)*.84;dots[i+2]+=dots[i+4];dots[i+3]+=dots[i+5]
      const moved=Math.abs(dots[i+2]-dots[i])+Math.abs(dots[i+3]-dots[i+1]);busy||=moved>.2
      const wave=Math.sin(dots[i]*.012-now*.0016+dots[i+1]*.02),r=gap*(.24+.1*wave+Math.min(.16,moved*.01)),path=wave>.55||moved>6?b:a
      path.moveTo(dots[i+2]+r,dots[i+3]);path.arc(dots[i+2],dots[i+3],r,0,7)
    }
    pen.fillStyle=dim;pen.fill(a);pen.fillStyle=bright;pen.fill(b);return busy||!!at||!still()
  })
  new ResizeObserver(()=>{
    const ratio=Math.min(2,devicePixelRatio||1);w=canvas.clientWidth;h=canvas.clientHeight;gap=w<700?3.4:5.5
    const c=document.createElement('canvas'),cw=c.width=Math.ceil(w/gap),ch=c.height=Math.ceil(h/gap),ink=c.getContext('2d',{willReadFrequently:true})
    ink.font='700 100px system-ui';const size=Math.min(100*cw*.96/ink.measureText(text).width,ch*1.05);ink.font=`700 ${size}px system-ui`;ink.textAlign='center';ink.textBaseline='middle';ink.fillText(text,cw/2,ch/2)
    const data=ink.getImageData(0,0,cw,ch).data,found=[];for(let y=0;y<ch;y++)for(let x=0;x<cw;x++)if(data[(y*cw+x)*4+3]>110)found.push(x*gap,y*gap,x*gap,y*gap,0,0)
    dots=new Float32Array(found);canvas.width=w*ratio;canvas.height=h*ratio;pen.setTransform(ratio,0,0,ratio,0,0);run()
  }).observe(canvas)
  canvas.addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();at=[e.clientX-r.left,e.clientY-r.top];run()})
  for(const kind of ['pointerleave','pointercancel'])canvas.addEventListener(kind,()=>{at=undefined;run()})
}
/** Mark the menu link of the section in the middle of the screen. */
function spy(nav){const links=[...nav.querySelectorAll('a[href^="#"]')],o=new IntersectionObserver(all=>{for(const e of all)if(e.isIntersecting)for(const a of links)a.hash==='#'+e.target.id?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current')},{rootMargin:'-45% 0px -50%'});document.querySelectorAll('main>[id]').forEach(e=>o.observe(e))}
window.kit={still,clamp,smooth,token,paint,loop,progress,show,drag,drawChip,drawFace,buddy,seen,copy,radios,dotWord,spy}
})()
