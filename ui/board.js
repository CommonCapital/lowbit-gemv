/* The object: the GPU's memory. One cell is 1/16 GB. The reader has to cross every
   cell of the model to write one token, so a smaller model is a shorter trip.
   Options, all but canvas may be left out:
   moving() mood()     whether the reader walks, and how it feels (0 to 1)
   wrote(n)            n tokens are written
   tap(kind,i,size)    a cell was clicked, or nothing
   frame()             called before each picture; may return new cells, shown at once
   layout(w,h)         [center x, center y, room across, room down]
   spare               rows always kept in the picture for what does not fit */
/** Bytes to board cells. */
const cells=(s,tps)=>({w:s.w/GB*16,c:s.c/GB*16,k:s.k/GB*16,cells:Math.round(s.gpu.memory/GB)*16,tps})
function memoryBoard(canvas,o={}){
  const pen=canvas.getContext('2d'),COLS=16,SLOW=100
  const C=Object.fromEntries(['canvas','surface','accent','soft','control','edge','face','feature','bad','well'].map(n=>[n,paint('--'+n)]))
  const home={yaw:-.52,pitch:.62};let view={...home},w=0,h=0,look,time=0,at=0,written=0,data={w:0,c:0,k:0,cells:128,tps:0},shown={w:0,c:0,k:0},picked=-1,hops=[]
  const rows=()=>data.cells/COLS,spill=()=>clamp(Math.ceil((shown.w+shown.c+shown.k-data.cells)/COLS),0,5)
  const place=(x,y,z)=>{const R=rows()+Math.max(spill(),o.spare||0),a=(x-COLS/2),b=(z-R/2),c=Math.cos(view.yaw),s=Math.sin(view.yaw),span=Math.hypot(COLS,R),[mx,my,across,down]=o.layout?.(w,h)||[w/2,h*.53,w*.92,h*.74],k=Math.min(across/span,down/span/Math.max(.55,Math.sin(view.pitch)))
    return [mx+(a*c-b*s)*k,my+((a*s+b*c)*Math.sin(view.pitch)-y*Math.cos(view.pitch))*k]}
  // Even rows run forward and odd rows run back, so the reader never jumps.
  const spot=i=>{const r=Math.floor(i/COLS),q=i%COLS;return [r%2?COLS-1-q:q,r+(i>=data.cells?.8:0)]}
  const kind=i=>i<shown.w?'model':i<shown.w+shown.c?'talk':i>=data.cells-shown.k&&i<data.cells?'kept':'free'
  const hand=kit.drag(canvas,{turn(x,y){view.yaw+=x*.005;view.pitch=clamp(view.pitch+y*.004,.3,1.25)},home(){view={...home}},changed:()=>run(),tap(px,py){
    let best=[34];for(let i=0;i<data.cells;i++){const [x,z]=spot(i),p=place(x+.5,.2,z+.5),d=Math.hypot(p[0]-px,p[1]-py);if(d<best[0])best=[d,i]}
    picked=best[1]??-1;if(picked>=0&&!kit.still()){const [x,z]=spot(picked);hops=[...hops.slice(-4),{x,z,age:0}]}o.tap?.(picked<0?'':kind(picked),picked,shown.w);run()}})
  addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();look=[e.clientX-r.left,e.clientY-r.top]},{passive:true})
  const quad=(points,fill,alpha,line)=>{pen.beginPath();points.forEach(p=>pen.lineTo(...p));pen.closePath();if(fill){pen.globalAlpha=alpha;pen.fillStyle=fill;pen.fill()}if(line){pen.globalAlpha=.55;pen.strokeStyle=line;pen.lineWidth=1;pen.stroke()}}
  // A click sends a small wave over the cells.
  const hop=(x,z)=>hops.reduce((sum,v)=>sum+.9*Math.exp(-v.age*2.4)*Math.exp(-((Math.hypot(x-v.x,z-v.z)-v.age*8)**2)*.8),0)
  function draw(_,step){
    const quiet=kit.still(),moving=o.moving?.()!==false&&!quiet,next=o.frame?.();let settling=false;if(next){data=next;Object.assign(shown,{w:next.w,c:next.c,k:next.k})}
    hops.forEach(v=>v.age+=step);hops=hops.filter(v=>v.age<1.4)
    for(const k of ['w','c','k']){const d=data[k]-shown[k];if(Math.abs(d)>.05&&!quiet){shown[k]+=d*Math.min(1,step*7||.02);settling=true}else shown[k]=data[k]}
    if(moving){time+=step;if(data.tps){at+=step*data.tps/SLOW;if(at>=1){at%=1;written++;o.wrote?.(written)}}}
    const coasting=hand.glide(),R=rows();pen.clearRect(0,0,w,h);if(!w)return false
    quad([place(-.5,-.25,-.5),place(COLS+.5,-.25,-.5),place(COLS+.5,-.25,R+.5),place(-.5,-.25,R+.5)],C.surface,1,C.control)
    const reader=data.tps?at*shown.w:0,total=Math.min(data.cells+spill()*COLS,Math.max(data.cells,Math.ceil(shown.w+shown.c+shown.k)))
    const s=Math.sin(view.yaw),c=Math.cos(view.yaw),list=Array.from({length:total},(_,i)=>{const [x,z]=spot(i);return [x*s+z*c,i,x,z]}).sort((a,b)=>a[0]-b[0])
    const [rx,rz]=spot(clamp(Math.floor(reader),0,Math.max(0,Math.ceil(shown.w)-1))),along=Math.floor(rz)%2?-(reader%1):reader%1,ball=[clamp(rx+.5+along,.5,COLS-.5),rz+.5];let placed=!data.tps&&!o.frame
    const face=()=>{placed=true;const [x,y]=place(ball[0],1.05+(moving?.12*Math.abs(Math.sin(time*9)):0),ball[1]),r=clamp(w/30,16,25);pen.globalAlpha=1;kit.drawChip(pen,x,y,r,{fill:C.face,legs:C.soft,edge:C.canvas});kit.drawFace(pen,x,y,r,{look:look&&[look[0]-0,look[1]-0],mood:hops.length?1:o.mood?.()??1,blink:moving&&time%4.3<.13,ink:C.feature})}
    const depth=ball[0]*s+ball[1]*c
    for(const [far,i,x,z] of list){
      if(!placed&&far>depth+.4)face()
      const k=kind(i),over=i>=data.cells,behind=reader-i,lit=k==='model'&&behind>=0&&behind<7&&data.tps?1-behind/7:0,tall=(over?.35:k==='model'?.42+lit*.3:k==='talk'?.24:k==='kept'?.06:0)+hop(x,z)
      const g=.08,a=[x+g,z+g],b=[x+1-g,z+g],d=[x+1-g,z+1-g],e=[x+g,z+1-g],top=[a,b,d,e].map(v=>place(v[0],tall,v[1]))
      if(over){quad(top,C.bad,.22,C.bad);continue}
      if(k==='free'||k==='kept'){quad(top,k==='kept'?C.control:C.well,k==='kept'?.3:.8,C.control);if(i===picked)quad(top,null,1,C.soft);continue}
      const fill=k==='model'?C.accent:C.soft
      for(const [p,q,n] of [[a,b,-c],[b,d,s],[d,e,c],[e,a,-s]])if(n>0)quad([place(p[0],tall,p[1]),place(q[0],tall,q[1]),place(q[0],0,q[1]),place(p[0],0,p[1])],C.canvas,1),quad([place(p[0],tall,p[1]),place(q[0],tall,q[1]),place(q[0],0,q[1]),place(p[0],0,p[1])],fill,k==='model'?.42:.2)
      quad(top,C.canvas,1);quad(top,fill,k==='model'?.9+lit*.1:.42,i===picked||lit>.6?C.soft:null)
    }
    if(!placed)face();pen.globalAlpha=1
    return settling||coasting||hops.length>0||hand.held()||(moving&&!!data.tps)
  }
  const run=kit.loop(canvas,draw)
  new ResizeObserver(()=>{const r=Math.min(2,devicePixelRatio||1);w=canvas.clientWidth;h=canvas.clientHeight;canvas.width=w*r;canvas.height=h*r;pen.setTransform(r,0,0,r,0,0);draw(0,0);run()}).observe(canvas)
  return {run,change(next){data=next;picked=-1;run()}}
}
