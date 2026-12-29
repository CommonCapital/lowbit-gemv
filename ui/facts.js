// Facts and formulas shared by the homepage and the app, so they can never disagree.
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

// What a coding agent is asked to do.
const TASK=`Install lowbit-gemv on this computer, start it, and tell me if my GPU works with it. You are inside a copy of the project.

1. Run nvidia-smi. If there is no NVIDIA GPU, do step 3, then the last part, "Without an NVIDIA GPU", and nothing else.
2. Run nvcc --version. If it is missing, explain how to install the CUDA Toolkit for my system and wait for my OK before installing anything.
3. Create a Python virtual environment in .venv, activate it, and run: pip install -e .
   If your commands do not share one terminal, activate it again each time, or call the programs inside .venv directly.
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
   Leave it running and give me the address it prints. If it stops when you finish, give me the command to start it again.

Without an NVIDIA GPU:
   Run: lowbit serve --open
   Leave it running and give me the address, as in step 8. Tell me what the Kaggle page there does: it runs jobs on a GPU in my own Kaggle account.
   It needs the kaggle command. If that is missing, tell me how to install it for my system. I sign in myself with: kaggle auth login

Never upload anything to Kaggle yourself. Do not change any source files. If a step fails, show me the exact error.`
