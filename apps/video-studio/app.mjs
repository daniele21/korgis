import {terminal,frameCounts,validateOutput,statusLabel,elapsed,decoderName,explainRuntimeError} from './model.mjs';
import {createLab,renderPhaseReport} from './lab.mjs';
const $=id=>document.getElementById(id);
const set=(id,v)=>{const e=$(id);if(e.textContent!==String(v??'—'))e.textContent=String(v??'—');};
function runtimeError(raw){set('runtime-error-raw',raw||'');set('runtime-error',explainRuntimeError(raw));if(!raw)$('runtime-error-details').open=false;}
const API='/api/v1/video-studio';
const state={runtime:null,caps:null,jobs:[],selected:null,connected:false,busy:false,polling:false,revision:0,image:null,profile:{profile:'automatic',budget_gib:null,prefetch:true,extended_flash_attention:false,vae_direct_convolution:false,residency_trace:false,text_encoder:'bf16'}};
const request=async(path,body)=>{
  let response;
  try{response=await fetch(path,{cache:'no-store',...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),signal:AbortSignal.timeout(25000)});}catch(e){if(e.name==='TimeoutError'||e.name==='AbortError')throw Error('Backend request timed out. Check runtime status before retrying; the request may still be running.');throw e;}
  const raw=await response.text();let data;
  try{data=JSON.parse(raw);}catch{throw Error('Backend HTTP '+response.status+': '+(raw.slice(0,500)||'Empty response'));}
  if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail??data));
  return data;
};
const api=(p,b)=>request(API+p,b);
const mode=()=>document.querySelector('[name=mode]:checked').value;
const active=()=>state.jobs.some(j=>!terminal.has(j.status));
const selected=()=>state.jobs.find(j=>j.id===state.selected);
const lab=createLab({state,api,active,selected,refresh:()=>refresh(),selectJob:id=>{state.selected=id;showView('library');renderSelection();renderHistory();}});
const num=id=>Number($(id).value);
const output=()=>({width:num('width'),height:num('height'),video_frames:num('frames'),fps:num('fps')});
function showView(view){$('workspace-grid').dataset.view=view;$('composer').hidden=view!=='create';$('library').hidden=view!=='library';$('nav-create').setAttribute('aria-pressed',String(view==='create'));$('nav-library').setAttribute('aria-pressed',String(view==='library'));set('page-title',view==='create'?'Create a video':'Your video library');set('page-description',view==='create'?'Describe a scene. Choose an output. Generate locally.':'Review outputs, reuse settings and export results.');}
function frameLabels(){for(const option of $('frames').options)option.textContent=(Number(option.value)/num('fps')).toFixed(2)+' seconds';}
function decode(){
  const m=$('decoder').value;
  return {spatial_tiling:m==='safe'||m==='custom'&&$('spatial').checked,temporal_tiling:m!=='full'&&(m!=='custom'||$('temporal').checked),tile_size:m==='custom'?num('tile'):256,tile_overlap:m==='custom'?num('overlap'):.5};
}
function syncForm(){
  const o=output(),err=validateOutput(o.width,o.height,o.video_frames,o.fps),imageMode=mode()==='image';
  $('image-section').hidden=!imageMode;
  $('custom-tiles').hidden=$('decoder').value!=='custom';
  $('custom-dimensions').hidden=$('preset').value!=='custom';
  set('preset-hint',o.width*o.height>512*320?'Higher resolution increases compute and memory.':'Draft output prioritizes experimentation over detail.');
  const relative=o.width*o.height*o.video_frames/(512*320*33);set('duration-hint','Longer clips and higher FPS increase the number of frames needed. Selected output: '+relative.toFixed(2)+'× the default pixel-frame workload (not a time estimate).');
  set('decoder-hint',({safe:'Splits space and time into smaller pieces. Lower peak memory, but can repeat substantial decoding work.',temporal:'Keeps each spatial frame intact while splitting time. May be faster, but needs more working memory.',full:'Requests decoding without tiling. Highest memory risk; native fallback may still tile.',custom:'Choose how the decoder splits space and time. Changes affect decoding, not diffusion steps.'})[$('decoder').value]);
  set('advanced-summary',({safe:'Memory-saving',temporal:'Faster decoding',full:'Full decode',custom:'Custom'})[$('decoder').value]+' · seed '+$('seed').value);
  frameLabels();
  set('chars',$('prompt').value.length+' / 4000');
  set('output-summary',o.width+' × '+o.height+' · '+o.video_frames+' frames');
  set('duration',(o.video_frames/o.fps).toFixed(2)+' s');
  $('output-summary').parentElement.dataset.invalid=String(!!err);
  const ready=state.connected&&state.caps?.ready&&!lab.busy&&(!state.runtime?.enabled||state.runtime?.owned);
  $('generate').disabled=!ready||state.busy||!!err||!$('prompt').value.trim()||imageMode&&!state.image;
  $('generate').title=$('generate').disabled?'Complete the required inputs and start the model first.':'';
  set('generate-hint',err||(lab.busy?'Performance Lab is using the model.':!ready?'Start the model above. Your draft will stay here.':imageMode&&!state.image?'Choose a starting frame.':!$('prompt').value.trim()?'Describe the scene to enable generation.':active()?'This video will wait for the active job.':'Ready to generate locally.'));
  $('generate').firstChild.textContent=active()?'Queue video ':'Generate video ';
}
function renderRuntime(){
  const r=state.runtime,owned=!!r?.owned,enabled=!!r?.enabled,ready=!!state.caps?.ready;
  const connection=$('connection');connection.dataset.state=!state.connected?'error':ready?'ready':owned?'loading':'idle';
  set('connection-label',!state.connected?'Backend disconnected':lab.busy?'Benchmark running':r?.status==='external'?'External runtime':ready?'Runtime connected':owned?'Runtime starting':'Runtime stopped');
  const p=r?.startup_plan;
  const profiles={'automatic':'Automatic','performance':'Prioritize speed','low-memory':'Conserve memory'};
  set('runtime-summary',p?(p.force_low_memory?'Forced streaming · ':profiles[p.profile]+' · ')+p.backend_budget_gib+' GiB budget · '+(p.prefetch?'prefetch on':'prefetch off')+(p.extended_flash_attention?' · auto FA requested':'')+(p.vae_direct_convolution?' · direct VAE requested':'')+(p.residency_trace?' · debug trace':'')+' · encoder '+(p.text_encoder||'bf16').toUpperCase():(r?.error?'Startup failed':null)||(r?.status==='external'?'External process — stop it before using managed mode':'Next startup: '+profiles[state.profile.profile]+(state.profile.budget_gib?' · '+state.profile.budget_gib+' GiB':' · automatic budget')));
  const blocker=!state.connected?'Backend disconnected — check the npm terminal.':!enabled?'Managed runtime disabled. Start Video Studio via npm.':!r?.platform_supported?'Managed video requires Apple Silicon.':lab.busy?'A benchmark owns the runtime. Cancel it in Performance Lab first.':r?.status==='external'?(r.recoverable_orphan_pid?'A verified previous Video Studio runtime is still listening. Stop previous runtime to release the port.':'Another process is listening on the native port. Stop that process before starting.'):owned?'Runtime already started. Stop it before changing settings.':active()?'Unfinished jobs block startup. Use Release interrupted jobs when the runtime is stopped.':state.busy?'A runtime request is in progress.':'';
  $('start').disabled=!!blocker;
  $('force-start').disabled=!!blocker;
  set('startup-blocker',blocker);$('startup-blocker').hidden=!blocker||owned;
  set('force-blocker',blocker);$('force-blocker').hidden=!blocker;
  $('start').hidden=owned||lab.busy;$('stop').hidden=!owned||lab.busy;
  set('applied-runtime',p?'Active: '+p.profile+' · '+p.backend_budget_gib+' GiB · prefetch '+(p.prefetch?'on':'off')+(p.force_low_memory?' · forced streaming':'')+(p.extended_flash_attention?' · auto FA':'')+(p.vae_direct_convolution?' · direct VAE':''):'No active runtime.');
  if(r?.error&&!$('runtime-error-raw').textContent)runtimeError(r.error);
  $('runtime-alert').hidden=!$('runtime-error').textContent;
  $('runtime-settings').disabled=false;
  $('stop').disabled=!state.connected||!owned||active()||state.busy||lab.busy;
  $('recover').hidden=!enabled||owned||r?.status==='external'||!active();
  $('recover').disabled=state.busy||!state.connected||lab.busy;
  $('stop-orphan').hidden=!r?.recoverable_orphan_pid||owned||lab.busy;
  $('stop-orphan').disabled=!state.connected||state.busy||active();
  $('preview').disabled=!state.caps?.preview_modes?.includes('proj');if($('preview').disabled)$('preview').checked=false;
  set('placement-note',p?(p.force_low_memory?'Forced startup · normal memory gate bypassed. ':'')+'Startup plan · not measured residency':'No owned runtime plan.');
  const values=p?.placement||{};
  [...$('placement').querySelectorAll('dd')].forEach((el,i)=>el.textContent=values[['diffusion','te','vae'][i]]??'—');
}
function renderHistory(){
  const f=$('filter').value;
  const query=$('history-search').value.toLowerCase().trim();
  const jobs=state.jobs.filter(j=>(f==='all'||f==='active'&&!terminal.has(j.status)||f==='completed'&&j.status==='completed'||f==='failed'&&terminal.has(j.status)&&j.status!=='completed')&&j.request.prompt.toLowerCase().includes(query));
  set('nav-count',state.jobs.length?String(state.jobs.length):'');
  set('history-count',state.jobs.filter(j=>!terminal.has(j.status)).length+' active · '+state.jobs.length+' total');
  const list=$('history'),oldFocus=document.activeElement?.dataset.job;
  const signature=JSON.stringify([f,query,state.selected,jobs.map(j=>[j.id,j.status,j.cancel_requested])]);if(list.dataset.signature===signature)return;list.dataset.signature=signature;
  const fragment=document.createDocumentFragment();
  for(const j of jobs){
    const row=document.createElement('button');row.type='button';row.className='job-row';row.dataset.job=j.id;row.setAttribute('aria-pressed',String(j.id===state.selected));
    const symbol=document.createElement('span');symbol.className='job-symbol';symbol.textContent=j.status==='completed'?'▶':j.status==='generating'?'◌':'▤';symbol.setAttribute('aria-hidden','true');
    const main=document.createElement('span');main.className='job-main';const title=document.createElement('strong');title.textContent=j.request.prompt;
    const sub=document.createElement('span');sub.textContent=j.request.width+' × '+j.request.height+' · '+j.request.video_frames+' frames · '+decoderName(j.request);
    main.append(title,sub);const chip=document.createElement('span');chip.className='state-chip';chip.dataset.state=j.status;chip.textContent=statusLabel(j);
    row.append(symbol,main,chip);row.addEventListener('click',()=>{state.selected=j.id;renderSelection();renderHistory();});fragment.append(row);
  }
  if(!jobs.length){const p=document.createElement('p');p.className='history-empty';p.textContent='No generations in this view.';fragment.append(p);}
  list.replaceChildren(fragment);
  if(oldFocus)[...list.querySelectorAll('button')].find(x=>x.dataset.job===oldFocus)?.focus({preventScroll:true});
}
function renderSelection(){
  const j=selected(),pv=j?.preview;
  set('selected-title',j?j.request.prompt:'No generation selected');$('selected-title').title=j?.request.prompt||'';
  set('job-status',j?statusLabel(j):'Idle');$('job-status').dataset.state=j?.status||'idle';
  set('elapsed',j?.started?elapsed((j.completed||Date.now())-j.started):'—');
  set('sampling',pv?.total_steps?pv.step+'/'+pv.total_steps:j?.status==='generating'?'Not reported':'—');
  set('job-output',j?.result?j.result.frame_count+' frames':j?j.request.video_frames+' frames':'—');
  $('progress').hidden=!(j?.status==='generating'&&pv?.total_steps);if(pv?.total_steps)$('progress').value=100*pv.step/pv.total_steps;
  set('job-note',j?.status==='queued'?'Waiting in the native queue.':j?.status==='generating'?'Native job active. Sampling progress does not include VAE decoding.':j?.result?'Saved locally · '+j.result.fps+' fps':'');
  set('job-error',j?.error?(typeof j.error==='string'?j.error:j.error.message||JSON.stringify(j.error)):'');
  $('reuse').disabled=!j;$('reuse').hidden=!j||!terminal.has(j.status);$('cancel').hidden=!j||terminal.has(j.status);$('cancel').disabled=!state.connected||!j||terminal.has(j.status)||j.cancel_requested||state.busy||lab.busy;
  renderLive(j);$('download').hidden=j?.status!=='completed';
  const stage=$('stage'),key=j?j.id+':'+j.status:'empty';stage.dataset.state=j?.status||'empty';
  if(stage.dataset.key!==key){
    stage.dataset.key=key;
    if(j?.status==='completed'){const v=document.createElement('video');v.src=API+'/jobs/'+j.id+'/content';v.controls=true;v.playsInline=true;v.preload='metadata';stage.replaceChildren(v);}
    else{const panel=document.createElement('div');panel.className='empty-stage';const h=document.createElement('h3');h.textContent=j?statusLabel(j):'Your next video starts here';const p=document.createElement('p');p.textContent=j?.status==='generating'?'Generation is running locally. You can prepare another job.':j?.status==='queued'?'Waiting for the previous job to complete.':j?'See the generation details below.':'Write a prompt and start a local generation.';panel.append(h,p);stage.replaceChildren(panel);}
  }
  if(j?.status==='completed')$('download').href=API+'/jobs/'+j.id+'/content';
  renderPhaseReport(j);
  $('used-settings').hidden=!j;set('used-prompt',j?.request.prompt||'');
  const config=j?[decoderName(j.request),j.request.seed,j.startup_plan?.profile||'Not recorded',j.startup_plan?.backend_budget_gib!=null?j.startup_plan.backend_budget_gib+' GiB':'Not recorded',typeof j.startup_plan?.prefetch==='boolean'?(j.startup_plan.prefetch?'On':'Off'):'Not recorded',...['extended_flash_attention','vae_direct_convolution'].map(k=>typeof j.startup_plan?.[k]==='boolean'?(j.startup_plan[k]?'Requested':'Off'):'Not recorded')]:['—','—','—','—','—','—','—'];
  [...$('job-config').querySelectorAll('dd')].forEach((e,i)=>e.textContent=config[i]);
}
function renderLive(j){
  const live=j?.status==='generating'||j?.status==='queued';$('live-progress').hidden=!live;if(!live)return;
  const map={text_encoding:['Understanding the prompt','The text encoder prepares conditioning for the video.'],diffusion:['Generating motion','The diffusion model iteratively refines video and audio latents.'],audio_vae:['Decoding audio','The audio decoder reconstructs the sound waveform.'],video_vae:['Decoding video','The VAE converts latents to frames. This can take longer than sampling.'],saving:['Saving result','The native generation finished; waiting for the saved artifact.']};
  const phase=j.status==='generating'?j.live_phase?.phase:null,info=map[phase];
  set('live-phase',j.status==='queued'?'Waiting in queue':info?.[0]||'Generating · phase not reported');set('phase-description',j.status==='queued'?'The previous job must finish first.':info?.[1]||'The runtime is active. Detailed phase tracking requires an exclusively attributed native log.');set('phase-source',info?'Observed native log event':'No phase estimate');
  const group=['audio_vae','video_vae'].includes(phase)?'decode':phase,order=['text_encoding','diffusion','decode','saving'],index=order.indexOf(group);
  for(const node of $('phase-steps').children){const i=order.indexOf(node.dataset.phase);node.dataset.state=index<0?'unknown':i===index?'current':i<index?'passed':'pending';if(i===index)node.setAttribute('aria-current','step');else node.removeAttribute('aria-current');}
}
function render(){lab.render();renderRuntime();renderHistory();renderSelection();syncForm();}
async function refresh(){
  if(state.polling||state.busy)return;state.polling=true;const revision=state.revision;
  try{
    const [runtime,caps,data,benchmarks]=await Promise.all([api('/runtime'),api('/capabilities'),api('/jobs'),api('/benchmarks').catch(()=>null)]);
    if(revision===state.revision){
      const wasDisconnected=!state.connected;
      state.runtime=runtime;state.caps=caps;state.jobs=data.jobs;state.connected=true;
      if(benchmarks)lab.update(benchmarks);
      if(wasDisconnected)runtimeError('');
      if(!selected())state.selected=state.jobs[0]?.id||null;
      render();
    }
  }catch(e){if(revision===state.revision){state.connected=false;runtimeError(e.message+' — check the npm terminal.');render();}}
  try{const r=await request('/api/v1/resources'),s=r.observation?.system||{},a=s.available_memory_bytes,t=s.total_memory_bytes;
    const available=typeof a?.value==='number'?a.value:null,total=typeof t?.value==='number'?t.value:null;
    set('runtime-memory',available==null?'Memory estimate unavailable':(available/2**30).toFixed(1)+' GiB available');
    set('memory',available==null?'—':(available/2**30).toFixed(1)+' GiB');set('total-memory',total==null?'':'/ '+(total/2**30).toFixed(0)+' GiB');
    $('memory-meter').hidden=available==null||!total;if(available!=null&&total)$('memory-meter').value=Math.min(1,available/total);
    set('memory-source',available==null?'Unavailable':'Host available-memory estimate · system-wide, not job-attributed'+(available<8*2**30?' · below the default 8 GiB startup minimum':'') );
    const physical=s.compressed_physical_bytes?.value,logical=s.compressed_logical_bytes?.value,swap=s.swap_used_bytes?.value;
    const format=v=>typeof v==='number'?(v/2**30).toFixed(2)+' GiB':'Unavailable';
    set('compressed-physical',format(physical));set('compressed-logical',format(logical));set('swap-used',format(swap));
    set('compressed-savings',format(typeof physical==='number'&&typeof logical==='number'?Math.max(0,logical-physical):null));
    set('thermal',s.thermal_pressure?.value??'Unavailable');
  }catch{set('memory-source','System observation unavailable');for(const id of ['memory','compressed-physical','compressed-logical','compressed-savings','swap-used','thermal'])set(id,'Unavailable');$('memory-meter').hidden=true;set('total-memory','');}
  finally{state.polling=false;}
  if($('logs-dialog').open)refreshLogs();
}
async function mutate(action,errorId='runtime-error'){
  if(state.busy)return;state.revision++;state.busy=true;if(errorId==='runtime-error')runtimeError('');else set(errorId,'');render();
  try{await action();}
  catch(e){if(errorId==='runtime-error')runtimeError(e.message);else set(errorId,e.message);}
  finally{state.busy=false;await refresh();render();}
}
function loadProfile(){
  const p=state.profile;document.querySelector('[name=profile][value="'+p.profile+'"]').checked=true;
  $('budget').value=p.budget_gib??'';$('prefetch').checked=p.prefetch;$('extended-flash').checked=!!p.extended_flash_attention;$('direct-vae').checked=!!p.vae_direct_convolution;$('residency-trace').checked=!!p.residency_trace;$('text-encoder').value=p.text_encoder==='q8_0'?'q8_0':'bf16';
}
function renderInventory(plan){
  const d=plan?.memory_diagnostics,container=$('memory-plan-phases');$('memory-plan-details').hidden=!d;container.replaceChildren();if(!d)return;
  const fmt=v=>typeof v==='number'?(v/2**30).toFixed(2)+' GiB':'Unavailable';
  const total=document.createElement('p');total.className='hint';total.textContent='On disk: '+fmt(d.artifact_disk_bytes)+' · Serialized tensors: '+fmt(d.serialized_tensor_bytes);container.append(total);
  for(const [key,name] of [['text_encoding','Text encoder'],['diffusion','Diffusion'],['audio_vae','Audio VAE'],['video_vae','Video VAE']]){const x=d.phases[key],row=document.createElement('p');row.className='hint';row.textContent=name+' · '+fmt(x.serialized_active_weight_bytes)+' · '+x.requested_placement+(x.serialized_weights_exceed_backend_budget?' · serialized weights exceed budget':'');container.append(row);}
}
function readProfile(){return {profile:document.querySelector('[name=profile]:checked').value,budget_gib:$('budget').value?num('budget'):null,prefetch:$('prefetch').checked,extended_flash_attention:$('extended-flash').checked,vae_direct_convolution:$('direct-vae').checked,residency_trace:$('residency-trace').checked,text_encoder:$('text-encoder').value};}
function openMemory(){loadProfile();$('memory-plan-details').hidden=true;const owned=state.runtime?.owned;for(const e of $('memory-dialog').querySelectorAll('input,select'))e.disabled=!!owned||lab.busy;$('check-plan').disabled=!!owned||lab.busy;set('plan-result',owned?'Stop the runtime to modify startup settings.':'');$('runtime-advanced').open=false;$('runtime-override').open=!!$('runtime-error').textContent&&!owned;$('runtime-diagnostics').open=false;$('memory-dialog').showModal();}
function closeMemory(){if(!$('budget').checkValidity()){$('budget').reportValidity();return;}if(!state.runtime?.owned&&!lab.busy){state.profile=readProfile();try{localStorage.setItem('korgis-video-profile',JSON.stringify(state.profile));}catch{}}$('memory-dialog').close();renderRuntime();}
async function refreshLogs(){try{set('logs',(await api('/runtime/logs')).text||'No logs yet.');}catch(e){set('logs',e.message);}}
function imageFile(file){
  state.image=null;$('image-preview').hidden=true;$('image-preview').removeAttribute('src');set('image-label','Choose PNG, JPEG or WebP');syncForm();
  if(!file)return;
  if(file.size>8_000_000||!['image/png','image/jpeg','image/webp'].includes(file.type)){set('create-error','Choose PNG, JPEG or WebP under 8 MB.');return;}
  const reader=new FileReader();reader.onload=()=>{state.image=reader.result;$('image-preview').src=reader.result;$('image-preview').hidden=false;set('image-label',file.name);set('create-error','');syncForm();};reader.onerror=()=>set('create-error','Could not read the file.');reader.readAsDataURL(file);
}
for(const frames of frameCounts){const option=document.createElement('option');option.value=frames;option.textContent=frames;option.selected=frames===33;$('frames').append(option);}
$('preset').addEventListener('change',()=>{if($('preset').value!=='custom'){const [w,h]=$('preset').value.split('x');$('width').value=w;$('height').value=h;}syncForm();});
for(const id of ['width','height'])$(id).addEventListener('input',()=>{$('preset').value='custom';syncForm();});
for(const id of ['prompt','frames','fps','decoder','spatial','temporal','tile','overlap','seed'])$(id).addEventListener('input',syncForm);
for(const e of document.querySelectorAll('[name=mode]'))e.addEventListener('change',syncForm);
$('image').addEventListener('change',()=>imageFile($('image').files[0]));
$('random').addEventListener('click',()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]&0x7fffffff;syncForm();});
$('create').addEventListener('submit',e=>{e.preventDefault();if($('generate').disabled)return;mutate(async()=>{const j=await api('/jobs',{...output(),...decode(),prompt:$('prompt').value,seed:num('seed'),preview:$('preview').checked,init_image:mode()==='image'?state.image:null});state.selected=j.id;state.jobs.unshift(j);$('filter').value='all';},'create-error');});
$('cancel').addEventListener('click',()=>{const j=selected();if(j)mutate(()=>api('/jobs/'+j.id+'/cancel',{}),'job-error');});
$('reuse').addEventListener('click',()=>{const j=selected();if(!j)return;const r=j.request;$('prompt').value=r.prompt;$('seed').value=Math.max(0,r.seed);$('width').value=r.width;$('height').value=r.height;$('frames').value=r.video_frames;$('fps').value=r.fps;$('preset').value='custom';$('decoder').value='custom';$('spatial').checked=r.spatial_tiling??true;$('temporal').checked=r.temporal_tiling??true;$('tile').value=r.tile_size??256;$('overlap').value=r.tile_overlap??.5;$('preview').checked=!!r.preview&&!$('preview').disabled;document.querySelector('[name=mode][value="'+(j.has_starting_image?'image':'text')+'"]').checked=true;$('image').value='';imageFile(null);set('create-error',j.has_starting_image?'Select the original starting frame again.':r.seed===-1?'Original seed was random and is not recorded.':'');showView('create');$('advanced').open=true;syncForm();$('prompt').focus();});
$('filter').addEventListener('change',renderHistory);$('history-search').addEventListener('input',renderHistory);$('nav-create').onclick=()=>showView('create');$('nav-library').onclick=()=>showView('library');
$('start').addEventListener('click',()=>mutate(()=>api('/runtime/start',state.profile)));
$('force-start').addEventListener('click',()=>{if(!$('budget').checkValidity()){$('budget').reportValidity();return;}const requested=readProfile(),budget=requested.budget_gib;const kernels='\nExperimental kernels: extended Flash Attention '+(requested.extended_flash_attention?'ON':'OFF')+'; direct VAE convolution '+(requested.vae_direct_convolution?'ON':'OFF')+'; residency trace '+(requested.residency_trace?'ON':'OFF')+'; encoder '+requested.text_encoder.toUpperCase()+'.';if(confirm('Start despite low memory? Uses disk streaming, '+(budget??'up to 8')+' GiB backend budget and no prefetch. macOS may swap heavily, freeze or fail the generation. Save other work first.'+kernels)){$('memory-dialog').close();mutate(()=>api('/runtime/start',{...requested,profile:'low-memory',prefetch:false,force_low_memory:true}));}});
$('stop').addEventListener('click',()=>mutate(()=>api('/runtime/stop',{})));
$('stop-orphan').addEventListener('click',()=>{const pid=state.runtime?.recoverable_orphan_pid;if(pid&&confirm('Stop verified previous Video Studio runtime (PID '+pid+')? Ensure no other generation uses it.'))mutate(()=>api('/runtime/stop-orphan',{pid}));});
$('recover').addEventListener('click',()=>{if(confirm('Mark unfinished jobs as lost? Saved videos will remain.'))mutate(()=>api('/runtime/recover',{}));});
$('runtime-settings').addEventListener('click',openMemory);$('runtime-help').addEventListener('click',openMemory);
$('close-memory').addEventListener('click',()=>$('memory-dialog').close());$('save-memory').addEventListener('click',closeMemory);
for(const e of document.querySelectorAll('[name=profile]'))e.addEventListener('change',()=>{$('prefetch').checked=e.value!=='low-memory';set('plan-result','');});
$('check-plan').addEventListener('click',async()=>{const p=readProfile(),params=new URLSearchParams({profile:p.profile,prefetch:String(p.prefetch),extended_flash_attention:String(p.extended_flash_attention),vae_direct_convolution:String(p.vae_direct_convolution),residency_trace:String(p.residency_trace),text_encoder:p.text_encoder});if(p.budget_gib!=null)params.set('budget_gib',p.budget_gib);try{const plan=await api('/memory-plan?'+params);renderInventory(plan);set('plan-result',plan.backend_budget_gib+' GiB · '+Object.entries(plan.placement).map(([k,v])=>k+': '+v).join(' · ')+'. '+plan.warnings.join(' '));}catch(e){$('memory-plan-details').hidden=true;set('plan-result',e.message);}});
$('open-logs').addEventListener('click',()=>{$('memory-dialog').close();$('logs-dialog').showModal();refreshLogs();});$('close-logs').addEventListener('click',()=>$('logs-dialog').close());$('refresh-logs').addEventListener('click',refreshLogs);
function theme(t){document.documentElement.dataset.theme=t;$('theme').textContent=t==='dark'?'☀':'☾';$('theme').setAttribute('aria-label','Switch to '+(t==='dark'?'light':'dark')+' theme');try{localStorage.setItem('korgis-video-theme',t);}catch{}}
$('theme').addEventListener('click',()=>theme(document.documentElement.dataset.theme==='dark'?'light':'dark'));try{theme(localStorage.getItem('korgis-video-theme')==='light'?'light':'dark');}catch{}
try{const saved=JSON.parse(localStorage.getItem('korgis-video-profile')||'null');if(saved&&['automatic','performance','low-memory'].includes(saved.profile)&&(saved.budget_gib===null||Number.isInteger(saved.budget_gib)&&saved.budget_gib>=4&&saved.budget_gib<=256)&&typeof saved.prefetch==='boolean')state.profile={...state.profile,...saved,text_encoder:saved.text_encoder==='q8_0'?'q8_0':'bf16'};}catch{}
syncForm();render();refresh();setInterval(refresh,2000);setInterval(()=>{if(selected()?.status==='generating')renderSelection();},1000);
