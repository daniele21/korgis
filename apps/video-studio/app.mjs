import {terminal,frameCounts,validateOutput,statusLabel,elapsed,decoderName} from './model.mjs';
import {createLab,renderPhaseReport} from './lab.mjs';
const $=id=>document.getElementById(id);
const set=(id,v)=>{const e=$(id);if(e.textContent!==String(v??'—'))e.textContent=String(v??'—');};
const API='/api/v1/video-studio';
const state={runtime:null,caps:null,jobs:[],selected:null,connected:false,busy:false,polling:false,revision:0,image:null,profile:{profile:'automatic',budget_gib:null,prefetch:true}};
const request=async(path,body)=>{
  const response=await fetch(path,{cache:'no-store',...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),signal:AbortSignal.timeout(25000)});
  const data=await response.json();
  if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail??data));
  return data;
};
const api=(p,b)=>request(API+p,b);
const mode=()=>document.querySelector('[name=mode]:checked').value;
const active=()=>state.jobs.some(j=>!terminal.has(j.status));
const lab=createLab({state,api,active,selected,refresh:()=>refresh(),selectJob:id=>{state.selected=id;renderSelection();renderHistory();}});
const selected=()=>state.jobs.find(j=>j.id===state.selected);
const num=id=>Number($(id).value);
const output=()=>({width:num('width'),height:num('height'),video_frames:num('frames'),fps:num('fps')});
function decode(){
  const m=$('decoder').value;
  return {spatial_tiling:m==='safe'||m==='custom'&&$('spatial').checked,temporal_tiling:m!=='full'&&(m!=='custom'||$('temporal').checked),tile_size:num('tile'),tile_overlap:num('overlap')};
}
function syncForm(){
  const o=output(),err=validateOutput(o.width,o.height,o.video_frames,o.fps),imageMode=mode()==='image';
  $('image-section').hidden=!imageMode;
  $('custom-tiles').hidden=$('decoder').value!=='custom';
  set('decoder-hint',decode().spatial_tiling?'Spatial tiles reduce peak memory but may repeat work.':'No spatial tiling requested. Native OOM fallback may still tile.');
  set('chars',$('prompt').value.length+' / 4000');
  set('output-summary',o.width+' × '+o.height+' · '+o.video_frames+' frames');
  set('duration',(o.video_frames/o.fps).toFixed(2)+' s');
  $('output-summary').parentElement.dataset.invalid=String(!!err);
  const ready=state.connected&&state.caps?.ready&&!lab.busy&&(!state.runtime?.enabled||state.runtime?.owned);
  $('generate').disabled=!ready||state.busy||!!err||!$('prompt').value.trim()||imageMode&&!state.image;
  set('generate-hint',err||(!ready?'Start the local runtime to generate.':imageMode&&!state.image?'Choose a starting frame.':'Jobs run in the native queue. You can continue composing.'));
  $('generate').firstChild.textContent=active()?'Queue video ':'Generate video ';
}
function renderRuntime(){
  const r=state.runtime,owned=!!r?.owned,enabled=!!r?.enabled,ready=!!state.caps?.ready;
  const connection=$('connection');connection.dataset.state=!state.connected?'error':ready?'ready':owned?'loading':'idle';
  set('connection-label',!state.connected?'Backend disconnected':ready?'Runtime connected':owned?'Runtime starting':r?.status==='external'?'External runtime':'Runtime stopped');
  const p=r?.startup_plan;
  set('runtime-summary',p?'Q4 GGUF · Metal · '+(p.force_low_memory?'Forced startup · ':'')+p.profile+' · '+p.backend_budget_gib+' GiB':r?.error||'Q4 GGUF · Metal · '+(r?.status==='external'?'External process — stop manually':'Next startup: '+state.profile.profile+(state.profile.budget_gib?' · '+state.profile.budget_gib+' GiB':' · auto budget')));
  $('start').disabled=!state.connected||!enabled||!r?.platform_supported||owned||r?.status==='external'||active()||state.busy||lab.busy;
  $('force-start').disabled=$('start').disabled;
  $('stop').disabled=!state.connected||!owned||active()||state.busy||lab.busy;
  $('recover').hidden=!enabled||owned||r?.status==='external'||!active();
  $('recover').disabled=state.busy||!state.connected;
  $('preview').disabled=!state.caps?.preview_modes?.includes('proj');if($('preview').disabled)$('preview').checked=false;
  set('placement-note',p?(p.force_low_memory?'Forced startup · normal memory gate bypassed. ':'')+'Startup plan · not measured residency':'No owned runtime plan.');
  const values=p?.placement||{};
  [...$('placement').querySelectorAll('dd')].forEach((el,i)=>el.textContent=values[['diffusion','te','vae'][i]]??'—');
}
function renderHistory(){
  const f=$('filter').value;
  const jobs=state.jobs.filter(j=>f==='all'||f==='active'&&!terminal.has(j.status)||f==='completed'&&j.status==='completed'||f==='failed'&&terminal.has(j.status)&&j.status!=='completed');
  set('history-count',state.jobs.filter(j=>!terminal.has(j.status)).length+' active · '+state.jobs.length+' total');
  const list=$('history'),oldFocus=document.activeElement?.dataset.job;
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
  set('sampling',pv?.total_steps?pv.step+'/'+pv.total_steps:'—');
  set('job-output',j?.result?j.result.frame_count+' frames':j?j.request.video_frames+' frames':'—');
  $('progress').hidden=!(j?.status==='generating'&&pv?.total_steps);if(pv?.total_steps)$('progress').value=100*pv.step/pv.total_steps;
  set('job-note',j?.status==='queued'?'Waiting in the native queue.':j?.status==='generating'?'Native job active. Sampling progress does not include VAE decoding.':j?.result?'Saved locally · '+j.result.fps+' fps':'');
  set('job-error',j?.error?(typeof j.error==='string'?j.error:j.error.message||JSON.stringify(j.error)):'');
  $('reuse').disabled=!j;$('cancel').disabled=!state.connected||!j||terminal.has(j.status)||j.cancel_requested||state.busy||lab.busy;$('download').hidden=j?.status!=='completed';
  const stage=$('stage'),key=j?j.id+':'+j.status:'empty';
  if(stage.dataset.key!==key){
    stage.dataset.key=key;
    if(j?.status==='completed'){const v=document.createElement('video');v.src=API+'/jobs/'+j.id+'/content';v.controls=true;v.playsInline=true;v.preload='metadata';stage.replaceChildren(v);}
    else{const panel=document.createElement('div');panel.className='empty-stage';const h=document.createElement('h3');h.textContent=j?statusLabel(j):'Your next video starts here';const p=document.createElement('p');p.textContent=j?.status==='generating'?'Generation is running locally. You can prepare another job.':j?.status==='queued'?'Waiting for the previous job to complete.':j?'See the generation details below.':'Write a prompt and start a local generation.';panel.append(h,p);stage.replaceChildren(panel);}
  }
  if(j?.status==='completed')$('download').href=API+'/jobs/'+j.id+'/content';
  renderPhaseReport(j);
  const config=j?[decoderName(j.request),j.request.seed,j.startup_plan?.profile||'Not recorded']:['—','—','—'];
  [...$('job-config').querySelectorAll('dd')].forEach((e,i)=>e.textContent=config[i]);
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
      if(wasDisconnected)set('runtime-error','');
      if(!selected())state.selected=state.jobs[0]?.id||null;
      render();
    }
  }catch(e){if(revision===state.revision){state.connected=false;set('runtime-error',e.message+' — check the npm terminal.');render();}}
  try{const r=await request('/api/v1/resources'),s=r.observation?.system||{},a=s.available_memory_bytes,t=s.total_memory_bytes;
    const available=typeof a?.value==='number'?a.value:null,total=typeof t?.value==='number'?t.value:null;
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
  if(state.busy)return;state.revision++;state.busy=true;set(errorId,'');render();
  try{await action();}
  catch(e){set(errorId,e.message);}
  finally{state.busy=false;await refresh();render();}
}
function loadProfile(){
  const p=state.profile;document.querySelector('[name=profile][value="'+p.profile+'"]').checked=true;
  $('budget').value=p.budget_gib??'';$('prefetch').checked=p.prefetch;
}
function readProfile(){return {profile:document.querySelector('[name=profile]:checked').value,budget_gib:$('budget').value?num('budget'):null,prefetch:$('prefetch').checked};}
function openMemory(){loadProfile();const owned=state.runtime?.owned;for(const e of $('memory-dialog').querySelectorAll('input'))e.disabled=!!owned;$('check-plan').disabled=!!owned;set('plan-result',owned?'Stop the runtime to modify startup settings.':'');$('memory-dialog').showModal();}
function closeMemory(){if(!$('budget').checkValidity()){$('budget').reportValidity();return;}state.profile=readProfile();$('memory-dialog').close();renderRuntime();}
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
$('random').addEventListener('click',()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]&0x7fffffff;});
$('create').addEventListener('submit',e=>{e.preventDefault();if($('generate').disabled)return;mutate(async()=>{const j=await api('/jobs',{...output(),...decode(),prompt:$('prompt').value,seed:num('seed'),preview:$('preview').checked,init_image:mode()==='image'?state.image:null});state.selected=j.id;state.jobs.unshift(j);$('filter').value='all';},'create-error');});
$('cancel').addEventListener('click',()=>{const j=selected();if(j)mutate(()=>api('/jobs/'+j.id+'/cancel',{}),'job-error');});
$('reuse').addEventListener('click',()=>{const j=selected();if(!j)return;const r=j.request;$('prompt').value=r.prompt;$('seed').value=Math.max(0,r.seed);$('width').value=r.width;$('height').value=r.height;$('frames').value=r.video_frames;$('fps').value=r.fps;$('preset').value='custom';$('decoder').value='custom';$('spatial').checked=r.spatial_tiling??true;$('temporal').checked=r.temporal_tiling??true;$('tile').value=r.tile_size??256;$('overlap').value=r.tile_overlap??.5;$('preview').checked=!!r.preview&&!$('preview').disabled;document.querySelector('[name=mode][value="'+(j.has_starting_image?'image':'text')+'"]').checked=true;$('image').value='';imageFile(null);set('create-error',j.has_starting_image?'Select the original starting frame again.':r.seed===-1?'Original seed was random and is not recorded.':'');syncForm();$('prompt').focus();});
$('filter').addEventListener('change',renderHistory);
$('start').addEventListener('click',()=>mutate(()=>api('/runtime/start',state.profile)));
$('force-start').addEventListener('click',()=>{const budget=state.profile.budget_gib;if(confirm('Start despite low memory? Uses disk streaming, '+(budget??'up to 8')+' GiB backend budget and no prefetch. macOS may swap heavily, freeze or fail the generation. Save other work first.'))mutate(()=>api('/runtime/start',{profile:'low-memory',budget_gib:budget,prefetch:false,force_low_memory:true}));});
$('stop').addEventListener('click',()=>mutate(()=>api('/runtime/stop',{})));
$('recover').addEventListener('click',()=>{if(confirm('Mark unfinished jobs as lost? Saved videos will remain.'))mutate(()=>api('/runtime/recover',{}));});
$('runtime-settings').addEventListener('click',openMemory);$('edit-memory').addEventListener('click',openMemory);
$('close-memory').addEventListener('click',()=>$('memory-dialog').close());$('save-memory').addEventListener('click',closeMemory);
for(const e of document.querySelectorAll('[name=profile]'))e.addEventListener('change',()=>{$('prefetch').checked=e.value!=='low-memory';set('plan-result','');});
$('check-plan').addEventListener('click',async()=>{const p=readProfile(),params=new URLSearchParams({profile:p.profile,prefetch:String(p.prefetch)});if(p.budget_gib!=null)params.set('budget_gib',p.budget_gib);try{const plan=await api('/memory-plan?'+params);set('plan-result',plan.backend_budget_gib+' GiB · '+Object.entries(plan.placement).map(([k,v])=>k+': '+v).join(' · ')+'. '+plan.warnings.join(' '));}catch(e){set('plan-result',e.message);}});
$('open-logs').addEventListener('click',()=>{$('logs-dialog').showModal();refreshLogs();});$('close-logs').addEventListener('click',()=>$('logs-dialog').close());$('refresh-logs').addEventListener('click',refreshLogs);
function theme(t){document.documentElement.dataset.theme=t;$('theme').textContent=t==='dark'?'☀':'☾';$('theme').setAttribute('aria-label','Switch to '+(t==='dark'?'light':'dark')+' theme');try{localStorage.setItem('korgis-video-theme',t);}catch{}}
$('theme').addEventListener('click',()=>theme(document.documentElement.dataset.theme==='dark'?'light':'dark'));try{theme(localStorage.getItem('korgis-video-theme')==='light'?'light':'dark');}catch{}
syncForm();render();refresh();setInterval(refresh,2000);setInterval(()=>{if(selected()?.status==='generating')renderSelection();},1000);
