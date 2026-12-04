const $=id=>document.getElementById(id);
const API='/api/v1/video-studio';
const activeStates=new Set(['pending','starting','running','cancelling']);
const seconds=v=>typeof v==='number'?v.toFixed(1)+' s':'—';
const gib=v=>typeof v==='number'?(v/2**30).toFixed(1)+' GiB':'—';
const set=(id,v)=>{if($(id).textContent!==String(v))$(id).textContent=v;};
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e;};
const option=(v,t)=>{const e=el('option',t);e.value=v;return e;};
const choose=(items,value,label)=>{const e=el('select');e.setAttribute('aria-label',label);for(const [v,t] of items)e.append(option(v,t));e.value=value;return e;};
function link(text,url){const a=el('a',text,'text-btn');a.href=url;a.download='';return a;}
function timeOf(j){return j?.performance?.phase_seconds?.total;}
export function renderPhaseReport(job){
  const report=job?.performance,phases=report?.phase_seconds;
  $('export-job').hidden=!job||!['completed','failed','cancelled','lost'].includes(job.status);
  if(job)$('export-job').href=API+'/jobs/'+job.id+'/export';
  $('phase-report').hidden=!report;
  if(!report)return;
  $('job-report').href=API+'/jobs/'+job.id+'/report';
  $('job-log').href=API+'/jobs/'+job.id+'/log';
  $('job-log').hidden=!phases;
  const bars=$('phase-bars');const signature=JSON.stringify([job?.id,report.status,report.phase_seconds,report.sample_count,report.native_buffer_releases,report.phase_resources]);if(bars.dataset.signature===signature)return;bars.dataset.signature=signature;bars.replaceChildren();
  if(!phases){bars.append(el('p',report.reason||'Native timings unavailable.','hint'));return;}
  for(const [key,name] of [['text_encoding','Text encoder'],['diffusion','Diffusion'],['audio_vae','Audio VAE'],['video_vae','Video VAE']]){
    if(typeof phases[key]!=='number')continue;
    const row=el('div',null,'phase-line');const track=el('div',null,'phase-track');const progress=el('progress');
    progress.max=Math.max(phases.total||0,phases[key],1);progress.value=phases[key];progress.setAttribute('aria-label',name+' duration');track.append(progress);
    row.append(el('span',name),track,el('strong',seconds(phases[key])));bars.append(row);
  }
  bars.append(el('p','Native total: '+seconds(phases.total)+' · samples: '+(report.sample_count??0),'hint'));
  if(report.phase_resources?.phases){const details=el('details');details.append(el('summary','Sampled memory by phase'));for(const [phase,x] of Object.entries(report.phase_resources.phases)){details.append(el('p',phase+' · RSS peak sample '+gib(x.max_sampled_native_rss_bytes)+' · available min '+gib(x.min_sampled_available_bytes)+' · '+x.sample_count+' samples','hint'));}details.append(el('p','System counters and process RSS, not physical GPU allocation. Phase boundaries are approximate.','hint'));bars.append(details);}
  if(report.native_buffer_releases){const details=el('details');details.append(el('summary','Native weight-buffer release events'));for(const [phase,kinds] of Object.entries(report.native_buffer_releases)){for(const [kind,x] of Object.entries(kinds))details.append(el('p',phase+' · '+kind+' · '+x.events+' release events · '+x.reported_released_mib.toFixed(1)+' MiB cumulative','hint'));}details.append(el('p','Reported buffer releases can repeat; they are not net RAM reclaimed. Phase tags use the latest native marker.','hint'));bars.append(details);}else if(job?.startup_plan?.residency_trace)bars.append(el('p','No native release events observed in the attributed log.','hint'));
  bars.append(el('p','GPU mean (system): '+(report.sample_mean_gpu_utilization_pct==null?'Unavailable':report.sample_mean_gpu_utilization_pct.toFixed(1)+'%')+' · Swap in/out: '+gib(report.swapin_bytes_delta)+' / '+gib(report.swapout_bytes_delta),'hint'));
}
export function createLab({state,api,active,selected,refresh,selectJob}){
  let data={suites:[],busy:false,enabled:false},selectedSuite='',saving=false;
  const cases=$('lab-cases');
  function addCase(budget=8,decoder='safe',profile='low-memory',prefetch=false,extendedFA=false,directVAE=false,encoder='bf16',workload='reference'){
    if(cases.children.length>=12)return;
    const row=el('tr');
    const p=choose([['low-memory','Disk streaming'],['automatic','Auto-fit'],['performance','Resident diffusion']],profile,'Trial memory profile');
    const b=el('input');b.type='number';b.min=4;b.max=22;b.value=budget;b.setAttribute('aria-label','Trial budget');
    const d=choose([['safe','Spatial + temporal'],['temporal','Temporal only'],['full','Full decode'],['tile384','384 tile + temporal'],['tile512','512 tile + temporal']],decoder,'Trial decoder');
    const enc=choose([['bf16','BF16'],['q8_0','Q8_0']],encoder,'Trial text encoder');
    const work=choose([['reference','Same as reference'],['fast_draft','384×256 · 17f'],['long_clip','512×288 · 65f'],['higher_resolution','768×448 · 33f']],workload,'Trial workload');
    const f=el('input');f.type='checkbox';f.checked=prefetch;f.setAttribute('aria-label','Trial prefetch');
    const a=el('input');a.type='checkbox';a.checked=extendedFA;a.setAttribute('aria-label','Trial extended Flash Attention');
    const v=el('input');v.type='checkbox';v.checked=directVAE;v.setAttribute('aria-label','Trial direct VAE convolution');
    const remove=el('button','Remove','text-btn');remove.type='button';remove.onclick=()=>{row.remove();render();};
    for(const node of [p,b,d,enc,work,f,a,v,remove]){const cell=el('td');cell.append(node);row.append(cell);}
    row.controls={p,b,d,enc,work,f,a,v,remove};cases.append(row);
    for(const node of [p,b,d,enc,work,f,a,v])node.addEventListener('change',render);
    render();
  }
  function payload(){
    return [...cases.children].map((row,i)=>{
      const {p,b,d,enc,work,f,a,v}=row.controls,mode=d.value;
      return {label:'Trial '+(i+1),profile:p.value,budget_gib:Number(b.value),prefetch:f.checked,extended_flash_attention:a.checked,vae_direct_convolution:v.checked,text_encoder:enc.value,workload:work.value,
        spatial_tiling:mode==='safe'||mode.startsWith('tile'),temporal_tiling:mode!=='full',
        tile_size:mode==='tile384'?384:mode==='tile512'?512:256,tile_overlap:.5};
    });
  }
  function fillSources(){
    const source=$('lab-source'),old=source.value,available=state.jobs.filter(j=>j.status==='completed'&&j.request.seed>=0);
    const signature=available.map(j=>j.id).join(',');
    if(source.dataset.signature!==signature){source.dataset.signature=signature;source.replaceChildren(option('','Choose a completed generation'));for(const j of available)source.append(option(j.id,j.request.prompt.slice(0,80)+' · '+j.request.width+'×'+j.request.height+' · seed '+j.request.seed));source.value=available.some(j=>j.id===old)?old:'';}
    const j=state.jobs.find(j=>j.id===source.value);
    set('lab-source-info',j?j.request.video_frames+' frames · '+j.request.fps+' fps · fixed seed '+j.request.seed+' · original starting image retained if present':'Select a completed generation with a fixed seed.');
  }
  function results(){
    const history=$('lab-history'),signature=data.suites.map(s=>s.id).join(',');
    if(history.dataset.signature!==signature){history.dataset.signature=signature;history.replaceChildren(option('','Choose a suite'));for(const s of data.suites)history.append(option(s.id,new Date(s.created).toLocaleString()));}
    if(!data.suites.some(s=>s.id===selectedSuite))selectedSuite=data.suites[0]?.id||'';
    history.value=selectedSuite;
    const suite=data.suites.find(s=>s.id===selectedSuite);const tbody=$('lab-results');tbody.replaceChildren();
    if(!suite){set('lab-status','No suites yet.');set('lab-best','—');set('lab-speedup','—');set('lab-done','—');return;}
    set('lab-status',suite.status+(suite.error?' · '+suite.error:'')+' · cold runtime / shared OS cache');
    const runs=suite.cases.map(c=>({c,j:state.jobs.find(j=>j.id===c.job_id)}));
    const completed=runs.filter(({j})=>j?.status==='completed');
    const reference=state.jobs.find(j=>j.id===suite.source_job_id);
    const sameSize=j=>reference&&['width','height','video_frames','fps'].every(k=>j.request?.[k]===reference.request?.[k]);
    const measured=completed.filter(({j})=>sameSize(j)&&typeof timeOf(j)==='number');
    const best=measured.length?Math.min(...measured.map(({j})=>timeOf(j))):null;
    const baseline=timeOf(reference);
    set('lab-best',seconds(best));set('lab-speedup',best>0&&baseline>0?(baseline/best).toFixed(2)+'×':'—');
    set('lab-done',completed.length+' / '+runs.length);
    for(const {c,j} of runs){
      const row=el('tr');const cfg=c.config,ph=j?.performance?.phase_seconds||{},load=j?.performance?.tensor_loading?.diffusion?.operations;
      const decoder=cfg.spatial_tiling?'tile '+cfg.tile_size:cfg.temporal_tiling?'temporal':'full';
      const shape=j?.request?j.request.width+'×'+j.request.height+' · '+j.request.video_frames+'f':({fast_draft:'384×256 · 17f',long_clip:'512×288 · 65f',higher_resolution:'768×448 · 33f'}[cfg.workload]||'reference shape');
      const title=cfg.label+' · '+shape+' · '+(cfg.text_encoder||'bf16').toUpperCase()+' · '+cfg.budget_gib+' GiB · '+cfg.profile+' · '+decoder+(cfg.prefetch?' · prefetch':'')+(cfg.extended_flash_attention?' · auto FA':'')+(cfg.vae_direct_convolution?' · direct VAE':'');
      [title,c.status,seconds(ph.total),seconds(ph.text_encoding),seconds(ph.diffusion),seconds(ph.video_vae),j?.request&&ph.video_vae>0?(j.request.width*j.request.height*j.request.video_frames/1e6/ph.video_vae).toFixed(3):'—',load??'—',gib(j?.performance?.min_available_memory_bytes),j?.performance?.sample_mean_gpu_utilization_pct==null?'—':j.performance.sample_mean_gpu_utilization_pct.toFixed(1)+'%',gib(j?.performance?.swapout_bytes_delta)].forEach((value,i)=>row.append(el('td',value,[3,6,7,8,9,10].includes(i)?'extra-metric':undefined)));
      const actions=el('td');const links=el('div',null,'lab-links');
      if(j){const view=el('button','View','text-btn');view.onclick=()=>{selectJob(j.id);$('lab-dialog').close();};links.append(view,link('JSON',API+'/jobs/'+j.id+'/report'));if(['completed','failed','cancelled','lost'].includes(j.status))links.append(link('ZIP',API+'/jobs/'+j.id+'/export'));if(j.performance?.phase_seconds)links.append(link('Log',API+'/jobs/'+j.id+'/log'));}
      actions.append(links);row.append(actions);tbody.append(row);
    }
  }
  function render(){
    if(!$('lab-dialog').open)return;
    fillSources();results();
    const busy=data.busy||saving,metalPreset=['metal','kernels'].includes($('lab-preset').value);if(metalPreset)$('lab-force').checked=false;const force=$('lab-force').checked;
    for(const row of cases.children){const {p,b,d,enc,work,f,a,v,remove}=row.controls;if(force){p.value='low-memory';f.checked=false;}p.disabled=busy||force;f.disabled=busy||force;b.disabled=d.disabled=enc.disabled=work.disabled=a.disabled=v.disabled=remove.disabled=busy;}
    const rows=payload(),valid=rows.length&&rows.every(c=>Number.isInteger(c.budget_gib)&&c.budget_gib>=4&&c.budget_gib<=22);
    const ready=state.connected&&data.enabled&&state.runtime?.enabled&&!state.runtime?.owned&&state.runtime?.status!=='external'&&!active();
    $('lab-run').disabled=busy||!ready||!$('lab-source').value||!valid;
    $('lab-cancel').disabled=!data.busy||saving;
    $('lab-preset').disabled=busy;
    $('lab-add').disabled=busy||rows.length>=12;$('lab-source').disabled=busy;$('lab-force').disabled=busy||metalPreset;
    set('lab-ready',busy?'Suite owns the runtime.':!ready?'Stop runtime and finish/recover existing jobs first.':'Ready for sequential trials.');
  }
  $('open-lab').onclick=()=>{$('lab-dialog').showModal();fillSources();if(selected()?.status==='completed'&&selected().request.seed>=0)$('lab-source').value=selected().id;render();};
  $('close-lab').onclick=()=>$('lab-dialog').close();
  $('lab-source').onchange=render;$('lab-force').onchange=render;
  $('lab-history').onchange=()=>{selectedSuite=$('lab-history').value;results();};
  $('lab-metrics').onchange=()=>{document.querySelector('.lab-result-table').classList.toggle('show-metrics',$('lab-metrics').checked);};
  $('lab-add').onclick=()=>{ $('lab-preset').value='custom';addCase(12); };
  function preset(){const mode=$('lab-preset').value;if(mode==='custom'){$('lab-matrix').open=true;set('lab-preset-hint','Choose any combination. Change one parameter at a time for interpretable results.');return;}cases.replaceChildren();if(mode==='encoder'){addCase(20,'full','low-memory',false,false,false,'bf16');addCase(20,'full','low-memory',false,false,false,'q8_0');set('lab-preset-hint','Two matched cold runs, original vs locally converted Q8_0 encoder. Full decode; 20 GiB budget. Compare quality as well as time and memory.');}else if(mode==='frontier'){addCase(20,'full','low-memory',false,false,false,'q8_0','fast_draft');addCase(20,'full','low-memory',false,false,false,'q8_0','long_clip');addCase(20,'full','low-memory',false,false,false,'q8_0','higher_resolution');set('lab-preset-hint','Three substantially different workloads, smallest first. Requires Q8_0 and a text-to-video reference. Stops on first failure. Compare VAE MP/s and resource peaks, not raw speedup.');}else if(mode==='budget'){for(const b of [8,12,16,22])addCase(b);set('lab-preset-hint','Tests whether a larger workspace reduces repeated loading. Four sequential generations.');}else if(mode==='threshold'){for(const b of [18,20,22])addCase(b,'temporal','low-memory',false);set('lab-preset-hint','Find the smallest budget that avoids repeated diffusion loading with the same temporal-only decoder. Normal admission is preferred.');}else if(mode==='decoder'){addCase(8,'safe');addCase(8,'temporal');set('lab-preset-hint','Isolates decoder tiling at 8 GiB. Adjust both budgets together if needed.');}else if(mode==='metal'){addCase(22,'temporal','low-memory',false);addCase(22,'temporal','performance',false);set('lab-preset-hint','Same 22 GiB budget and temporal decoder; compare streaming with resident diffusion and VAE. Requires normal memory admission.');}else if(mode==='kernels'){addCase(22,'temporal','performance',false);addCase(22,'temporal','performance',false,false,true);addCase(22,'temporal','performance',false,true,false);set('lab-preset-hint','Three independent trials: baseline, direct VAE convolution, and extended Flash Attention. Each changes only one kernel option.');}else{addCase(8,'safe','low-memory',false);addCase(8,'safe','low-memory',true);set('lab-preset-hint','Tests whether prefetch improves speed at 8 GiB. Forced mode disables prefetch; do not combine them.');}render();}
  $('lab-preset').onchange=preset;
  $('lab-run').onclick=async()=>{if($('lab-run').disabled)return;if($('lab-force').checked&&!confirm('Bypass available-memory admission for all selected streaming trials? Save other work.'))return;saving=true;render();set('lab-error','');try{const suite=await api('/benchmarks',{source_job_id:$('lab-source').value,cases:payload(),force_low_memory:$('lab-force').checked});data={...data,busy:true,suites:[suite,...data.suites]};selectedSuite=suite.id;}catch(e){set('lab-error',e.message);}finally{saving=false;render();refresh();}};
  $('lab-cancel').onclick=async()=>{saving=true;render();try{await api('/benchmarks/cancel',{});}catch(e){set('lab-error',e.message);}finally{saving=false;render();refresh();}};
  preset();
  return {get busy(){return data.busy||saving;},update(value){data=value;if(data.busy){const active=data.suites.find(s=>activeStates.has(s.status));if(active)selectedSuite=active.id;}},render};
}
