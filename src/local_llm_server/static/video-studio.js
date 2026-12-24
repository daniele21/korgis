(() => {
    'use strict';
    const API = '/api/v1/video-studio';
    const terminal = new Set(['completed', 'failed', 'cancelled', 'lost']);
    const state = {jobs:[], selected:null, ready:false, busy:false, image:null, polling:false, preview:false, runtime:null, runtimeBusy:false};
    let el;
    const q = id => el.querySelector('#vs-' + id);
    const text = (id, value) => { q(id).textContent = String(value ?? '—'); };
    const seconds = ms => ms == null ? '—' : Math.floor(Math.max(0,ms)/60000) + ':' + String(Math.floor(Math.max(0,ms)/1000)%60).padStart(2,'0');
    const status = job => job.cancel_requested && !terminal.has(job.status) ? 'Cancelling' : ({queued:'Queued',generating:'Generating',completed:'Completed',failed:'Failed',cancelled:'Cancelled',lost:'Result unavailable'}[job.status] || job.status);
    async function api(path, options) {
        const response = await fetch(API+path, options);
        const body = await response.json();
        if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body));
        return body;
    }
    const post = data => ({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const markup = '<div class="vs-header"><div><h2>Video Studio</h2><p class="vs-muted">Create, monitor and reproduce local video generations.</p></div><span class="vs-status" id="vs-engine" role="status">Checking runtime…</span></div><section class="vs-runtime-bar"><div><strong id="vs-runtime-title">Local video runtime</strong><p class="vs-muted" id="vs-runtime-detail">Checking ownership…</p></div><div class="vs-runtime-actions"><button type="button" class="vs-btn primary" id="vs-start-runtime" disabled>Start runtime</button><button type="button" class="vs-btn" id="vs-force-runtime" disabled>Start anyway</button><button type="button" class="vs-btn" id="vs-stop-runtime" disabled>Stop runtime</button><button type="button" class="vs-btn" id="vs-recover-runtime" hidden>Release interrupted jobs</button></div><div id="vs-runtime-error" class="vs-error" role="alert"></div></section>'+
    '<div class="vs-layout"><form class="vs-panel" id="vs-form"><h3>Create video</h3><div class="vs-muted">LTX-2.5 Distilled · Q4 GGUF · dedicated native runtime</div>'+
    '<label>Mode<select id="vs-mode"><option value="text">Text to video</option><option value="image">Image to video</option></select></label>'+
    '<label id="vs-image-wrap" hidden>Starting frame<input type="file" id="vs-image" accept="image/png,image/jpeg,image/webp"><span class="vs-help" id="vs-image-label"></span></label>'+
    '<label>Prompt<textarea id="vs-prompt" required maxlength="4000" placeholder="Describe the scene, camera motion and sound…"></textarea></label>'+
    '<div class="vs-grid"><label>Quality<select id="vs-quality"><option value="draft">Draft</option><option value="standard">Standard</option></select></label><label>Aspect ratio<select id="vs-ratio"><option>16:9</option><option>16:10</option><option>9:16</option><option>1:1</option></select></label></div>'+
    '<div class="vs-grid"><label>Duration<select id="vs-duration"><option value="1.4">~1.4 s</option><option value="2">~2 s</option><option value="3">~3 s</option><option value="5">~5 s</option></select></label><label>FPS<select id="vs-fps"><option>24</option><option>30</option></select></label></div>'+
    '<div class="vs-help" id="vs-effective" aria-live="polite"></div><details><summary>Advanced settings</summary><div class="vs-grid"><label>Seed<input id="vs-seed" type="number" min="-1" max="2147483647" value="42" required></label><button class="vs-btn" type="button" id="vs-random">Random seed</button></div><p class="vs-help">Distilled schedule · 8 steps · CFG 1 · synchronized audio when native build supports it.</p><label class="vs-check"><input id="vs-preview" type="checkbox" disabled>Native step previews (extra compute)</label><hr class="vs-divider"><strong>Video decoder</strong><label>Decode profile<select id="vs-decode"><option value="temporal">Temporal only — recommended trial</option><option value="safe" selected>Spatial + temporal — baseline</option><option value="full">Full decode — experimental</option><option value="custom">Custom</option></select></label><div id="vs-custom-tiling" hidden><label class="vs-check"><input id="vs-spatial" type="checkbox" checked>Spatial tiling</label><label class="vs-check"><input id="vs-temporal" type="checkbox" checked>Temporal tiling</label><div class="vs-grid"><label>Tile size<select id="vs-tile"><option>128</option><option selected>256</option><option>384</option><option>512</option><option>768</option></select></label><label>Overlap<select id="vs-overlap"><option value="0">0%</option><option value="0.25">25%</option><option value="0.5" selected>50%</option></select></label></div></div><p class="vs-help" id="vs-decode-note"></p></details>'+
    '<button class="vs-btn primary" type="submit" id="vs-generate" disabled>Generate video</button><div id="vs-form-error" class="vs-error" role="alert"></div><p class="vs-warning" id="vs-notice"></p></form>'+
    '<section class="vs-panel"><div class="vs-row"><h3>Preview</h3><span class="vs-status" id="vs-job-status">No selection</span></div><div class="vs-stage" id="vs-stage"><div class="vs-empty"><strong>Your video appears here</strong><span>Start a generation to see the result.</span></div></div>'+
    '<div class="vs-grid"><div class="vs-stat"><span class="vs-muted">Elapsed</span><strong id="vs-elapsed">—</strong></div><div class="vs-stat"><span class="vs-muted">Sampling</span><strong id="vs-step">—</strong></div></div><progress class="vs-progress" id="vs-progress" max="100" hidden aria-label="Sampling pass progress"></progress>'+
    '<div class="vs-muted" id="vs-phase" aria-live="polite"></div><div class="vs-error" id="vs-job-error" role="alert"></div><div class="vs-row"><button type="button" class="vs-btn" id="vs-cancel" disabled>Cancel job</button><button type="button" class="vs-btn" id="vs-reuse" disabled>Reuse settings</button><a class="vs-btn" id="vs-download" hidden download="generation.webm">Download</a></div>'+
    '<hr class="vs-divider"><div class="vs-row"><h3>Queue &amp; gallery</h3><span class="vs-muted" id="vs-count">0 jobs</span></div><div class="vs-job-list" id="vs-jobs"></div></section>'+
    '<aside class="vs-panel vs-monitor"><h3>Runtime monitor</h3><div class="vs-stat"><span class="vs-muted">System available memory</span><strong id="vs-memory">—</strong></div><div class="vs-stat"><span class="vs-muted">Thermal pressure</span><strong id="vs-thermal">—</strong></div><div class="vs-help" id="vs-resource-note">System metrics, not job-attributed.</div><hr class="vs-divider"><strong>Adaptive memory plan</strong><label>Next startup profile<select id="vs-profile"><option value="automatic">Automatic (native auto-fit)</option><option value="performance">Performance (Metal + SSD)</option><option value="low-memory">Low memory (SSD)</option></select></label><label>Backend budget (GiB)<input id="vs-budget" type="number" min="4" max="256" placeholder="Auto, up to 22"></label><label class="vs-check"><input id="vs-prefetch" type="checkbox" checked>Prefetch</label><button class="vs-btn" id="vs-plan" type="button">Calculate startup plan</button><div id="vs-placement" class="vs-help" aria-live="polite"></div><pre id="vs-command" class="vs-command" hidden></pre><button class="vs-btn" id="vs-copy-plan" type="button" disabled>Copy launch command</button><p class="vs-help">Select a profile, then Start runtime above. To change placement, stop the owned runtime first and start again. The plan is not a measurement of effective residency.</p><hr class="vs-divider"><strong>Diagnostics</strong><p class="vs-help">Native queue and job status are live. Fine-grained phase timing, SSD I/O and GPU usage are not instrumented yet. Native logs are available for the owned runtime.</p><details id="vs-log-wrap"><summary>Runtime logs</summary><button type="button" class="vs-btn" id="vs-refresh-logs">Refresh logs</button><pre class="vs-command vs-log" id="vs-logs">No log loaded.</pre></details></aside></div>';
    function settings() {
        const quality = q('quality').value, ratio = q('ratio').value;
        const sizes = quality === 'draft' ? {'16:9':[512,288],'16:10':[512,320],'9:16':[288,512],'1:1':[384,384]} : {'16:9':[768,448],'16:10':[768,480],'9:16':[448,768],'1:1':[576,576]};
        const [width,height] = sizes[ratio];
        const fps = Number(q('fps').value);
        const video_frames = Math.min(121, Math.floor((Number(q('duration').value)*fps-1)/8)*8+1);
        return {width,height,fps,video_frames};
    }
    function decoder() {
        const mode=q('decode').value;
        return {spatial_tiling:mode==='safe'||(mode==='custom'&&q('spatial').checked),
            temporal_tiling:mode!=='full'&&(mode!=='custom'||q('temporal').checked),
            tile_size:Number(q('tile').value),tile_overlap:Number(q('overlap').value)};
    }
    function syncDecoder() {
        q('custom-tiling').hidden=q('decode').value!=='custom';
        const d=decoder();
        text('decode-note',d.spatial_tiling?'Spatial tiles reduce peak memory but may repeat work.':'No spatial tiling requested; allocation fallback may still tile. Monitor memory.');
    }
    async function memoryPlan() {
        q('copy-plan').disabled=true;q('command').hidden=true;
        const params=new URLSearchParams({profile:q('profile').value,prefetch:String(q('prefetch').checked)});
        if(q('budget').value)params.set('budget_gib',q('budget').value);
        try{
            const plan=await api('/memory-plan?'+params);
            text('placement',Object.entries(plan.placement).map(([k,v])=>k+': '+v).join(' · ')+' · '+plan.backend_budget_gib+' GiB. '+plan.warnings.join(' '));
            const cmd='uv run python -m local_llm_server.video_runtime --profile '+plan.profile+(q('budget').value?' --budget-gib '+plan.backend_budget_gib:'')+(plan.prefetch?' --prefetch':' --no-prefetch');
            text('command',cmd);q('command').hidden=false;q('copy-plan').disabled=false;
        }catch(e){text('placement',e.message);}
    }
    function renderRuntime() {
        const r=state.runtime;
        const active=state.jobs.some(j=>!terminal.has(j.status));
        const owned=!!r?.owned, enabled=!!r?.enabled;
        text('runtime-title',owned?(state.ready?'Runtime ready':'Runtime starting'):r?.status==='external'?'External runtime':r?.status==='failed'?'Runtime failed':'Runtime stopped');
        const plan=r?.startup_plan;
        text('runtime-detail',plan?(plan.force_low_memory?'Forced low-memory startup · ':'')+plan.profile+' · '+plan.backend_budget_gib+' GiB · prefetch '+(plan.prefetch?'on':'off')+' · planned placement':r?.error||(!enabled?'Managed controls disabled. Enable KORGIS_VIDEO_STUDIO_MANAGED=1.':r?.status==='external'?'Stop the externally started server in its terminal before using managed mode.':'Choose your memory profile and start the runtime.'));
        q('start-runtime').disabled=!enabled||!r?.platform_supported||owned||r?.status==='external'||active||state.runtimeBusy||state.busy;
        q('force-runtime').disabled=q('start-runtime').disabled;
        q('stop-runtime').disabled=!owned||active||state.runtimeBusy||state.busy;
        q('recover-runtime').hidden=!enabled||owned||r?.status==='external'||!active;
        q('recover-runtime').disabled=state.runtimeBusy;
        q('log-wrap').hidden=!enabled;
        for(const id of ['profile','budget','prefetch'])q(id).disabled=owned||state.runtimeBusy;
    }
    async function runtimeAction(action, force=false) {
        if(state.runtimeBusy)return;
        state.runtimeBusy=true;renderRuntime();syncForm();text('runtime-error','');
        try {
            const payload=action==='start'?{profile:q('profile').value,budget_gib:q('budget').value?Number(q('budget').value):null,prefetch:q('prefetch').checked,force_low_memory:force}:{};
            const result=await api('/runtime/'+action,post(payload));
            if(action==='recover'){state.jobs=(await api('/jobs')).jobs;}else{state.runtime=result;}
            state.ready=false;
        }catch(e){text('runtime-error',e.message);}
        finally{state.runtimeBusy=false;renderRuntime();syncForm();refresh();}
    }
    async function refreshLogs() {
        try{text('logs',(await api('/runtime/logs')).text||'No runtime logs yet.');}
        catch(e){text('logs',e.message);}
    }
    function syncForm() {
        const s=settings(), fits=s.width*s.height*s.video_frames <= 512*320*121;
        const needsImage=q('mode').value === 'image';
        q('image-wrap').hidden=!needsImage;
        text('effective',s.width+' × '+s.height+' · '+s.video_frames+' frames · '+(s.video_frames/s.fps).toFixed(2)+' s'+(fits?'':' · Reduce duration or resolution'));
        q('generate').disabled=!state.ready||state.busy||state.runtimeBusy||(state.runtime?.enabled&&!state.runtime?.owned)||!fits||(needsImage&&!state.image);
    }
    function replaceJob(job) {
        const idx=state.jobs.findIndex(j=>j.id===job.id);
        if(idx<0) state.jobs.unshift(job); else state.jobs[idx]=job;
    }
    function render() {
        renderRuntime();
        const selected=state.jobs.find(j=>j.id===state.selected);
        text('count',state.jobs.filter(j=>!terminal.has(j.status)).length+' active · '+state.jobs.length+' total');
        const list=q('jobs'), fragment=document.createDocumentFragment();
        for(const job of state.jobs) {
            const button=document.createElement('button'); button.type='button';button.className='vs-job';
            button.setAttribute('aria-pressed',String(job.id===state.selected));
            const title=document.createElement('strong');title.textContent=job.request.prompt;
            const row=document.createElement('div');row.className='vs-row';
            const a=document.createElement('span');a.textContent=job.request.width+' × '+job.request.height+' · '+(job.request.video_frames/job.request.fps).toFixed(2)+'s';
            const b=document.createElement('span');b.textContent=status(job);row.append(a,b);
            button.append(title,row);button.addEventListener('click',()=>{state.selected=job.id;render();});fragment.append(button);
        }
        // Keep focused row usable during polling.
        const focused=document.activeElement, focusIndex=[...list.children].indexOf(focused);
        list.replaceChildren(fragment);
        if(focusIndex>=0)list.children[focusIndex]?.focus({preventScroll:true});
        q('cancel').disabled=!selected||terminal.has(selected.status)||selected.cancel_requested;
        q('reuse').disabled=!selected;
        q('download').hidden=selected?.status!=='completed';
        text('job-status',selected?status(selected):'No selection');
        text('elapsed',selected?.started?seconds((selected.completed||Date.now())-selected.started):'—');
        const pv=selected?.preview;
        text('step',pv?.total_steps?pv.step+'/'+pv.total_steps:'—');
        q('progress').hidden=!pv?.total_steps||selected?.status!=='generating';
        if(pv?.total_steps)q('progress').value=100*pv.step/pv.total_steps;
        text('phase',selected?.status==='queued'?'Waiting in native queue'+(selected.queue_position==null?'':' · position '+selected.queue_position):selected?.status==='generating'?'Native generation active. Sampling progress is not total completion.':selected?.result?selected.result.frame_count+' frames · '+selected.result.fps+' fps':'');
        text('job-error',selected?.error?(typeof selected.error==='string'?selected.error:selected.error.message||JSON.stringify(selected.error)):'');
        const stage=q('stage');
        if(selected?.status==='completed'){
            const url=API+'/jobs/'+selected.id+'/content';
            if(stage.dataset.video!==selected.id){const v=document.createElement('video');v.src=url;v.controls=true;v.playsInline=true;v.preload='metadata';stage.replaceChildren(v);stage.dataset.video=selected.id;}
            q('download').href=url;
        }else{
            const message=selected?status(selected):'Your video appears here';
            if(stage.dataset.video||stage.dataset.message!==message){const empty=document.createElement('div');empty.className='vs-empty';const strong=document.createElement('strong');strong.textContent=message;empty.append(strong);stage.replaceChildren(empty);delete stage.dataset.video;stage.dataset.message=message;}
        }
    }
    async function refresh() {
        if(state.polling||el.closest('[hidden]'))return;
        state.polling=true;
        try {
            state.runtime=await api('/runtime');
            if(state.runtime.studio_url && /^http:\/\/127\.0\.0\.1:\d+\/$/.test(state.runtime.studio_url) && window.location.pathname==='/video'){window.location.replace(state.runtime.studio_url);return;}
            const caps=await api('/capabilities');
            state.ready=caps.ready;
            q('engine').classList.toggle('ready',caps.ready);
            text('engine',caps.ready?'Native video ready':'Runtime unavailable');
            text('notice',caps.ready?'Runtime connected. Decoder settings apply per job.':caps.reason||'Start the runtime to generate video.');
            q('preview').disabled=!caps.preview_modes?.includes('proj');
            if(q('preview').disabled)q('preview').checked=false;
            const data=await api('/jobs');state.jobs=data.jobs;
            for(const job of state.jobs.filter(j=>!terminal.has(j.status))){
                try{replaceJob(await api('/jobs/'+job.id));}catch(e){text('notice',e.message+' — job state retained; retrying on refresh.');}
            }
            if(!state.selected&&state.jobs.length)state.selected=state.jobs[0].id;
            render();syncForm();
            if(q('log-wrap').open&&state.runtime?.enabled)await refreshLogs();
        }catch(e){state.ready=false;text('engine','Connection unavailable');text('notice',e.message);syncForm();}
        try {
            const response=await fetch('/api/v1/resources');
            if(response.ok){const data=await response.json();const sys=data.observation?.system||{};
                const mem=sys.available_memory_bytes?.value;const therm=sys.thermal_pressure?.value;
                text('memory',typeof mem==='number'?(mem/1073741824).toFixed(1)+' GiB':'—');
                text('thermal',therm??'—');
            }
        }catch{ /* Resource observation is optional. */ }
        finally{state.polling=false;}
    }
    function boot() {
        if(el)return;
        el=document.querySelector('[data-video-studio]');if(!el)return;
        el.innerHTML=markup;
        for(const id of ['mode','quality','ratio','duration','fps'])q(id).addEventListener('change',syncForm);
        q('random').addEventListener('click',()=>{q('seed').value=String(crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fffffff);});
        q('image').addEventListener('change',()=>{state.image=null;const file=q('image').files[0];if(!file){syncForm();return;}
            if(file.size>8_000_000||!['image/png','image/jpeg','image/webp'].includes(file.type)){text('form-error','Choose PNG, JPEG or WebP under 8 MB.');syncForm();return;}
            const reader=new FileReader();reader.onload=()=>{state.image=reader.result;text('image-label',file.name);text('form-error','');syncForm();};reader.onerror=()=>{text('form-error','Cannot read starting image.');syncForm();};reader.readAsDataURL(file);
        });
        q('form').addEventListener('submit',async e=>{e.preventDefault();if(state.busy||state.runtimeBusy||!state.ready||(state.runtime?.enabled&&!state.runtime?.owned))return;
            state.busy=true;syncForm();text('form-error','');
            try{const req={...settings(),...decoder(),prompt:q('prompt').value,seed:Number(q('seed').value),preview:q('preview').checked,init_image:q('mode').value==='image'?state.image:null};
                const job=await api('/jobs',post(req));replaceJob(job);state.selected=job.id;render();}
            catch(error){text('form-error',error.message);}finally{state.busy=false;syncForm();}
        });
        q('cancel').addEventListener('click',async()=>{if(!state.selected)return;q('cancel').disabled=true;try{replaceJob(await api('/jobs/'+state.selected+'/cancel',post({})));render();}catch(e){text('job-error',e.message);q('cancel').disabled=false;}});
        q('reuse').addEventListener('click',()=>{const j=state.jobs.find(x=>x.id===state.selected);if(!j)return;
            q('prompt').value=j.request.prompt;q('seed').value=j.request.seed;q('fps').value=j.request.fps;
            q('quality').value=Math.max(j.request.width,j.request.height)>512?'standard':'draft';
            q('ratio').value=j.request.width===j.request.height?'1:1':(j.request.width===512&&j.request.height===320)||(j.request.width===768&&j.request.height===480)?'16:10':j.request.width>j.request.height?'16:9':'9:16';
            const duration=j.request.video_frames/j.request.fps;
            q('duration').value=[...q('duration').options].reduce((a,b)=>Math.abs(Number(a.value)-duration)<Math.abs(Number(b.value)-duration)?a:b).value;
            q('decode').value='custom';
            q('spatial').checked=j.request.spatial_tiling??true;q('temporal').checked=j.request.temporal_tiling??true;
            q('tile').value=String(j.request.tile_size??256);q('overlap').value=String(j.request.tile_overlap??0.5);
            syncDecoder();
            q('mode').value=j.has_starting_image?'image':'text';state.image=null;q('image').value='';text('image-label','');syncForm();
            text('form-error',j.has_starting_image?'Select the original starting image again.':'');q('prompt').focus();
        });
        for(const id of ['decode','spatial','temporal','tile','overlap'])q(id).addEventListener('change',syncDecoder);
        for(const id of ['profile','budget','prefetch'])q(id).addEventListener('change',()=>{q('copy-plan').disabled=true;q('command').hidden=true;text('placement','Recalculate plan after changes.');});
        q('profile').addEventListener('change',()=>{q('prefetch').checked=q('profile').value!=='low-memory';});
        q('plan').addEventListener('click',memoryPlan);
        q('copy-plan').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(q('command').textContent);text('placement','Launch command copied. Stop the previous server before running.');}catch{ text('placement','Clipboard unavailable; select and copy the command above.');}});
        q('start-runtime').addEventListener('click',()=>runtimeAction('start'));
        q('force-runtime').addEventListener('click',()=>{if(window.confirm('Start despite low memory? Uses disk streaming, '+(q('budget').value||'up to 8')+' GiB backend budget and no prefetch. macOS may swap heavily, freeze or fail the generation. Save other work first.'))runtimeAction('start',true);});
        q('stop-runtime').addEventListener('click',()=>runtimeAction('stop'));
        q('recover-runtime').addEventListener('click',()=>{if(window.confirm('Mark unfinished jobs as lost? Completed saved videos are not affected.'))runtimeAction('recover');});
        q('refresh-logs').addEventListener('click',refreshLogs);
        q('log-wrap').addEventListener('toggle',()=>{if(q('log-wrap').open)refreshLogs();});
        syncDecoder();syncForm();refresh();setInterval(refresh,2000);
    }
    // Shell is loaded dynamically and may create the panel after this asset.
    const observer=new MutationObserver(()=>{boot();if(el)observer.disconnect();});
    observer.observe(document.documentElement,{childList:true,subtree:true});boot();if(el)observer.disconnect();
})();
