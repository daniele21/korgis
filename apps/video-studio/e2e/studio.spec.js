const {test,expect}=require('@playwright/test');

async function mockApi(page,reference=false){
  const calls=[];
  let runtime={enabled:true,owned:false,status:'stopped',platform_supported:true};
  let jobs=reference?[{id:'a'.repeat(32),status:'completed',created:Date.now(),request:{prompt:'fixed benchmark reference',width:512,height:288,video_frames:33,fps:24,seed:42},performance:{phase_seconds:{total:973.22,diffusion:411.27,video_vae:526.74}}}]:[];
  let suites=[];
  await page.route('**/api/v1/**',async route=>{
    const url=new URL(route.request().url()),p=url.pathname,m=route.request().method();
    let data;
    if(p.endsWith('/runtime/start')){
      const payload=route.request().postDataJSON();calls.push(payload);
      runtime={...runtime,owned:true,status:'listening',startup_plan:{profile:payload.profile,backend_budget_gib:payload.force_low_memory?(payload.budget_gib??8):22,force_low_memory:!!payload.force_low_memory,prefetch:payload.prefetch,extended_flash_attention:!!payload.extended_flash_attention,vae_direct_convolution:!!payload.vae_direct_convolution,text_encoder:payload.text_encoder||'bf16',placement:{diffusion:'auto',te:'auto',vae:'auto'}}};data=runtime;
    }else if(p.endsWith('/benchmarks')&&m==='POST'){
      const payload=route.request().postDataJSON();calls.push(payload);
      const suite={id:'b'.repeat(32),created:Date.now(),source_job_id:payload.source_job_id,status:'pending',cases:payload.cases.map(config=>({config,status:'pending',job_id:null}))};suites=[suite];data=suite;
    }else if(p.endsWith('/benchmarks/cancel')){suites[0].status='cancelled';data=suites[0];}
    else if(p.endsWith('/benchmarks'))data={suites,busy:suites.some(s=>s.status==='pending'),enabled:true};
    else if(p.endsWith('/runtime/stop')){runtime={...runtime,owned:false,status:'stopped',startup_plan:null};data=runtime;}
    else if(p.endsWith('/runtime'))data=runtime;
    else if(p.endsWith('/capabilities'))data={ready:runtime.owned,preview_modes:['none','proj']};
    else if(p.endsWith('/jobs')&&m==='POST'){
      const request=route.request().postDataJSON();calls.push(request);
      const job={id:'a'.repeat(32),status:'queued',request,created:Date.now(),startup_plan:runtime.startup_plan};
      jobs=[job];data=job;
    }else if(p.endsWith('/jobs'))data={jobs};
    else if(p.endsWith('/resources'))data={observation:{system:{available_memory_bytes:{value:22*2**30,source:'estimated'},total_memory_bytes:{value:32*2**30},thermal_pressure:{value:null}}}};
    else if(p.endsWith('/memory-plan'))data={backend_budget_gib:22,placement:{diffusion:'auto',te:'auto',vae:'auto'},warnings:[]};
    else if(p.endsWith('/runtime/logs'))data={text:'Native runtime fixture'};
    else {await route.fulfill({status:404,json:{detail:'Not mocked'}});return;}
    await route.fulfill({json:data});
  });
  return calls;
}

test('desktop workflow preserves exact baseline and sends selected decoder',async({page})=>{
  const calls=await mockApi(page);
  await page.setViewportSize({width:1440,height:1000});
  await page.goto('/');
  await expect(page.getByRole('heading',{name:'Create a video',exact:true})).toBeVisible();
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeEnabled();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.getByText('Advanced memory controls',{exact:true}).click();
  await page.getByRole('button',{name:'Calculate plan'}).click();
  await expect(page.locator('#plan-result')).toContainText('22 GiB');
  await page.getByRole('button',{name:'Done'}).click();
  await page.getByRole('button',{name:'Start runtime'}).click();
  await expect(page.locator('#connection-label')).toHaveText('Runtime connected');
  await page.getByLabel('Prompt').fill('A cat in a Japanese garden');
  await expect(page.getByLabel('Decoder profile')).not.toBeVisible();
  await page.getByText('Advanced generation settings',{exact:true}).click();
  await page.getByLabel('Decoder profile').selectOption('temporal');
  await expect(page.locator('#output-summary')).toHaveText('512 × 320 · 33 frames');
  await page.getByRole('button',{name:'Generate video'}).click();
  await expect(page.locator('#job-status')).toHaveText('Queued');
  await expect(page.getByRole('button',{name:'Stop',exact:true})).toBeDisabled();
  expect(calls.at(-1)).toMatchObject({width:512,height:320,video_frames:33,fps:24,seed:42,spatial_tiling:false,temporal_tiling:true});
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByText('System resources & diagnostics',{exact:true}).click();
  await page.getByRole('button',{name:'View logs'}).click();
  await expect(page.locator('#logs')).toHaveText('Native runtime fixture');
});

test('responsive layout and theme remain usable',async({page})=>{
  await mockApi(page);await page.setViewportSize({width:390,height:844});await page.goto('/');
  await expect(page.getByRole('heading',{name:'Create a video',exact:true})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.getByRole('button',{name:'Switch to light theme'}).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme','light');
  await page.getByRole('radio',{name:'Image to video'}).check();
  await expect(page.locator('#image-section')).toBeVisible();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).not.toBeVisible();
});


test('forced low-memory startup requires explicit confirmation',async({page})=>{
  const calls=await mockApi(page);
  await page.goto('/');
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await expect(page.getByRole('button',{name:'Start anyway'})).not.toBeVisible();
  await page.getByText('Start despite low memory',{exact:true}).click();
  const force=page.getByRole('button',{name:'Start anyway'});
  await expect(force).toBeEnabled();
  page.once('dialog',d=>d.dismiss());
  await force.click();
  expect(calls).toHaveLength(0);
  page.once('dialog',d=>d.accept());
  await force.click();
  await expect(page.locator('#runtime-summary')).toContainText('Forced streaming');
  expect(calls.at(-1)).toMatchObject({profile:'low-memory',budget_gib:null,prefetch:false,force_low_memory:true});
});


test('forced startup honors an explicit workspace budget',async({page})=>{
  const calls=await mockApi(page);await page.goto('/');
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByText('Advanced memory controls',{exact:true}).click();
  await page.getByLabel('Backend budget (GiB)').fill('12');
  await page.getByRole('button',{name:'Done'}).click();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByText('Start despite low memory',{exact:true}).click();
  page.once('dialog',d=>d.accept());
  await page.getByRole('button',{name:'Start anyway'}).click();
  await expect(page.locator('#runtime-summary')).toContainText('12 GiB');
  expect(calls.at(-1)).toMatchObject({budget_gib:12,force_low_memory:true});
});


test('Performance Lab submits a fixed reference and sequential matrix',async({page})=>{
  const calls=await mockApi(page,true);
  await page.goto('/');
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeEnabled();
  await page.getByRole('button',{name:'Performance Lab',exact:true}).click();
  await expect(page.locator('#lab-source')).toHaveValue('a'.repeat(32));
  await expect(page.getByLabel('Trial budget').first()).not.toBeVisible();
  await page.getByText('Review or customize trials',{exact:true}).click();
  await expect(page.getByLabel('Trial budget')).toHaveCount(4);
  await page.getByRole('button',{name:'Run benchmark'}).click();
  await expect(page.locator('#lab-status')).toContainText('pending');
  expect(calls.at(-1)).toMatchObject({source_job_id:'a'.repeat(32),force_low_memory:false});
  expect(calls.at(-1).cases.map(c=>c.budget_gib)).toEqual([8,12,16,22]);
  await page.getByRole('button',{name:'Cancel suite'}).click();
  await expect(page.locator('#lab-status')).toContainText('cancelled');
});


test('Library is a separate workspace and filters historical prompts',async({page})=>{
  await mockApi(page,true);await page.goto('/');
  await expect(page.locator('#library')).not.toBeVisible();
  await page.getByRole('button',{name:/Library/}).click();
  await expect(page.getByRole('heading',{name:'Your video library'})).toBeVisible();
  await expect(page.locator('#composer')).not.toBeVisible();
  await expect(page.locator('.job-row')).toHaveCount(1);
  await page.getByLabel('Search generations').fill('no match');
  await expect(page.locator('.job-row')).toHaveCount(0);
  await page.getByRole('button',{name:'Create',exact:true}).click();
  await expect(page.locator('#composer')).toBeVisible();
  await expect(page.getByLabel('Decoder profile')).not.toBeVisible();
});


test('forced streaming preserves explicitly requested kernel settings',async({page})=>{
  const calls=await mockApi(page);
  await page.goto('/');
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeEnabled();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByText('Advanced memory controls',{exact:true}).click();
  await page.getByLabel('Backend budget (GiB)').fill('22');
  await page.getByText('Experimental Metal kernels',{exact:true}).click();
  await page.getByLabel('Direct VAE convolution',{exact:true}).check();
  await page.getByText('Start despite low memory',{exact:true}).click();
  let confirmation='';
  page.once('dialog',async dialog=>{confirmation=dialog.message();await dialog.accept();});
  await page.getByRole('button',{name:'Start anyway'}).click();
  await expect(page.locator('#runtime-summary')).toContainText('direct VAE requested');
  expect(confirmation).toContain('direct VAE convolution ON');
  expect(calls.at(-1)).toMatchObject({profile:'low-memory',budget_gib:22,prefetch:false,force_low_memory:true,extended_flash_attention:false,vae_direct_convolution:true});
});


test('disabled startup explains an external listener even in the forced-start dialog',async({page})=>{
  await mockApi(page);
  await page.route('**/api/v1/video-studio/runtime',route=>route.fulfill({json:{
    enabled:true,owned:false,status:'external',platform_supported:true,
  }}));
  await page.goto('/');
  await expect(page.locator('#startup-blocker')).toContainText('Another process is listening');
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeDisabled();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByText('Start despite low memory',{exact:true}).click();
  await expect(page.locator('#force-blocker')).toContainText('Another process is listening');
  await expect(page.getByRole('button',{name:'Start anyway'})).toBeDisabled();
});

test('quantized encoder selection survives forced startup',async({page})=>{
  const calls=await mockApi(page);
  await page.goto('/');
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeEnabled();
  await page.getByRole('button',{name:'Runtime settings'}).click();
  await page.getByLabel('Text encoder',{exact:true}).selectOption('q8_0');
  await page.getByText('Start despite low memory',{exact:true}).click();
  page.once('dialog',dialog=>dialog.accept());
  await page.getByRole('button',{name:'Start anyway'}).click();
  await expect(page.locator('#runtime-summary')).toContainText('encoder Q8_0');
  expect(calls.at(-1)).toMatchObject({text_encoder:'q8_0',force_low_memory:true});
});

test('frontier preset submits different workloads with a selected encoder',async({page})=>{
  const calls=await mockApi(page,true);
  await page.goto('/');
  await expect(page.getByRole('button',{name:'Start runtime'})).toBeEnabled();
  await page.getByRole('button',{name:'Performance Lab'}).click();
  await page.locator('#lab-preset').selectOption('frontier');
  await page.getByText('Review or customize trials',{exact:true}).click();
  await expect(page.getByLabel('Trial workload')).toHaveCount(3);
  await expect(page.getByRole('button',{name:'Run benchmark'})).toBeEnabled();
  await page.getByRole('button',{name:'Run benchmark'}).click();
  await expect(page.locator('#lab-status')).toContainText('pending');
  expect(calls.at(-1).cases.map(c=>[c.text_encoder,c.workload])).toEqual([
    ['q8_0','fast_draft'],['q8_0','long_clip'],['q8_0','higher_resolution'],
  ]);
});
