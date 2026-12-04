export const terminal = new Set(['completed','failed','cancelled','lost']);
export const frameCounts = Array.from({length:15},(_,i)=>9+8*i);
export const pixelFrameLimit = 512*320*121;
export function validateOutput(width,height,frames,fps){
  if(![width,height].every(x=>Number.isInteger(x)&&x>=256&&x<=768&&x%32===0))return 'Dimensions must be 256–768 and divisible by 32.';
  if(!frameCounts.includes(frames)||![24,30].includes(fps))return 'Choose a supported frame count and FPS.';
  if(width*height*frames>pixelFrameLimit)return 'Reduce resolution or frames to stay within the initial workload limit.';
  return '';
}
export function statusLabel(j){
  if(j.cancel_requested&&!terminal.has(j.status))return 'Cancelling';
  return ({queued:'Queued',generating:'Generating',completed:'Completed',failed:'Failed',cancelled:'Cancelled',lost:'Result unavailable'})[j.status]||j.status;
}
export function elapsed(ms){
  if(ms==null)return '—';
  const s=Math.floor(Math.max(0,ms)/1000);
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
}
export function decoderName(r){
  return r.spatial_tiling===false?(r.temporal_tiling===false?'Full decode':'Temporal only'):(r.temporal_tiling===false?'Spatial only':'Spatial + temporal');
}


export function explainRuntimeError(raw){
  const message=String(raw||'');
  if(!message)return '';
  if(/insufficient memory|available memory:|memory headroom|backend budget must be/i.test(message))
    return 'Not enough available memory for this startup plan. Free memory, lower the budget, or explicitly choose Start despite low memory.';
  if(/sd-server binary not found/i.test(message))
    return 'The native video engine was not found. Configure LOCAL_LLM_SD_SERVER_BIN in the terminal before starting Studio.';
  if(/external|address already in use|existing video runtime/i.test(message))
    return 'Another runtime owns the video port. Stop that process before starting a managed runtime.';
  if(/unfinished jobs|active jobs/i.test(message))
    return 'There are unfinished jobs. Wait for them to finish, cancel them, or recover interrupted jobs before restarting.';
  if(/exited|timeout|did not open/i.test(message))
    return 'The runtime stopped or did not become ready. Open diagnostics to inspect the native log.';
  if(/disconnected|unavailable|failed to fetch|check the npm terminal/i.test(message))
    return 'Studio cannot reach its backend. Check the npm terminal and confirm the server is running.';
  return 'The runtime could not complete this action. Review the technical details and runtime settings.';
}
