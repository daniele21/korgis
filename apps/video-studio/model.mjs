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
