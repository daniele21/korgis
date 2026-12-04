import http from 'node:http';
import {spawn} from 'node:child_process';
import {createReadStream,existsSync,statSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(here,'../..');
const port=Number(process.env.KORGIS_VIDEO_UI_PORT||5173);
const backendPort=Number(process.env.KORGIS_VIDEO_API_PORT||1235);
const nativePort=Number(process.env.KORGIS_VIDEO_NATIVE_PORT||8095);
const external=process.env.KORGIS_VIDEO_UI_EXTERNAL_BACKEND==='1';
if(![port,backendPort,nativePort].every(p=>Number.isInteger(p)&&p>0&&p<=65535)||new Set([port,backendPort,nativePort]).size!==3)throw Error('Choose distinct valid UI, API and native ports.');
const host='127.0.0.1';
const origin='http://'+host+':'+port;
const backendHost=host+':'+backendPort;
const dist=path.join(root,'dist','video-studio');
const built=process.env.KORGIS_VIDEO_UI_DIST==='1';
const assetRoot=built?dist:here;
const staticRoot=path.join(root,'src/local_llm_server/static');
const allowed=new Map([
  ['/','index.html'],['/video','index.html'],['/studio.css','studio.css'],['/app.mjs','app.mjs'],['/model.mjs','model.mjs'],['/lab.mjs','lab.mjs'],
]);
const assets=new Map([['/assets/design-system.css','design-system.css'],['/assets/korgis-mark.png','korgis-mark.png']]);
const types={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.png':'image/png'};
let child,closing=false,exitCode=0,shutdownTimer,hardTimer;
const posix=process.platform!=='win32';
const server=http.createServer((req,res)=>{
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Referrer-Policy','no-referrer');
  res.setHeader('Cache-Control','no-store');
  const send=(status,detail)=>{if(res.headersSent){res.destroy();return;}res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify({detail}));};
  if(req.headers.host!==host+':'+port&&req.headers.host!=='localhost:'+port)return send(403,'Loopback host required.');
  if(req.headers.origin&&req.headers.origin!==origin&&req.headers.origin!=='http://localhost:'+port)return send(403,'Cross-origin request rejected.');
  const url=new URL(req.url,origin);
  const pathname=url.pathname;
  const api=pathname==='/api/v1/resources'||/^\/api\/v1\/video-studio\/(?:capabilities|memory-plan|jobs(?:\/[a-f0-9]{32}(?:\/(?:cancel|content|report|log|export))?)?|benchmarks(?:\/cancel)?|runtime(?:\/(?:start|stop|stop-orphan|recover|logs))?)$/.test(pathname);
  if(api){
    const isPost=pathname.endsWith('/jobs')||pathname.endsWith('/benchmarks')||/\/(?:start|stop|stop-orphan|recover|cancel)$/.test(pathname);
    const isGet=!/\/(?:start|stop|stop-orphan|recover|cancel)$/.test(pathname);
    if(!(req.method==='POST'&&isPost||req.method==='GET'&&isGet||req.method==='HEAD'&&pathname.endsWith('/content')))return send(405,'Unsupported method.');
    const length=Number(req.headers['content-length']||0);
    if(length>13_000_000)return send(413,'Request too large.');
    const headers={'host':backendHost,'accept':req.headers.accept||'*/*'};
    if(req.headers['content-type'])headers['content-type']=req.headers['content-type'];
    if(req.headers['content-length'])headers['content-length']=req.headers['content-length'];
    if(req.headers.range)headers.range=req.headers.range;
    if(req.headers.origin)headers.origin='http://'+backendHost;
    const proxy=http.request({hostname:host,port:backendPort,path:pathname+url.search,method:req.method,headers,timeout:30000},up=>{
      const responseHeaders={};for(const key of ['content-type','content-length','content-range','accept-ranges','content-disposition'])if(up.headers[key]!=null)responseHeaders[key]=up.headers[key];
      res.writeHead(up.statusCode||502,responseHeaders);up.pipe(res);
    });
    proxy.on('timeout',()=>proxy.destroy(Error('Backend timeout')));
    proxy.on('error',()=>send(503,'Korgis backend unavailable. Check the npm terminal.'));
    let bytes=0;req.on('data',chunk=>{bytes+=chunk.length;if(bytes>13_000_000){proxy.destroy();req.destroy();}});req.pipe(proxy);return;
  }
  if(req.method!=='GET'&&req.method!=='HEAD')return send(405,'Unsupported method.');
  const file=allowed.has(pathname)?path.join(assetRoot,allowed.get(pathname)):assets.has(pathname)?path.join(built?path.join(dist,'assets'):staticRoot,assets.get(pathname)):null;
  if(!file||!existsSync(file)||!statSync(file).isFile())return send(404,'Not found.');
  res.setHeader('Content-Security-Policy',"default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; style-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'");
  res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream','Content-Length':statSync(file).size});
  if(req.method==='HEAD')res.end();else createReadStream(file).pipe(res);
});
// Each owned child has a private process group on POSIX. The Python process
// and its native runtime share that group; no externally started process joins it.
function signalOwned(proc,signal,group=false){
  if(!proc?.pid)return false;
  try{
    if(group&&posix)process.kill(-proc.pid,signal);
    else if(proc.exitCode===null&&proc.signalCode===null)proc.kill(signal);
    else return false;
    return true;
  }catch(e){if(e.code==='ESRCH')return false;throw e;}
}
function groupAlive(proc){
  if(!proc?.pid||!posix)return false;
  try{process.kill(-proc.pid,0);return true;}
  catch(e){if(e.code==='ESRCH')return false;throw e;}
}
function finish(){
  clearTimeout(shutdownTimer);clearTimeout(hardTimer);
  process.exit(exitCode);
}
function drainGroup(proc){
  if(!groupAlive(proc)){finish();return;}
  // Python may have exited unexpectedly before its finally block ran.
  signalOwned(proc,'SIGTERM',true);
  const started=Date.now();
  function check(){
    if(!groupAlive(proc)){finish();return;}
    if(Date.now()-started>=5000){
      signalOwned(proc,'SIGKILL',true);
      finish();return;
    }
    hardTimer=setTimeout(check,100);
  }
  check();
}
function stop(code=0){
  if(closing)return;
  closing=true;exitCode=code;
  server.close();server.closeAllConnections?.();
  const owned=child;
  if(!owned?.pid){finish();return;}
  if(owned.exitCode!==null||owned.signalCode!==null){drainGroup(owned);return;}
  // Signal the Python owner first, giving its normal cleanup time to finish.
  signalOwned(owned,'SIGTERM');
  shutdownTimer=setTimeout(()=>{
    console.error('Video Studio graceful shutdown timed out; terminating owned process group.');
    signalOwned(owned,'SIGTERM',true);
    hardTimer=setTimeout(()=>{signalOwned(owned,'SIGKILL',true);finish();},5000);
  },35000);
}
function track(proc,onSuccess){
  child=proc;
  proc.on('error',e=>{console.error('Could not launch backend:',e.message);stop(1);});
  proc.once(onSuccess?'close':'exit',(code,signal)=>{
    if(closing){clearTimeout(shutdownTimer);clearTimeout(hardTimer);drainGroup(proc);return;}
    if(code===0&&onSuccess){
      if(groupAlive(proc)){
        console.error('Environment preparation left an unexpected process group.');
        stop(1);return;
      }
      onSuccess();return;
    }
    console.error('Korgis backend exited:',code??signal);
    stop(code||1);
  });
}
server.on('error',e=>{console.error(e.message);stop(1);});
server.listen(port,host,()=>{
  console.log('\nKorgis Video Studio: '+origin+'\n');
  if(external){console.log('Using existing loopback backend at '+backendHost);return;}
  // uv prepares the project environment, then exits. Run its interpreter
  // directly instead of leaving a uv wrapper between Node and Python.
  const prepare=spawn('uv',['run','python','-c','import sys; print(sys.executable)'],{cwd:root,stdio:['ignore','pipe','inherit'],env:process.env,detached:posix});
  let interpreter='';
  prepare.stdout.setEncoding('utf8');
  prepare.stdout.on('data',chunk=>{interpreter+=chunk;});
  track(prepare,()=>{
    const executable=interpreter.trim();
    if(!path.isAbsolute(executable)||!existsSync(executable)){console.error('uv did not return a valid Python interpreter.');stop(1);return;}
    const backend=spawn(executable,['-m','local_llm_server.video_studio_server','--port',String(backendPort),'--native-port',String(nativePort)],{cwd:root,stdio:['ignore','inherit','inherit'],env:{...process.env,KORGIS_VIDEO_UI_PORT:String(port)},detached:posix});
    track(backend);
  });
});
process.on('SIGINT',()=>stop());
process.on('SIGTERM',()=>stop());
