import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp,writeFile,rm,chmod,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import net from 'node:net';
import {once} from 'node:events';
import {fileURLToPath} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn,timeout=12000){
  const end=Date.now()+timeout;
  do{if(await fn())return;await delay(80);}while(Date.now()<end);
  throw Error('Timed out waiting for lifecycle condition');
}
async function freePort(){
  const s=net.createServer();s.listen(0,'127.0.0.1');await once(s,'listening');
  const port=s.address().port;await new Promise(r=>s.close(r));return port;
}
function listening(port){
  return new Promise(resolve=>{
    const s=net.connect(port,'127.0.0.1');
    s.once('connect',()=>{s.destroy();resolve(true);});
    s.once('error',()=>resolve(false));
    s.setTimeout(300,()=>{s.destroy();resolve(false);});
  });
}
async function fixture(t){
  const dir=await mkdtemp(path.join(tmpdir(),'korgis-lifecycle-'));
  const uv=path.join(dir,'uv'),backend=path.join(dir,'backend'),pidfile=path.join(dir,'pid');
  const ports=new Set();while(ports.size<3)ports.add(await freePort());
  const [ui,api,native]=ports;
  await writeFile(uv,'#!/bin/sh\nprintf "%s\\n" "$KORGIS_TEST_BACKEND"\n');
  await writeFile(backend, '#!'+process.execPath+'\n'+
    "const {spawn}=require('node:child_process');const fs=require('node:fs');const net=require('node:net');\n"+
    "const args=process.argv;const port=Number(args[args.indexOf('--native-port')+1]);const api=Number(args[args.indexOf('--port')+1]);\n"+
    "const native=spawn(process.execPath,['-e',\"require('node:net').createServer(s=>s.end()).listen(\"+port+\",'127.0.0.1')\"],{stdio:'ignore'});\n"+
    "fs.writeFileSync(process.env.KORGIS_TEST_PIDFILE,String(process.pid));const server=net.createServer(s=>s.end()).listen(api,'127.0.0.1');\n"+
    "process.on('SIGTERM',()=>{native.once('exit',()=>{server.close(()=>process.exit(0));});native.kill('SIGTERM');});\n");
  await chmod(uv,0o700);await chmod(backend,0o700);
  const proc=spawn(process.execPath,[path.join(here,'server.mjs')],{
    env:{...process.env,PATH:dir+path.delimiter+process.env.PATH,KORGIS_TEST_BACKEND:backend,KORGIS_TEST_PIDFILE:pidfile,
      KORGIS_VIDEO_UI_PORT:String(ui),KORGIS_VIDEO_API_PORT:String(api),KORGIS_VIDEO_NATIVE_PORT:String(native),KORGIS_VIDEO_UI_EXTERNAL_BACKEND:'0'},
    stdio:['ignore','pipe','pipe'],
  });
  let logs='';proc.stdout.on('data',d=>logs+=d);proc.stderr.on('data',d=>logs+=d);
  let backendPid;
  t.after(async()=>{
    if(proc.exitCode===null&&proc.signalCode===null)proc.kill('SIGTERM');
    try{if(backendPid)process.kill(-backendPid,'SIGKILL');}catch(e){if(e.code!=='ESRCH')throw e;}
    await rm(dir,{recursive:true,force:true});
  });
  try{await until(async()=>await listening(ui)&&await listening(api)&&await listening(native));}
  catch(e){throw Error(e.message+'\n'+logs);}
  backendPid=Number(await readFile(pidfile,'utf8'));
  return {proc,backendPid,ui,api,native};
}
test('SIGINT closes npm launcher, backend and native listener',{skip:process.platform==='win32',timeout:25000},async t=>{
  const f=await fixture(t);const exited=once(f.proc,'exit');
  f.proc.kill('SIGINT');
  const [code]=await exited;assert.equal(code,0);
  await until(async()=>!(await listening(f.ui))&&!(await listening(f.api))&&!(await listening(f.native)));
});
test('unexpected backend exit drains its owned native process group',{skip:process.platform==='win32',timeout:25000},async t=>{
  const f=await fixture(t);const exited=once(f.proc,'exit');
  process.kill(f.backendPid,'SIGKILL');
  const [code]=await exited;assert.notEqual(code,0);
  await until(async()=>!(await listening(f.ui))&&!(await listening(f.api))&&!(await listening(f.native)));
});
