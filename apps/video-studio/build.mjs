import {mkdir,copyFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const here=path.dirname(fileURLToPath(import.meta.url)),root=path.resolve(here,'../..'),out=path.join(root,'dist/video-studio');
await mkdir(path.join(out,'assets'),{recursive:true});
for(const file of ['index.html','studio.css','app.mjs','model.mjs','lab.mjs'])await copyFile(path.join(here,file),path.join(out,file));
for(const file of ['design-system.css','korgis-mark.png'])await copyFile(path.join(root,'src/local_llm_server/static',file),path.join(out,'assets',file));
console.log('Built Video Studio: '+out);
