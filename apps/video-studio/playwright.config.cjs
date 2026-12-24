const {defineConfig}=require('@playwright/test');
const path=require('node:path');
module.exports=defineConfig({
  testDir:path.join(__dirname,'e2e'),
  outputDir:path.resolve(__dirname,'../../test-results/video-studio'),
  workers:1,timeout:30000,
  use:{baseURL:'http://127.0.0.1:5185',browserName:'chromium',screenshot:'on'},
  webServer:{
    command:'node apps/video-studio/server.mjs',
    cwd:path.resolve(__dirname,'../..'),
    url:'http://127.0.0.1:5185/',
    reuseExistingServer:false,
    env:{KORGIS_VIDEO_UI_PORT:'5185',KORGIS_VIDEO_UI_EXTERNAL_BACKEND:'1'},
    timeout:10000,
  },
});
