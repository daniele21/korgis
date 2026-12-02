import test from 'node:test';
import assert from 'node:assert/strict';
import {frameCounts,validateOutput,statusLabel,elapsed,decoderName} from './model.mjs';
test('baseline is exact and frame constraints enforced',()=>{
  assert.equal(validateOutput(512,320,33,24),'');
  assert.equal(frameCounts[0],9);assert.equal(frameCounts.at(-1),121);
  assert.notEqual(validateOutput(512,320,32,24),'');
  assert.notEqual(validateOutput(768,768,121,24),'');
});
test('job statuses and times never imply invented progress',()=>{
  assert.equal(statusLabel({status:'generating',cancel_requested:true}),'Cancelling');
  assert.equal(elapsed(660670),'11:00');
  assert.equal(decoderName({spatial_tiling:false,temporal_tiling:true}),'Temporal only');
});
