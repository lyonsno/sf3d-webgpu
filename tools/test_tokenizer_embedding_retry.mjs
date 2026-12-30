// Exercise the ordinary pipeline up to the first consumer of the cached embedding.
import assert from 'node:assert/strict';
import {runInference} from '../src/lib/inference.js';

globalThis.GPUBufferUsage ??= {STORAGE:128, COPY_SRC:4, COPY_DST:8, UNIFORM:64};
globalThis.document = {createElement: () => ({getContext: () => ({
  drawImage() {}, getImageData: () => ({data: new Uint8ClampedArray(4 * 4 * 4).fill(255)}),
})})};

for (const failure of ['finish', 'submit']) {
  const weights = {backbone:{}, cameraEmbedder:{}, tokenizer:{embeddings:{size:3*1024*96*96*4}}};
  const attempts = [], accepted = [], consumed = [];
  const rejected = new Error(failure), observed = new Error('reached backbone');
  const device = {
    createBuffer: ({size}) => ({size, getMappedRange: () => new ArrayBuffer(size), unmap() {},
      destroy() { this.destroyed = true; }}),
    createBindGroup({entries}) {
      const [uniform,,output] = entries.map(e => e.resource.buffer);
      attempts.push({uniform,output});
      return output;
    },
    createCommandEncoder() {
      let buffer;
      return {
        beginComputePass: () => ({setPipeline() {}, setBindGroup(_,b) { buffer=b; },
          dispatchWorkgroups() {}, end() {}}),
        finish() {
          if (buffer && attempts.length === 1 && failure === 'finish') throw rejected;
          return buffer;
        },
      };
    },
    queue: {submit([buffer]) {
      if (!buffer) return;
      if (attempts.length === 1 && failure === 'submit') throw rejected;
      accepted.push(buffer);
    }},
  };
  const pipelines = {
    _rearrangePipeline:{getBindGroupLayout() {}},
    imageTokenizer:{_dispatchLinear() {}, encode: () => ({tokensBuf:{}, N:1297})},
    twoStream:{forward(_encoder, _input, _n, backbone) {
      consumed.push(backbone.tokenizer_embeddings_buf);
      throw observed;
    }},
  };
  const run = () => runInference(device, pipelines, weights, {width:4,height:4});
  await assert.rejects(run, e => e === rejected);
  assert.equal(weights.backbone._rearrangedEmbeddings, undefined, failure + ' must not publish an unwritten buffer');
  assert.equal(weights.backbone.tokenizer_embeddings_buf, undefined);
  assert.equal(attempts[0].output.destroyed, true);
  assert.equal(attempts[0].uniform.destroyed, true);
  await assert.rejects(run, e => e === observed);
  await assert.rejects(run, e => e === observed);
  assert.equal(attempts.length, 2);
  assert.equal(accepted.length, 1);
  assert.notEqual(accepted[0], attempts[0].output);
  assert.equal(accepted[0], attempts[1].output);
  assert.equal(consumed.length, 2);
  for (const buffer of consumed) assert.equal(buffer, accepted[0]);
}
console.log('Tokenizer retry submits fresh embeddings once and reuses only the submitted buffer');
