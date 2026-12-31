#!/usr/bin/env node
// Exercise the installed Kit and SF3D's synchronous runtime entry with a
// recording device. Nothing here asserts GPU completion or presentation.
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createWebGpuCooperativeExecution,
  createWebGpuForegroundService,
} from '@kaminos/webgpu-inference-kit';
import {
  createSf3dCooperativeRuntime, defineDinoEncoderManifest, DINO_BOUNDARY_ID, SF3D_ROUTE_ID,
} from '../src/lib/cooperative_dino.js';

const invocationId = 'sf3d:dino:cooperative';

async function fixture(t, { routeId = SF3D_ROUTE_ID, fence = () => Promise.resolve() } = {}) {
  const events = [];
  const device = {
    queue: {
      submit(buffers) { events.push(['submit', ...buffers]); },
      onSubmittedWorkDone() { events.push(['fence']); return fence(); },
    },
  };
  const foreground = createWebGpuForegroundService({ routeId, device });
  const run = await foreground.beginRun('image-to-mesh');
  t.after(async () => { await run.finish(); await foreground.dispose(); });
  const hooks = {
    foregroundOpportunities: run.foregroundOpportunities,
    onQueueFenceResolved({ startedAtMs, completedAtMs, queueWaitMs }) {
      assert.equal(queueWaitMs, completedAtMs - startedAtMs);
      events.push(['retire']);
    },
    onBrowserYield({ startedAtMs, completedAtMs, elapsedMs }) {
      assert.equal(elapsedMs, completedAtMs - startedAtMs);
      events.push(['yield']);
    },
  };
  const runtime = createSf3dCooperativeRuntime(device, hooks);
  assert.equal(runtime.foregroundOpportunities, run.foregroundOpportunities);
  function execute(blocks, beforeDuty = () => {}) {
    const execution = createWebGpuCooperativeExecution({
      runtime, manifest: defineDinoEncoderManifest(blocks), invocationId,
    });
    return execution.run(async cooperative => {
      const gpu = cooperative.startBoundary(DINO_BOUNDARY_ID);
      for (let range; (range = gpu.nextRange());) {
        beforeDuty(range.itemStart);
        await gpu.runGpuDuty(range, {
          encode({ commandDuty }) {
            events.push(['encode', range.itemStart, commandDuty.metadata.foregroundOpportunityService?.status]);
            return range.itemStart;
          },
        });
      }
    }).then(() => execution.finish());
  }
  return { device, runtime, foreground, execute, events };
}

test('a frame requested after an idle duty runs before the next encode with that duty’s identity', async t => {
  const { foreground, execute, events, device } = await fixture(t);
  let request;
  const report = await execute(2, block => {
    if (block === 1) request = foreground.request({
      requestId: 'frame-1',
      run(context) {
        assert.equal(context.device, device);
        context.submit(['frame']);
      },
    });
  });
  const receipt = await request.completion;
  assert.equal(receipt.status, 'completed');
  assert.equal(receipt.boundary.invocationId, invocationId);
  assert.equal(receipt.boundary.position, 'before-encode');
  assert.equal(receipt.boundary.phase, 'dinov2-tokenizer');
  assert.equal(receipt.boundary.boundaryId, invocationId + ':foreground-boundary:2');
  assert.equal(receipt.boundary.dutyId, invocationId + ':command-duty:2');
  assert.deepEqual(events, [
    ['encode', 0, undefined], ['submit', 0], ['fence'], ['retire'], ['yield'],
    ['submit', 'frame'], ['encode', 1, 'serviced'], ['submit', 1], ['fence'], ['retire'], ['yield'],
  ]);
  assert.equal(report.observedPrefixFenceCount, 2);
  assert.equal(report.invocationScheduler.waitForSubmittedWorkDone, false, 'yield itself must not fence');
});

test('only an existing interlock may be injected, never configuration for a private one', () => {
  for (const [value, method] of [[{ runId: 'orphan' }, 'serviceAtBoundary'], [{ serviceAtBoundary() {} }, 'snapshot']]) {
    assert.throws(() => createSf3dCooperativeRuntime({ queue: {} }, {
      foregroundOpportunities: value,
    }), new RegExp(method));
  }
});

test('a different route cannot service a request or submit model work', async t => {
  const { execute, events, foreground } = await fixture(t, { routeId: 'another.model' });
  foreground.request({ requestId: 'other-frame', run() { events.push(['wrong-route']); } });
  await assert.rejects(execute(1), /foregroundOpportunities .*route mismatch/);
  assert.deepEqual(events, []);
});

test('a missing queue promise cannot retire scratch or be counted as completion', async t => {
  const { execute, events } = await fixture(t, { fence: () => undefined });
  await assert.rejects(execute(1), error => {
    assert.match(error.message, /onSubmittedWorkDone must return a Promise/);
    assert.equal(error.cooperativeExecutionReport.unfencedSubmittedGpuDutyCount, 1);
    return true;
  });
  assert.deepEqual(events.filter(([kind]) => kind !== 'fence'), [['encode', 0, undefined], ['submit', 0]]);
});

test('a failed foreground turn refuses the encode and exposes the original error', async t => {
  const { foreground, execute, events } = await fixture(t);
  const request = foreground.request({ requestId: 'frame-1', run() { throw Error('kiln encode threw'); } });
  await assert.rejects(execute(1), /kiln encode threw/);
  assert.equal((await request.completion).status, 'failed-before-submission');
  assert.deepEqual(events, []);
});

test('demand requires an invocation and preserves explicit duty identity and metadata', async t => {
  const { runtime, foreground } = await fixture(t);
  const descriptor = { phase: 'dinov2-tokenizer', dutyId: 'dino:block:3', metadata: { block: 3 } };
  const prepare = id => runtime.prepareCommandDutyAtBoundary(descriptor, { invocationId: id });
  assert.equal((await prepare(invocationId)).metadata.foregroundOpportunityService, undefined);
  assert.equal(runtime.foregroundOpportunities.snapshot().noDemandBoundaryCount, 0);
  const requests = ['a', 'b'].map(requestId => foreground.request({ requestId, run() {} }));
  await assert.rejects(prepare(''), /requires an active invocation identity/);
  const out = await prepare(invocationId);
  assert.equal(out.metadata.block, 3);
  assert.equal(out.metadata.foregroundOpportunityService.servicedRequestCount, 2);
  assert.equal(runtime.foregroundOpportunities.snapshot().serviceCount, 1);
  for (const request of requests) assert.equal((await request.completion).boundary.dutyId, descriptor.dutyId);
});

test('without an interlock, preparation preserves the duty and produces no service', async () => {
  const runtime = createSf3dCooperativeRuntime({ queue: {} });
  const descriptor = { phase: 'dinov2-tokenizer', dutyId: 'x', metadata: { token: 1 } };
  assert.deepEqual(await runtime.prepareCommandDutyAtBoundary(descriptor, { invocationId }), descriptor);
  assert.equal(runtime.foregroundOpportunities, null);
});
