/**
 * DINO declares a fixed boundary over ViT blocks. Each chunk keeps the
 * tokenizer's dispatch order and buffer ping-pong. The other SF3D stages
 * share the same Kit runtime adapter with their own boundary manifests.
 */

import {
  SF3D_IMAGE_TO_MESH_ROUTE_ID,
  WEBGPU_INFERENCE_KIT_VERSION,
  createWebGpuInferenceRuntime,
  createWebGpuCooperativeExecution,
  defineWebGpuCooperativeBoundaryManifest,
} from '@kaminos/webgpu-inference-kit';

export const SF3D_ROUTE_ID = SF3D_IMAGE_TO_MESH_ROUTE_ID;
export const DINO_COOPERATIVE_MANIFEST_ID = 'sf3d.dino-encoder-cooperative-boundaries.v0';
export const DINO_BOUNDARY_ID = 'dino-vit-blocks';

/**
 * Declare the DINO encoder cooperative boundary manifest.
 *
 * One phase, one gpu-command boundary over the 24 ViT blocks. Fixed chunking
 * by default (chunkBlocks blocks per submitted duty). progressWeight equals the
 * block count so denominator-bearing progress reads as fraction-of-blocks; no
 * hidden cap — totalItems is exactly the declared block count.
 *
 * @param {number} numBlocks   total ViT blocks (24 for SF3D DINOv2-large)
 * @param {number} chunkBlocks blocks per submitted GPU duty (>=1)
 */
export function defineDinoEncoderManifest(numBlocks, chunkBlocks = 1) {
  if (!Number.isSafeInteger(numBlocks) || numBlocks <= 0) {
    throw new TypeError('numBlocks must be a positive safe integer');
  }
  if (!Number.isSafeInteger(chunkBlocks) || chunkBlocks <= 0) {
    throw new TypeError('chunkBlocks must be a positive safe integer');
  }
  return defineWebGpuCooperativeBoundaryManifest({
    manifestId: DINO_COOPERATIVE_MANIFEST_ID,
    routeId: SF3D_ROUTE_ID,
    phases: [
      {
        phaseId: 'dinov2-tokenizer',
        boundaries: [
          {
            boundaryId: DINO_BOUNDARY_ID,
            kind: 'gpu-command',
            unit: 'vit-block',
            totalItems: numBlocks,
            progressWeight: numBlocks,
            commandDutyKind: 'compute',
            chunking: { mode: 'fixed', chunkItems: chunkBlocks },
            yieldPolicy: 'after-duty',
            resources: {
              retain: ['dinov2.weights'],
              produce: ['dinov2.tokens'],
              release: [],
            },
          },
        ],
      },
    ],
    metadata: { source: 'sf3d-webgpu-cooperative-dino-uptake' },
  });
}

// Keep the synchronous entry used by the cooperative executor. The first
// invocation initializes one Kit runtime on the producer's existing device.
export function createSf3dCooperativeRuntime(device, hooks = {}) {
  const now = () => globalThis.performance?.now?.() ?? Date.now();
  const foregroundOpportunities = hooks.foregroundOpportunities ?? null;
  // A host must supply its live interlock. The Kit also accepts configuration,
  // which would create a separate interlock disconnected from the host.
  if (foregroundOpportunities != null) {
    for (const method of ['serviceAtBoundary', 'snapshot']) {
      if (typeof foregroundOpportunities[method] !== 'function') {
        throw new Error(`foregroundOpportunities must expose ${method}()`);
      }
    }
  }
  const queue = typeof hooks.onQueueFenceResolved !== 'function' ? device.queue : {
    submit(buffers) { device.queue.submit(buffers); },
    onSubmittedWorkDone() {
      const startedAtMs = now();
      const fence = device.queue.onSubmittedWorkDone();
      // Leave invalid fences visible to the executor's completion checks.
      if (typeof fence?.then !== 'function') return fence;
      return fence.then(async result => {
        const completedAtMs = now();
        await hooks.onQueueFenceResolved({
          startedAtMs, completedAtMs, queueWaitMs: completedAtMs - startedAtMs,
        });
        return result;
      });
    },
  };

  let pending, kit;
  function initialize(invocationId) {
    return pending ??= createWebGpuInferenceRuntime({
      routeId: SF3D_ROUTE_ID,
      runtimeLabel: invocationId,
      device, queue, foregroundOpportunities,
      adapterName: device.adapterInfo?.description || device.adapterInfo?.device || 'unknown',
      // The executor already fences each prefix (or the terminal prefix
      // alone in disabled mode). A yield must not drain bounded work.
      waitForSubmittedWorkDone: false,
      async sleep() {
        const startedAtMs = now();
        await macrotaskYield();
        const completedAtMs = now();
        await hooks.onBrowserYield?.({
          startedAtMs, completedAtMs, elapsedMs: completedAtMs - startedAtMs,
        });
      },
    });
  }

  return {
    routeId: SF3D_ROUTE_ID, queue, foregroundOpportunities,
    async runInvocation(options, fn) {
      kit ??= await initialize(options.invocationId);
      return kit.runInvocation(options, fn);
    },
    async prepareCommandDutyAtBoundary(descriptor, invocation) {
      kit ??= await initialize(invocation?.invocationId);
      return kit.prepareCommandDutyAtBoundary(descriptor, invocation);
    },
    settleCommandDuty(descriptor, settlement) {
      return kit.settleCommandDuty(descriptor, settlement);
    },
  };
}

/**
 * Yield to the browser macrotask queue so a foreground frame can run.
 * MessageChannel gives a true macrotask (unlike microtask await), which is
 * what lets the compositor paint between block duties.
 */
function macrotaskYield() {
  if (typeof MessageChannel === 'function') {
    return new Promise(resolve => {
      const channel = new MessageChannel();
      channel.port1.onmessage = () => {
        channel.port1.close();
        resolve();
      };
      channel.port2.postMessage(null);
    });
  }
  return new Promise(resolve => setTimeout(resolve, 0));
}

/**
 * Run the DINO encoder cooperatively.
 *
 * @param {object}   opts
 * @param {GPUDevice} opts.device
 * @param {object}   opts.tokenizer            SF3DImageTokenizer instance
 * @param {GPUBuffer} opts.imageBuf
 * @param {GPUBuffer} opts.cameraEmbedBuf
 * @param {object}   opts.weights              weights.imageTokenizer
 * @param {number}   opts.numBlocks            24 for SF3D
 * @param {number}  [opts.chunkBlocks=1]       blocks per submitted duty
 * @param {'cooperative'|'disabled'} [opts.schedulingMode='cooperative']
 * @param {(progress:object)=>void} [opts.onProgress]
 * @param {AbortSignal} [opts.signal]
 * @param {string}   [opts.invocationId]
 * @returns {Promise<{ result: object, report: object }>}
 *          result is the tokenizer.encode() output ({ tokensBuf, N, tokenH, tokenW });
 *          report is the kit cooperative execution report.
 */
export async function runCooperativeDino(opts) {
  const {
    device,
    tokenizer,
    imageBuf,
    cameraEmbedBuf,
    weights,
    numBlocks,
    chunkBlocks = 1,
    schedulingMode = 'cooperative',
    onProgress,
    signal,
    invocationId = `sf3d:dino:${schedulingMode}`,
  } = opts;
  if(opts.withChunkWeights!=null&&schedulingMode!=='cooperative')
    throw Error('phase weight residency requires cooperative queue-prefix fences');

  const manifest = defineDinoEncoderManifest(numBlocks, chunkBlocks);
  const runtime = createSf3dCooperativeRuntime(device, {
    foregroundOpportunities: opts.foregroundOpportunities ?? null,
  });
  const execution = createWebGpuCooperativeExecution({
    runtime,
    manifest,
    invocationId,
    schedulingMode,
    onProgress,
    signal,
  });

  let result = null;

  // Production run: create a real execution and drive the SHARED boundary
  // driver against the facade the execution hands to run(). The driver's
  // encode/submit produce real WebGPU command buffers on the real device queue.
  await execution.run(async cooperative => {
    result = await driveDinoCooperativeBoundary(cooperative, {
      numBlocks,
      chunkBlocks,
      encodeChunk: ({ blockStart, blockEnd, encodeInto }) => {
        const encoder = device.createCommandEncoder({
          label: `dino-blocks-${blockStart}-${blockEnd}`,
        });
        encodeInto(encoder);
        return encoder.finish();
      },
      // kit >=0.1.41: encode() returns the command buffer and the kit owns
      // queue.submit; no producer-side submit callback.
      encodeTokenizer: (driver) => tokenizer.encodeCooperative({
        imageBuf, cameraEmbedBuf, weights, numBlocks, chunkBlocks, driver,
        withChunkWeights:opts.withChunkWeights??null,
        retireIntermediateBuffers:opts.retireIntermediateBuffers===true,
      }),
    });
  });

  const report = Object.freeze({ ...execution.finish(), kitVersion: WEBGPU_INFERENCE_KIT_VERSION });
  return { result, report };
}

/**
 * SHARED cooperative-DINO boundary driver.
 *
 * Consumes the supplied cooperative facade DIRECTLY (the object passed to
 * `execution.run`'s callback — with `startBoundary`). It does NOT create a
 * nested cooperative execution: production and conformance both hand this driver
 * a facade whose runtime they own, so all declared work, cancellation, failure
 * injection, progress, and settlement stay inside that one facade's authority.
 *
 * The driver decides WHERE the command buffer is cut (per fixed chunk of blocks)
 * and delegates HOW a chunk is encoded/submitted to the caller via injected
 * `encodeChunk`/`submitChunk`. This is the only seam that differs between:
 *   - production: real GPUCommandEncoder + real device.queue.submit;
 *   - conformance: deterministic instrumented encode/submit tokens (no GPU).
 *
 * Block order, chunk boundaries, and the tokenizer's ping-pong are identical on
 * both paths, so the canonical orchestration trace (and its fingerprint) match.
 *
 * @param {object} cooperative                 facade from execution.run callback
 * @param {object} o
 * @param {number} o.numBlocks
 * @param {number} o.chunkBlocks
 * @param {(ctx:{blockStart:number,blockEnd:number,encodeInto:(enc:any)=>void})=>any} o.encodeChunk
 *        returns the "command buffer" (real GPUCommandBuffer or a deterministic token)
 * @param {(driver:Function)=>Promise<any>} o.encodeTokenizer
 *        invokes tokenizer.encodeCooperative with the per-chunk driver we build
 * @returns {Promise<any>} the tokenizer.encode() output ({ tokensBuf, N, tokenH, tokenW })
 */
export async function driveDinoCooperativeBoundary(cooperative, o) {
  const { encodeChunk, encodeTokenizer } = o;
  const gpu = cooperative.startBoundary(DINO_BOUNDARY_ID);

  // The tokenizer calls this once per fixed chunk of blocks, in order. We map
  // each chunk to exactly one cooperative range + gpu duty.
  const perChunkDriver = async (blockStart, blockEnd, encodeInto) => {
    const range = gpu.nextRange();
    if (!range) {
      throw new Error(`cooperative DINO boundary exhausted ranges before block ${blockStart}`);
    }
    await gpu.runGpuDuty(range, {
      encode() {
        return encodeChunk({ blockStart, blockEnd, encodeInto });
      },
    });
  };

  const result = await encodeTokenizer(perChunkDriver);

  // Boundary must be fully consumed for the facade to accept completion.
  if (gpu.nextRange() != null) {
    throw new Error('cooperative DINO boundary left ranges unconsumed');
  }
  return result;
}
