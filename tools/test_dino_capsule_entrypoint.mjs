import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const cli = fileURLToPath(new URL('./sf3d_cooperative_dino_capsule.mjs', import.meta.url));
const tmp = mkdtempSync(join(tmpdir(), 'sf3d-capsule-'));
try {
  const link = join(tmp, 'capsule.mjs');
  const image = join(tmp, 'absent.png');
  const report = join(tmp, 'report.json');
  symlinkSync(cli, link, 'file');
  for (const path of [cli, link]) {
    writeFileSync(report, JSON.stringify({ok:true, phase:'stale'}));
    const run = spawnSync(process.execPath, [path, '--image', image, '--report', report], {encoding:'utf8'});
    assert.ifError(run.error);
    assert.equal(run.status, 1, path + ' must reject missing input: ' + run.stderr);
    const result = JSON.parse(readFileSync(report, 'utf8'));
    assert.equal(result.ok, false);
    assert.equal(result.phase, 'source-verification');
    assert.equal(result.failure.message, 'input image missing: ' + image);
  }
} finally {
  rmSync(tmp, {recursive:true, force:true});
}
console.log('Direct and symlink capsule invocations both reject missing input and replace stale reports');
