const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { loadConfig, transcribe } = require('../../src/core.cjs');

const root = path.resolve(__dirname, '../..');

function readPcm(wav) {
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.toString('ascii', 8, 12), 'WAVE');
  let pcm, format;
  for (let offset = 12; offset + 8 <= wav.length;) {
    const kind = wav.toString('ascii', offset, offset + 4);
    const size = wav.readUInt32LE(offset + 4), start = offset + 8;
    assert(start + size <= wav.length, 'Incomplete WAV chunk');
    if (kind === 'fmt ') format = { encoding: wav.readUInt16LE(start), channels: wav.readUInt16LE(start + 2), rate: wav.readUInt32LE(start + 4), bits: wav.readUInt16LE(start + 14) };
    if (kind === 'data') pcm = wav.subarray(start, start + size);
    offset = start + size + size % 2;
  }
  assert.deepEqual(format, { encoding: 1, channels: 1, rate: 16000, bits: 16 });
  assert(pcm?.length > 0);
  return pcm;
}

(async () => {
  const provider = (await loadConfig(path.join(root, 'local-data/config.local.json'))).asr;
  const origin = new URL(provider.baseUrl).origin;
  const healthResponse = await fetch(`${origin}/health`, { signal: AbortSignal.timeout(10000) });
  assert.equal(healthResponse.status, 200);
  const health = await healthResponse.json();
  assert.equal(health.status, 'ready');
  assert.equal(health.model, provider.model);
  assert(health.hotword_count > 0);
  const unauthorizedBody = new FormData();
  unauthorizedBody.append('model', provider.model);
  unauthorizedBody.append('file', new Blob([await fs.readFile(path.join(root, 'tests/fixtures/question-1.wav'))], { type: 'audio/wav' }), 'test.wav');
  const unauthorized = await fetch(`${provider.baseUrl}/audio/transcriptions`, { method: 'POST', body: unauthorizedBody, signal: AbortSignal.timeout(10000) });
  assert.equal(unauthorized.status, 401);
  const results = [];
  for (const sample of [
    { file: 'question-1.wav', reference: '请解释 Python 中列表和元组的区别。', terms: ['Python'] },
    { file: 'technical-terms.wav', reference: '请解释 MySQL 的事务隔离级别，以及 Redis 的缓存击穿。', terms: ['MySQL', 'Redis'] },
  ]) {
    const pcm = readPcm(await fs.readFile(path.join(root, 'tests/fixtures', sample.file)));
    const start = performance.now();
    const text = await transcribe(provider, pcm, AbortSignal.timeout(90000));
    assert(text.trim(), 'ASR returned no text');
    results.push({ file: sample.file, source: 'synthetic speech, not a live microphone recording', reference: sample.reference, text, durationMs: Math.round(pcm.length / 32), elapsedMs: Math.round(performance.now() - start), termsRecognized: Object.fromEntries(sample.terms.map(term => [term, text.toLowerCase().includes(term.toLowerCase())])) });
  }
  const evidence = { testedAt: new Date().toISOString(), endpoint: provider.baseUrl, model: provider.model, health, unauthenticatedStatus: unauthorized.status, adapter: 'existing src/core.cjs transcribe()', results };
  await fs.mkdir(path.join(root, 'logs'), { recursive: true });
  await fs.writeFile(path.join(root, 'logs/qwen-asr-client-test.json'), `${JSON.stringify(evidence, null, 2)}\n`);
  console.log(JSON.stringify(evidence, null, 2));
})().catch(error => { console.error(error.message); process.exitCode = 1; });
