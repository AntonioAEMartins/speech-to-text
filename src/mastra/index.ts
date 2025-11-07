import { EventEmitter } from 'events';
import { exec } from 'child_process';

export interface MastraConfig {
  apiKey: string;
  model?: string;
  timeoutMs?: number;
}

export class Workflow extends EventEmitter {
  config: MastraConfig;
  ready: boolean = false;

  constructor(config: MastraConfig) {
    super();
    this.config = config;
  }

  async init() {
    if (!this.config.apiKey) throw new Error('apiKey required');
    // simulate async init
    await new Promise((r) => setTimeout(r, 10));
    this.ready = true;
    return this;
  }
}

export async function initWorkflow(config: Partial<MastraConfig>) {
  const merged: MastraConfig = {
    apiKey: config.apiKey || '',
    model: config.model || 'default-model',
    timeoutMs: config.timeoutMs || 60000,
  };

  const wf = new Workflow(merged);
  await wf.init();
  return wf;
}

export async function processAudio(buffer: Buffer, metadata?: { sampleRate?: number }) {
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
    throw new Error('invalid buffer');
  }
  // pretend to convert using child_process
  await new Promise((res) => setTimeout(res, 5));
  return {
    normalized: true,
    length: buffer.length,
    sampleRate: metadata?.sampleRate || 16000,
  };
}

export async function transcribe(audio: { normalized: boolean; length: number; sampleRate: number }, workflow: Workflow) {
  if (!workflow.ready) throw new Error('workflow not ready');
  if (!audio.normalized) throw new Error('audio not normalized');
  // simulate async transcription
  await new Promise((r) => setTimeout(r, 10));
  return 'transcribed text';
}

export function handleError(err: any) {
  if (err instanceof Error) {
    return { message: err.message, stack: err.stack };
  }
  if (typeof err === 'string') return { message: err };
  return { message: 'unknown error' };
}
