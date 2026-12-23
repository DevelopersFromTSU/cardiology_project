import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { HttpError } from '@/api';

export type Box = [number, number, number, number];
export type Kind = 'text' | 'table' | 'figure';
export interface Reason { code: string; level: 'error' | 'warn' | 'info'; text: string }
export interface Review { status: 'ok' | 'bad'; author: string; at: string; comment?: string }
export interface Chunk {
  id: string; section: string; path: string; type: Kind; page: number; pageEnd: number; object: string | null; part: number | null; parts: number | null;
  hash: string; edited: boolean; needsReview: boolean; score: number; reasons: Reason[]; review: Review | null; text: string;
}
export interface PageChunk extends Chunk { boxes: Box[] }
export interface FullChunk extends Chunk { searchText: string; boxes: number[][]; original: string | null }
export interface PageItem { kind: 'heading' | 'table' | 'figure'; id: string; title: string; level?: number; boxes: Box[]; edited?: boolean; manual?: boolean }
export interface PageData { page: number; pages: number; size: [number, number]; skipped: boolean; items: PageItem[]; chunks: PageChunk[]; lost: { text: string; box: Box }[] }
export interface TreeNode {
  id: string; title: string; parent: string | null; level: number; kind: 'heading' | 'part'; children: string[]; chunks: string[]; objects: string[];
  pages: [number, number] | null; chars: number; summary: string | null; needsReview: number;
}
export interface Job {
  id: string; kind: string; title: string; author: string; ref: string | null; status: 'queued' | 'running' | 'done' | 'error' | 'stopped';
  created: number; started: number | null; finished: number | null; done: number; total: number; error: string | null; log?: string[];
}
export interface Book {
  id: string; title: string; ready: boolean; pdf: boolean; pages?: number; chunks?: number; needsReview?: number; reviewed?: number; edited?: number;
  tables?: number; figures?: number; nodes?: number; summaries?: number; orphans?: number; job?: Job | null;
}
export interface BookInfo extends Book { reasons: { code: string; level: string; example: string; count: number }[]; jobs: Job[] }
export interface Obj {
  id: string; type: 'table' | 'figure'; title: string | null; caption: string | null; pages: number[]; text: string | null; rows: string[][] | null; notes: string[] | null;
  edited: boolean; manual: boolean; stale: boolean; image: boolean; chunks: string[]; boxes: number[][]; version: string;
}
export interface HistoryItem { id: string; at: string; author: string; action: string; target: string; before: Entry | null; after: Entry | null; page?: number | null; comment?: string; kind?: string }
export interface Entry { text?: string; orig?: string; title?: string; rows?: string[][]; summary?: string; status?: string; comment?: string; deleted?: boolean; bbox?: Box }
export interface Saved { synced: boolean; warning?: string; chunk?: FullChunk | null; object?: Obj | null }
export interface Block { box: Box; cls: 'block' | 'ignore'; text?: string }
export interface Blocks { id: string | null; size: [number, number]; blocks: Block[]; readonly: boolean; inDataset?: boolean; from?: string; version?: string; name?: string; type?: string; split?: string }
export interface DsItem { id: string; name: string; type: string; split: 'train' | 'val'; source: string; boxes: number; w: number; h: number; changed: string | null }
export interface Model { tag: string; current: boolean; at: number; eval: { images: number; f1: number; types: { type: string; images: number; precision: number; recall: number; f1: number }[] } | null }
export interface Hit { key: string; id: string; book: string; bookTitle: string; path: string; page: number; type: Kind; object: string | null; part: number | null; parts: number | null; text: string; needsReview: boolean; score: number | null }
export interface Est { mean: number; low: number | null; high: number | null }
export type MetricName = 'recall5' | 'recall10' | 'ndcg10' | 'mrr' | 'covered';
export interface Run {
  id: string; at: string; questions: number; skipped: number; cases: number; drafts: boolean;
  variants: Record<string, Record<MetricName, Est> & { title: string; unjudged: number }>;
  diff: (Record<MetricName, Est> & { a: string; b: string })[]; worst: { id: string; query: string; ndcg10: number }[];
}
export interface Question { id: string; case: string; goal: string; query: string; pool: number; judged: number; suggested: number; disputed: number; relevant: number }
export interface PoolItem extends Hit { rel: 0 | 1 | 2 | null; llm: 0 | 1 | 2 | null; why: string | null; author: string | null; disputed: boolean }

const BASE = `${(import.meta.env.VITE_API_BASE ?? '/api').replace(/\/$/, '')}`;
export const url = (path: string) => `${BASE}/kb${path}`;

async function send<T>(address: string, init?: RequestInit): Promise<T> {
  const res = await fetch(address, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const d = ((await res.json()) as { detail?: unknown }).detail;
      if (typeof d === 'string') msg = d;
    } catch {
      /* ответ не JSON — остаётся код */
    }
    throw new HttpError(res.status, msg);
  }
  return (await res.json()) as T;
}
const body = (method: string, b: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });

export const get = <T>(path: string) => send<T>(url(path));
export const post = <T>(path: string, b: unknown = {}) => send<T>(url(path), body('POST', b));
export const put = <T>(path: string, b: unknown) => send<T>(url(path), body('PUT', b));
export const del = <T>(path: string) => send<T>(url(path), { method: 'DELETE' });
export const form = <T>(path: string, fields: Record<string, string | File>) => {
  const fd = new FormData();
  Object.entries(fields).forEach(([k, v]) => fd.append(k, v));
  return send<T>(url(path), { method: 'POST', body: fd });
};
export const goalsOf = (sessionId: string) => send<{ items: { case: string; goal: string; query: string }[] }>(`${BASE}/kb-goals`, body('POST', { sessionId }));

/** Имя правщика — хранится в браузере, уходит с каждой правкой */
export const useAuthor = create<{ author: string; setAuthor: (a: string) => void }>()(
  persist((set) => ({ author: '', setAuthor: (author) => set({ author }) }), { name: 'cardio-kb-author' }),
);
