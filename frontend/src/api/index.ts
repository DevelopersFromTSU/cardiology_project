import type { ApiClient } from './transport';
import { httpClient } from './http';

/** Мок включается флагом `--mode mock` (npm run dev:mock) или переменной VITE_USE_MOCKS=true */
export const USE_MOCKS =
  import.meta.env.MODE === 'mock' || import.meta.env.VITE_USE_MOCKS === 'true';

/**
 * Единая точка входа: компоненты импортируют только `api`.
 * Переключение мок ↔ реальный бэкенд — переменной VITE_USE_MOCKS.
 * Мок подгружается лениво, чтобы не попадать в прод-сборку.
 */
let mock: Promise<ApiClient> | null = null;
function getMock(): Promise<ApiClient> {
  mock ??= import('./mock/client').then((m) => m.mockClient);
  return mock;
}

type AsyncMethods = {
  [K in keyof ApiClient]: ApiClient[K] extends (...a: infer A) => Promise<infer R>
    ? (...a: A) => Promise<R>
    : never;
};

function proxy(): ApiClient {
  if (!USE_MOCKS) return httpClient;
  const handler: ProxyHandler<object> = {
    get(_t, prop: string) {
      if (prop === 'isMock') return true;
      return async (...args: unknown[]) => {
        const c = (await getMock()) as unknown as Record<string, (...a: unknown[]) => unknown>;
        return c[prop](...args);
      };
    },
  };
  return new Proxy({}, handler) as AsyncMethods & { isMock: boolean } as ApiClient;
}

export const api: ApiClient = proxy();
export * from './types';
export { HttpError } from './transport';
