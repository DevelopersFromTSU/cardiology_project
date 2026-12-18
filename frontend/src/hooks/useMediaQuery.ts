import { useSyncExternalStore } from 'react';

export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (cb) => {
      const mql = window.matchMedia(query);
      mql.addEventListener('change', cb);
      return () => mql.removeEventListener('change', cb);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

/** ≥ 1280 px — правая колонка встроена; меньше — drawer */
export const useIsWide = () => useMediaQuery('(min-width: 1280px)');
/** < 768 px — одноколоночный режим с табами */
export const useIsMobile = () => useMediaQuery('(max-width: 767px)');
