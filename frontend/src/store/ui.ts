import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';
import type { ChatMode, Role } from '@/api/types';

export type RightTab = 'draft' | 'sources' | 'metrics' | 'llm';
export type MobileTab = 'sessions' | 'chat' | 'panel';

interface UiState {
  role: Role;
  rightTab: RightTab;
  rightCollapsed: boolean;
  leftCollapsed: boolean;
  /** масштаб интерфейса стенда, % от 16 px (по умолчанию 112.5 = 18 px) */
  uiScale: number;
  drawerOpen: boolean;
  mobileTab: MobileTab;
  /** режим чата по сессиям */
  modeBySession: Record<string, ChatMode>;
  /** чанк, подсвеченный в «Источниках» (из «Открыть в источниках» или клика по строке) */
  selectedChunkId: string | null;
  lastSessionId: string | null;

  setRole: (r: Role) => void;
  setRightTab: (t: RightTab) => void;
  toggleRight: () => void;
  toggleLeft: () => void;
  setUiScale: (v: number) => void;
  setDrawerOpen: (v: boolean) => void;
  setMobileTab: (t: MobileTab) => void;
  setMode: (sessionId: string, m: ChatMode) => void;
  openChunk: (chunkId: string) => void;
  selectChunk: (chunkId: string | null) => void;
  setLastSession: (id: string | null) => void;
}

/** Шаги масштаба: % от 16 px. 112.5 % (18 px) — исходный размер стенда */
export const UI_SCALES = [75, 81.25, 87.5, 93.75, 100, 106.25, 112.5, 125, 137.5] as const;
export const UI_SCALE_DEFAULT = 112.5;
const clampScale = (v: number) => Math.min(UI_SCALES[UI_SCALES.length - 1], Math.max(UI_SCALES[0], v));

const safeStorage = createJSONStorage(() => {
  try {
    return localStorage;
  } catch {
    const mem = new Map<string, string>();
    return {
      getItem: (k: string) => mem.get(k) ?? null,
      setItem: (k: string, v: string) => void mem.set(k, v),
      removeItem: (k: string) => void mem.delete(k),
    };
  }
});

export const useUi = create<UiState>()(
  persist(
    (set) => ({
      role: 'doctor',
      rightTab: 'draft',
      rightCollapsed: false,
      leftCollapsed: false,
      uiScale: UI_SCALE_DEFAULT,
      drawerOpen: false,
      mobileTab: 'chat',
      modeBySession: {},
      selectedChunkId: null,
      lastSessionId: null,

      setRole: (role) => set({ role }),
      setRightTab: (rightTab) => set({ rightTab }),
      toggleRight: () => set((s) => ({ rightCollapsed: !s.rightCollapsed })),
      toggleLeft: () => set((s) => ({ leftCollapsed: !s.leftCollapsed })),
      setUiScale: (v) => set({ uiScale: clampScale(v) }),
      setDrawerOpen: (drawerOpen) => set({ drawerOpen }),
      setMobileTab: (mobileTab) => set({ mobileTab }),
      setMode: (sessionId, m) =>
        set((s) => ({
          modeBySession: { ...s.modeBySession, [sessionId]: m },
          // по умолчанию в режиме «Черновик» открыт таб «Черновик»
          rightTab: m === 'draft' ? 'draft' : s.rightTab === 'draft' ? 'sources' : s.rightTab,
        })),
      openChunk: (chunkId) =>
        set({
          selectedChunkId: chunkId,
          rightTab: 'sources',
          rightCollapsed: false,
          drawerOpen: true,
          mobileTab: 'panel',
        }),
      selectChunk: (selectedChunkId) => set({ selectedChunkId }),
      setLastSession: (lastSessionId) => set({ lastSessionId }),
    }),
    {
      name: 'cardio-pilot-ui',
      storage: safeStorage,
      partialize: (s) => ({
        role: s.role,
        rightCollapsed: s.rightCollapsed,
        leftCollapsed: s.leftCollapsed,
        uiScale: s.uiScale,
        lastSessionId: s.lastSessionId,
        modeBySession: s.modeBySession,
      }),
    },
  ),
);

export const useIsResearcher = () => useUi((s) => s.role === 'researcher');
