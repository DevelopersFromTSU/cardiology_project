import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';
import type { ChatMode, Role } from '@/api/types';

export type RightTab = 'draft' | 'sources' | 'metrics';
export type MobileTab = 'sessions' | 'chat' | 'panel';

interface UiState {
  role: Role;
  rightTab: RightTab;
  rightCollapsed: boolean;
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
  setDrawerOpen: (v: boolean) => void;
  setMobileTab: (t: MobileTab) => void;
  setMode: (sessionId: string, m: ChatMode) => void;
  openChunk: (chunkId: string) => void;
  selectChunk: (chunkId: string | null) => void;
  setLastSession: (id: string | null) => void;
}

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
      drawerOpen: false,
      mobileTab: 'chat',
      modeBySession: {},
      selectedChunkId: null,
      lastSessionId: null,

      setRole: (role) => set({ role }),
      setRightTab: (rightTab) => set({ rightTab }),
      toggleRight: () => set((s) => ({ rightCollapsed: !s.rightCollapsed })),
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
        lastSessionId: s.lastSessionId,
        modeBySession: s.modeBySession,
      }),
    },
  ),
);

export const useIsResearcher = () => useUi((s) => s.role === 'researcher');
