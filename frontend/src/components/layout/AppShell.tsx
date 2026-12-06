import React, { useState } from 'react';
import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  GitCompare,
  History,
  Info,
  LayoutDashboard,
  Menu,
  User,
  Video,
  X,
} from 'lucide-react';
import type { HealthResponse, PageId } from '@/types/api';
import { Badge, cn } from '@/components/ui/Primitives';

interface NavItem {
  id: PageId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analyze', label: 'Analyze Match', icon: Video },
  { id: 'comparison', label: 'Model Comparison', icon: GitCompare },
  { id: 'analytics', label: 'Training Analytics', icon: BarChart3 },
  { id: 'history', label: 'Prediction History', icon: History },
  { id: 'about', label: 'About Project', icon: Info },
];

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({
  activePage,
  onNavigate,
  health,
  healthLoading,
  children,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentNav = NAV_ITEMS.find((item) => item.id === activePage) ?? NAV_ITEMS[0];
  const isOnline = health?.status === 'ok';

  const handleSelect = (page: PageId) => {
    onNavigate(page);
    setMobileOpen(false);
  };

  const SidebarContent = ({ isMobile = false }: { isMobile?: boolean }) => (
    <div className="flex h-full flex-col justify-between border-r border-white/10 bg-[#0E131A]">
      <div>
        <div className="flex h-16 items-center justify-between border-b border-white/10 px-4">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400">
              <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8">
                <circle cx="12" cy="12" r="9.5" />
                <polygon points="12,7.2 15.8,10 14.3,14.4 9.7,14.4 8.2,10" fill="currentColor" fillOpacity="0.25" />
                <line x1="12" y1="2.5" x2="12" y2="7.2" />
                <line x1="21" y1="9" x2="15.8" y2="10" />
                <line x1="17.6" y1="19.6" x2="14.3" y2="14.4" />
                <line x1="6.4" y1="19.6" x2="9.7" y2="14.4" />
                <line x1="3" y1="9" x2="8.2" y2="10" />
              </svg>
            </div>
            {(!collapsed || isMobile) && (
              <span className="truncate font-semibold tracking-tight text-white">
                PITCHVISION <span className="text-emerald-400">AI</span>
              </span>
            )}
          </div>
          {isMobile ? (
            <button
              onClick={() => setMobileOpen(false)}
              className="rounded-lg p-1 text-slate-400 hover:bg-white/10 hover:text-white"
              aria-label="Close sidebar"
            >
              <X className="h-5 w-5" />
            </button>
          ) : (
            <button
              onClick={() => setCollapsed((c) => !c)}
              className="hidden lg:flex h-7 w-7 items-center justify-center rounded-lg text-slate-400 hover:bg-white/10 hover:text-white"
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
            </button>
          )}
        </div>

        <nav className="space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = item.id === activePage;
            return (
              <button
                key={item.id}
                onClick={() => handleSelect(item.id)}
                title={collapsed && !isMobile ? item.label : undefined}
                className={cn(
                  'flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                  active
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : 'text-slate-400 hover:bg-white/5 hover:text-slate-100'
                )}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-white/10 p-3">
        {!collapsed || isMobile ? (
          <div className="flex items-center gap-2 rounded-lg bg-white/5 px-3 py-2 text-xs text-slate-300">
            <span
              className={cn(
                'h-2 w-2 rounded-full',
                healthLoading ? 'bg-amber-400' : isOnline ? 'bg-emerald-400' : 'bg-rose-500'
              )}
            />
            <span>
              {healthLoading
                ? 'Connecting...'
                : isOnline
                ? `${health?.models_loaded ?? 0}/${health?.total_models ?? 4} Models Ready`
                : 'Backend Offline'}
            </span>
          </div>
        ) : (
          <div className="flex justify-center py-1">
            <span
              className={cn(
                'h-2.5 w-2.5 rounded-full',
                healthLoading ? 'bg-amber-400' : isOnline ? 'bg-emerald-400' : 'bg-rose-500'
              )}
            />
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#0B0F14] text-slate-100">
      <aside
        className={cn(
          'hidden lg:block shrink-0 sticky top-0 h-screen transition-all duration-200',
          collapsed ? 'w-16' : 'w-60'
        )}
      >
        <SidebarContent />
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 h-full w-64">
            <SidebarContent isMobile />
          </div>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-white/10 bg-[#0B0F14]/95 px-4 sm:px-6 backdrop-blur">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden rounded-lg p-2 text-slate-300 hover:bg-white/10"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <h1 className="text-base sm:text-lg font-semibold text-white">{currentNav.label}</h1>
          </div>

          <div className="flex items-center gap-3">
            <Badge variant={healthLoading ? 'muted' : isOnline ? 'green' : 'red'}>
              {healthLoading ? 'Checking...' : isOnline ? 'Connected' : 'Offline'}
            </Badge>
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-white/10 text-slate-300" title="User Profile">
              <User className="h-4 w-4" />
            </div>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-6xl">{children}</div>
        </main>
      </div>
    </div>
  );
};
