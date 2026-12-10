import { useState, type ReactNode } from 'react';
import { BookOpen, Clock, FileSearch, Menu, Settings, X } from 'lucide-react';
import type { AppPage } from '../../types/triage';

interface AppShellProps {
  currentPage: AppPage;
  onNavigate: (page: AppPage) => void;
  historyCount: number;
  devModeAvailable: boolean;
  devPanelOpen: boolean;
  onToggleDevPanel: () => void;
  children: ReactNode;
}

const NAV_ITEMS: { id: AppPage; label: string; icon: typeof FileSearch }[] = [
  { id: 'new-assessment', label: 'New Assessment', icon: FileSearch },
  { id: 'history', label: 'Assessment History', icon: Clock },
  { id: 'methodology', label: 'Methodology', icon: BookOpen },
  { id: 'settings', label: 'Settings / About', icon: Settings },
];

export function AppShell({
  currentPage,
  onNavigate,
  historyCount,
  devModeAvailable,
  devPanelOpen,
  onToggleDevPanel,
  children,
}: AppShellProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleNav = (page: AppPage) => {
    onNavigate(page);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen flex flex-col bg-canvas text-ink">
      {/* Navigation Header */}
      <header className="no-print sticky top-0 z-30 border-b border-border bg-surface">
        <div className="mx-auto max-w-[1380px] px-4 sm:px-6 lg:px-8">
          <div className="flex h-14 items-center justify-between gap-4">
            {/* Brand */}
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => handleNav('new-assessment')}
                className="flex items-baseline gap-2.5 text-left focus-visible:outline-accent"
              >
                <span className="font-serif text-lg font-medium tracking-tight text-ink">
                  OralTriage
                </span>
                <span className="hidden lg:inline-block border-l border-border pl-2.5 font-mono text-[11px] uppercase tracking-wider text-ink-muted whitespace-nowrap">
                  Research Workbench
                </span>
              </button>
            </div>

            {/* Desktop Navigation */}
            <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = currentPage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNav(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded px-2.5 lg:px-3 py-1.5 text-xs lg:text-sm font-medium transition-colors ${
                      active
                        ? 'bg-accent-soft text-accent'
                        : 'text-ink-secondary hover:bg-surface-subtle hover:text-ink'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{item.label}</span>
                    {item.id === 'history' && historyCount > 0 && (
                      <span className="ml-0.5 rounded bg-surface-subtle px-1.5 py-0.5 font-mono text-[11px] text-ink-secondary tabular-nums">
                        {historyCount}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>

            {/* Mobile Menu Button */}
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-expanded={mobileMenuOpen}
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              className="md:hidden inline-flex items-center justify-center rounded border border-border p-1.5 text-ink-secondary hover:bg-surface-subtle"
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>

          {/* Mobile Navigation Drawer */}
          {mobileMenuOpen && (
            <nav aria-label="Mobile" className="md:hidden border-t border-border py-2 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = currentPage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNav(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={`flex w-full items-center justify-between rounded px-3 py-2 text-sm font-medium ${
                      active
                        ? 'bg-accent-soft text-accent'
                        : 'text-ink-secondary hover:bg-surface-subtle hover:text-ink'
                    }`}
                  >
                    <span className="inline-flex items-center gap-2">
                      <Icon className="h-4 w-4" aria-hidden="true" />
                      {item.label}
                    </span>
                    {item.id === 'history' && historyCount > 0 && (
                      <span className="rounded bg-surface-subtle px-1.5 py-0.5 font-mono text-xs tabular-nums">
                        {historyCount}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          )}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 mx-auto w-full max-w-[1380px] px-4 py-6 sm:px-6 lg:px-8">
        {children}
      </main>

      {/* Compact Non-Diagnostic Footer */}
      <footer className="no-print border-t border-border bg-surface/70 py-3.5 text-xs text-ink-muted">
        <div className="mx-auto flex max-w-[1380px] flex-col gap-1.5 px-4 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>
            <strong className="font-medium text-ink-secondary">OralTriage Research Prototype</strong>{' '}
            — Not a medical device. Cannot diagnose or rule out oral cancer.
          </p>
          {devModeAvailable && (
            <button
              type="button"
              onClick={onToggleDevPanel}
              aria-expanded={devPanelOpen}
              className="self-start sm:self-auto font-mono text-[11px] text-ink-muted hover:text-accent underline-offset-2 hover:underline"
            >
              {devPanelOpen ? 'Hide dev fixtures' : 'Dev fixtures (Ctrl+Shift+D)'}
            </button>
          )}
        </div>
      </footer>
    </div>
  );
}
