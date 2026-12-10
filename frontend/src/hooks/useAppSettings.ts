import { useCallback, useEffect, useState } from 'react';
import type { AppSettings } from '../types/triage';

const SETTINGS_STORAGE_KEY = 'oral_triage_workbench_settings_v1';

const DEFAULT_SETTINGS: AppSettings = {
  requirePreRunAcknowledgement: true,
  persistDemoHistory: true,
};

function loadSettings(): AppSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      requirePreRunAcknowledgement:
        typeof parsed.requirePreRunAcknowledgement === 'boolean'
          ? parsed.requirePreRunAcknowledgement
          : DEFAULT_SETTINGS.requirePreRunAcknowledgement,
      persistDemoHistory:
        typeof parsed.persistDemoHistory === 'boolean'
          ? parsed.persistDemoHistory
          : DEFAULT_SETTINGS.persistDemoHistory,
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function useAppSettings() {
  const [settings, setSettings] = useState<AppSettings>(loadSettings);

  useEffect(() => {
    try {
      window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore storage quota errors
    }
  }, [settings]);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const resetSettings = useCallback(() => {
    setSettings(DEFAULT_SETTINGS);
  }, []);

  return { settings, updateSettings, resetSettings };
}
