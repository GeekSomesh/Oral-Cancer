import { useCallback, useEffect, useState } from 'react';
import type { AssessmentRecord } from '../types/triage';

const HISTORY_STORAGE_KEY = 'oral_triage_demo_history_v1';

function loadStoredHistory(): AssessmentRecord[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as AssessmentRecord[]) : [];
  } catch {
    return [];
  }
}

/**
 * Manages session/local assessment records.
 * Explicitly NEVER stores uploaded photographs or image blobs in localStorage.
 */
export function useAssessmentHistory(persistToLocalStorage: boolean) {
  const [records, setRecords] = useState<AssessmentRecord[]>(() =>
    persistToLocalStorage ? loadStoredHistory() : []
  );

  useEffect(() => {
    try {
      if (persistToLocalStorage) {
        window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(records));
      } else {
        window.localStorage.removeItem(HISTORY_STORAGE_KEY);
      }
    } catch {
      // Ignore storage quota errors
    }
  }, [records, persistToLocalStorage]);

  const addRecord = useCallback((record: AssessmentRecord) => {
    setRecords((prev) => [record, ...prev]);
  }, []);

  const deleteRecord = useCallback((id: string) => {
    setRecords((prev) => prev.filter((r) => r.id !== id));
  }, []);

  const clearHistory = useCallback(() => {
    setRecords([]);
    try {
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Ignore
    }
  }, []);

  return { records, addRecord, deleteRecord, clearHistory };
}
