import { useEffect, useState } from 'react';
import { AppShell } from './components/layout/AppShell';
import { useAppSettings } from './hooks/useAppSettings';
import { useAssessmentHistory } from './hooks/useAssessmentHistory';
import { HistoryPage } from './pages/HistoryPage';
import { MethodologyPage } from './pages/MethodologyPage';
import { NewAssessmentPage } from './pages/NewAssessmentPage';
import { SettingsPage } from './pages/SettingsPage';
import type { AppPage, AssessmentRecord, MockScenarioId } from './types/triage';

function isDevModeAvailable(): boolean {
  if (import.meta.env.DEV) return true;
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search);
    return params.get('dev') === '1';
  }
  return false;
}

export function App() {
  const { settings, updateSettings, resetSettings } = useAppSettings();
  const { records, addRecord, deleteRecord, clearHistory } = useAssessmentHistory(
    settings.persistDemoHistory
  );

  const [currentPage, setCurrentPage] = useState<AppPage>('new-assessment');
  const [devPanelOpen, setDevPanelOpen] = useState(false);
  const [selectedScenario, setSelectedScenario] = useState<MockScenarioId>('amber_uncertain');

  // Active in-memory session state (photograph is never written to localStorage)
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [activeRecord, setActiveRecord] = useState<AssessmentRecord | null>(null);

  const devModeAvailable = isDevModeAvailable();

  useEffect(() => {
    if (!devModeAvailable) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        setCurrentPage('new-assessment');
        setDevPanelOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [devModeAvailable]);

  const handleAssessmentComplete = (record: AssessmentRecord) => {
    setActiveRecord(record);
    addRecord(record);
  };

  const handleOpenHistoryRecord = (record: AssessmentRecord) => {
    // Only keep in-memory file if reopening the exact currently loaded assessment
    if (activeRecord?.id !== record.id) {
      setSelectedFile(null);
    }
    setActiveRecord(record);
    setCurrentPage('new-assessment');
  };

  return (
    <AppShell
      currentPage={currentPage}
      onNavigate={setCurrentPage}
      historyCount={records.length}
      devModeAvailable={devModeAvailable}
      devPanelOpen={devPanelOpen}
      onToggleDevPanel={() => {
        setCurrentPage('new-assessment');
        setDevPanelOpen((v) => !v);
      }}
    >
      {currentPage === 'new-assessment' && (
        <NewAssessmentPage
          settings={settings}
          devModeAvailable={devModeAvailable}
          devPanelOpen={devPanelOpen}
          onCloseDevPanel={() => setDevPanelOpen(false)}
          selectedScenario={selectedScenario}
          onSelectScenario={setSelectedScenario}
          selectedFile={selectedFile}
          onSelectFile={setSelectedFile}
          activeRecord={activeRecord}
          onAssessmentComplete={handleAssessmentComplete}
          onClearActiveRecord={() => setActiveRecord(null)}
          onOpenMethodology={() => setCurrentPage('methodology')}
        />
      )}

      {currentPage === 'history' && (
        <HistoryPage
          records={records}
          persistEnabled={settings.persistDemoHistory}
          onOpenRecord={handleOpenHistoryRecord}
          onDeleteRecord={(id) => {
            if (activeRecord?.id === id) setActiveRecord(null);
            deleteRecord(id);
          }}
          onClearHistory={() => {
            setActiveRecord(null);
            clearHistory();
          }}
          onStartNewAssessment={() => {
            setSelectedFile(null);
            setActiveRecord(null);
            setCurrentPage('new-assessment');
          }}
        />
      )}

      {currentPage === 'methodology' && <MethodologyPage />}

      {currentPage === 'settings' && (
        <SettingsPage
          settings={settings}
          onUpdateSettings={updateSettings}
          onResetSettings={resetSettings}
          onOpenMethodology={() => setCurrentPage('methodology')}
        />
      )}
    </AppShell>
  );
}

export default App;
