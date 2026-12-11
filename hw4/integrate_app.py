"""Idempotently enable the HW4 API and model toggle without overwriting other changes.

Run from repository root: python -m hw4.integrate_app
Creates backups for modified files under hw4/backups/.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend/app.py"
PANEL = ROOT / "src/components/PredictionPanel.jsx"
BACKUP_DIR = ROOT / "hw4/backups"


def replace_once(text, old, new, label):
    if new in text:
        return text
    if text.count(old) != 1:
        raise RuntimeError(f"Cannot locate unique insertion point for {label}; no files changed")
    return text.replace(old, new, 1)


def prepare():
    backend = BACKEND.read_text(encoding="utf-8")
    frontend = PANEL.read_text(encoding="utf-8")
    backend_new = backend
    hook = "\n# HW4 is additive: keep the original HW2 /predict endpoint unchanged.\nfrom backend.hw4_api import router as hw4_router\napp.include_router(hw4_router)\n"
    if "app.include_router(hw4_router)" not in backend_new:
        backend_new += hook

    frontend_new = frontend
    frontend_new = replace_once(frontend_new,
        '  const [prediction, setPrediction] = useState(null);',
        '  const [prediction, setPrediction] = useState(null);\n  const [selectedModel, setSelectedModel] = useState("hw4");\n  const [hw4Comparison, setHw4Comparison] = useState(null);',
        'model choice state')
    frontend_new = replace_once(frontend_new,
        '    loadModelData();\n  }, []);',
        '    loadModelData();\n    fetch(`${API_BASE_URL}/hw4/comparison`)\n      .then((r) => (r.ok ? r.json() : null))\n      .then((rows) => setHw4Comparison(rows))\n      .catch(() => {});\n  }, []);',
        'comparison fetch')
    frontend_new = replace_once(frontend_new,
        '      const response = await fetch(`${API_BASE_URL}/predict`, {',
        '      const route = selectedModel === "hw4" ? "/predict-hw4" : "/predict";\n      const response = await fetch(`${API_BASE_URL}${route}`, {',
        'model selection request')
    frontend_new = replace_once(frontend_new,
        '          PyTorch MLP ready',
        '          {selectedModel === "hw4" ? "Anatomy-aware model" : "HW2 MLP"}',
        'model label')
    frontend_new = replace_once(frontend_new,
        '          <p className="console-label">01 / Select input profile</p>',
        '          <p className="console-label">01 / Select input profile</p>\n'
        '          <label className="profile-selector">\n'
        '            Prediction model\n'
        '            <select\n'
        '              value={selectedModel}\n'
        '              onChange={(event) => { setSelectedModel(event.target.value); setPrediction(null); setError(""); }}\n'
        '            >\n'
        '              <option value="hw4">HW4 — Anatomy-aware</option>\n'
        '              <option value="hw2">HW2 — Original MLP</option>\n'
        '            </select>\n'
        '          </label>',
        'model selector')
    frontend_new = replace_once(frontend_new,
        '      <div className="training-monitor">',
        '      {hw4Comparison && (\n'
        '        <div className="training-monitor">\n'
        '          <p className="console-label">04 / HW4 architecture comparison</p>\n'
        '          <h3>Three-seed evaluation (same held-out test split)</h3>\n'
        '          <div className="metric-cards">\n'
        '            {hw4Comparison.map((entry) => (\n'
        '              <div key={entry.architecture}>\n'
        '                <span>{entry.architecture.replaceAll("_", " ")}</span>\n'
        '                <strong>{formatPercent(entry.test_accuracy_mean)} accuracy</strong>\n'
        '                <small>Macro F1 {entry.test_macro_f1_mean.toFixed(3)} · MCI recall {formatPercent(entry.test_mci_recall_mean)}</small>\n'
        '              </div>\n'
        '            ))}\n'
        '          </div>\n'
        '          <p className="model-limitation">Test results are exploratory; anatomy did not outperform baseline on mean validation macro F1. Demonstration profiles are aggregate patterns, not actual held-out participants.</p>\n'
        '        </div>\n'
        '      )}\n'
        '      <div className="training-monitor">',
        'comparison summary panel')
    return backend, backend_new, frontend, frontend_new


def main():
    before_backend, after_backend, before_frontend, after_frontend = prepare()
    if before_backend == after_backend and before_frontend == after_frontend:
        print("HW4 integration already installed. No changes made.")
        return
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (BACKUP_DIR / f"app_{stamp}.py.bak").write_text(before_backend, encoding="utf-8")
    (BACKUP_DIR / f"PredictionPanel_{stamp}.jsx.bak").write_text(before_frontend, encoding="utf-8")
    BACKEND.write_text(after_backend, encoding="utf-8")
    PANEL.write_text(after_frontend, encoding="utf-8")
    print("HW4 model toggle added to backend and React prediction panel.")
    print(f"Backups: {BACKUP_DIR}")
    print("Vite and Uvicorn --reload should pick up changes automatically.")


if __name__ == "__main__":
    main()
