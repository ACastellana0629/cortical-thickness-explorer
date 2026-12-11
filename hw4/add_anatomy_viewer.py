"""Apply an additive, reversible HW4 anatomy group explorer to the existing UI.

Run from repo root: python -m hw4.add_anatomy_viewer
Never changes HW2/HW3 modeling files. Backs up changed React files.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'src/App.jsx'
CSS = ROOT / 'src/App.css'
GROUPS = ROOT / 'src/data/hw4_groups.json'
BACKUP = ROOT / 'hw4/backups'


def one(s: str, old: str, new: str, what: str) -> str:
    if new in s:
        return s
    if s.count(old) != 1:
        raise RuntimeError(f'Could not find a unique {what} insertion point in App.jsx; no files changed')
    return s.replace(old, new, 1)


def main():
    if not GROUPS.exists():
        raise RuntimeError('Missing src/data/hw4_groups.json; re-extract the HW4 visual ZIP.')
    groups = json.loads(GROUPS.read_text())
    sizes = {k: len(v) for k,v in groups.items()}
    if sizes != {'frontal':10,'temporal':9,'parietal':6,'occipital':4,'cingulate_insula':5}:
        raise RuntimeError(f'Anatomical group mapping not as expected: {sizes}')

    a0 = APP.read_text(encoding='utf-8')
    c0 = CSS.read_text(encoding='utf-8')
    a = a0
    a = one(a,
        'import "./App.css";',
        'import "./App.css";\nimport hw4Groups from "./data/hw4_groups.json";',
        'import groups')
    a = one(a,
        'const GROUP_LABELS = {',
        '''const ANATOMY_LABELS = {
  frontal: "Frontal",
  temporal: "Temporal",
  parietal: "Parietal",
  occipital: "Occipital",
  cingulate_insula: "Cingulate + Insula",
};

const GROUP_LABELS = {''',
        'labels')
    a = one(a,
        '  onSelectRegion,\n}) {',
        '  onSelectRegion,\n  focusedAnatomy,\n}) {',
        'scene prop')
    a = one(a,
        '          const isSelected = selectedRegion?.id === region.id;',
        '''          const isSelected = selectedRegion?.id === region.id;
          const isDimmed = focusedAnatomy !== "all" &&
            !hw4Groups[focusedAnatomy].includes(region.region);''',
        'scene focus')
    a = one(a,
        '                opacity={0.2}',
        '                opacity={0.2}',
        'scene opacity no-op') if False else a
    a = one(a,
        '                color={isSelected ? "#ffffff" : thicknessColor(value)}',
        '                color={isSelected ? "#ffffff" : thicknessColor(value)}\n                transparent={isDimmed}\n                opacity={isDimmed ? 0.12 : 1}',
        'marker focus')
    a = one(a,
        '  const [selectedRegion, setSelectedRegion] = useState(null);',
        '  const [selectedRegion, setSelectedRegion] = useState(null);\n  const [focusedAnatomy, setFocusedAnatomy] = useState("all");',
        'group focus state')
    a = one(a,
        '  const chartData = useMemo(() => {',
        '''  // Filter the already-public, aggregate-region index; never load individual-level data.
  const visibleAnatomyRegions = useMemo(() => {
    if (!viewerData) return [];
    if (focusedAnatomy === "all") return viewerData.regions;
    return viewerData.regions.filter((region) =>
      hw4Groups[focusedAnatomy].includes(region.region)
    );
  }, [viewerData, focusedAnatomy]);

  function chooseAnatomy(nextGroup) {
    setFocusedAnatomy(nextGroup);
    if (nextGroup === "all" || !viewerData) return;
    const first = viewerData.regions.find((region) =>
      hw4Groups[nextGroup].includes(region.region)
    );
    if (first) setSelectedRegion(first);
  }

  const chartData = useMemo(() => {''',
        'visible regions')
    a = one(a,
        '      <section className="viewer-grid">',
        '''      <section className="hw4-anatomy-panel" aria-label="HW4 anatomical feature groups">
        <div className="hw4-anatomy-header">
          <div>
            <p className="section-label">HW4 / Anatomy-aware network</p>
            <h2>Explore the five anatomical branches</h2>
            <p>Each branch processes matching left and right cortical regions with a shared encoder. Select a group to focus its region markers in the schematic 3D viewer.</p>
          </div>
          <a className="hw4-model-link" href="#hw4-predictions">Compare model predictions ↓</a>
        </div>
        <div className="hw4-anatomy-controls" role="group" aria-label="Focus anatomical region group">
          <button type="button" className={focusedAnatomy === "all" ? "hw4-anatomy-button active" : "hw4-anatomy-button"} onClick={() => chooseAnatomy("all")}>
            <strong>All regions</strong><small>34 paired regions</small>
          </button>
          {Object.entries(hw4Groups).map(([key, regions]) => (
            <button type="button" key={key} className={focusedAnatomy === key ? "hw4-anatomy-button active" : "hw4-anatomy-button"} onClick={() => chooseAnatomy(key)}>
              <strong>{ANATOMY_LABELS[key]}</strong><small>{regions.length} paired regions</small>
            </button>
          ))}
        </div>
        <p className="hw4-anatomy-explainer">Model design: 5 anatomy-specific branches → shared left/right encoding → combined representation → 3-class prediction. Region positions in the viewer are schematic, not a registered anatomical surface.</p>
      </section>

      <section className="viewer-grid">''',
        'anatomy panel')
    a = one(a,
        '                onSelectRegion={setSelectedRegion}',
        '                onSelectRegion={setSelectedRegion}\n                focusedAnatomy={focusedAnatomy}',
        'scene focus prop')
    a = one(a,
        '          <p className="section-label">Selected region</p>',
        '''          <p className="section-label">Selected region</p>
          <p className="hw4-anatomy-focus-caption">{focusedAnatomy === "all" ? "All anatomical branches" : `HW4 branch: ${ANATOMY_LABELS[focusedAnatomy]}`}</p>''',
        'selected region caption')
    a = one(a,
        '              {viewerData.regions.map((region) => (',
        '              {visibleAnatomyRegions.map((region) => (',
        'filter region dropdown')
    a = one(a,
        '      <PredictionPanel />',
        '      <div id="hw4-predictions"><PredictionPanel /></div>',
        'prediction anchor')

    css_marker='/* HW4 anatomy-aware explorer */'
    style='''
/* HW4 anatomy-aware explorer */
.hw4-anatomy-panel {
  margin: 0 0 22px;
  padding: 24px;
  color: #eaf2ff;
  background: linear-gradient(135deg, rgba(17, 37, 87, 0.94), rgba(36, 29, 88, 0.94));
  border: 1px solid rgba(167, 185, 255, 0.32);
  border-radius: 18px;
  box-shadow: 0 12px 30px rgba(12, 15, 54, 0.2);
}
.hw4-anatomy-header { display: flex; justify-content: space-between; align-items: center; gap: 22px; }
.hw4-anatomy-header h2 { margin: 0 0 8px; font-size: clamp(1.2rem, 2.4vw, 1.75rem); color: #ffffff; }
.hw4-anatomy-header p:not(.section-label) { max-width: 800px; margin: 0; font-size: 0.9rem; line-height: 1.55; color: #cedaf0; }
.hw4-model-link { flex: 0 0 auto; padding: 12px 16px; color: #fff; font-size: 0.82rem; font-weight: 750; text-decoration: none; background: #e36a2b; border-radius: 10px; }
.hw4-model-link:hover { background: #fb8341; }
.hw4-anatomy-controls { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-top: 20px; }
.hw4-anatomy-button { min-width: 0; min-height: 72px; text-align: left; padding: 12px; border: 1px solid rgba(178, 205, 250, 0.33); border-radius: 11px; background: rgba(255, 255, 255, 0.08); color: #fff; cursor: pointer; }
.hw4-anatomy-button:hover { background: rgba(255, 255, 255, 0.16); }
.hw4-anatomy-button.active { border-color: #ffc386; background: rgba(241, 125, 57, 0.25); box-shadow: 0 0 0 2px rgba(241, 125, 57, 0.22); }
.hw4-anatomy-button strong, .hw4-anatomy-button small { display: block; }
.hw4-anatomy-button strong { font-size: 0.82rem; line-height: 1.3; }
.hw4-anatomy-button small { font-size: 0.67rem; color: #cdd9ee; margin-top: 5px; }
.hw4-anatomy-explainer { margin: 13px 0 0; color: #bdcce8; font-size: 0.71rem; line-height: 1.5; }
.hw4-anatomy-focus-caption { color: #526585; font-size: 0.74rem; margin: 8px 0; }
#hw4-predictions { scroll-margin-top: 22px; }
@media (max-width: 1160px) { .hw4-anatomy-controls { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 680px) { .hw4-anatomy-panel { padding: 17px; } .hw4-anatomy-header { align-items: stretch; flex-direction: column; } .hw4-anatomy-controls { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
'''
    c = c0 if css_marker in c0 else c0 + '\n' + style
    if a==a0 and c==c0:
        print('HW4 anatomical viewer already installed. No changes made.')
        return
    BACKUP.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    (BACKUP/f'App_before_anatomy_{stamp}.jsx.bak').write_text(a0)
    (BACKUP/f'App_css_before_anatomy_{stamp}.css.bak').write_text(c0)
    APP.write_text(a)
    CSS.write_text(c)
    print('Anatomy group focus panel installed. React files backed up under hw4/backups/.')
    print('Refresh the browser and click one of the five anatomical groups.')

if __name__=='__main__': main()
