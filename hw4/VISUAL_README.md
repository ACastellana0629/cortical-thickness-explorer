# HW4: Anatomy-aware visual enhancement

From the repo root:

```bash
python -m hw4.add_anatomy_viewer
npm run build
```

Reload `http://localhost:5173/` (Cmd+Shift+R). A new **HW4 / Anatomy-aware network** panel appears between the diagnostic group selector and 3D viewer. Choose frontal, temporal, parietal, occipital, or cingulate + insula to dim unrelated schematic region markers and limit the region drop-down to the selected anatomical group. Use **Compare model predictions** to jump to the existing HW2/HW4 model selector near the bottom of the page.

This is an interface/interpretation feature, **not** a new analysis of feature importance. The 3D cortical markers are schematic. The five groups match the `hw4/model.py` training architecture (34 paired regions); all data shown are aggregate.

The installer is additive, saves backups in `hw4/backups/`, and can be run twice safely.
