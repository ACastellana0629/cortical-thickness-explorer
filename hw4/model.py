"""HW4: anatomy-aware, hemisphere-shared cortical-thickness classifier.

The groups are intentionally coarse anatomical *approximations*.  This model
is an educational architecture experiment, not a clinical diagnostic tool.
"""
from __future__ import annotations

import torch
from torch import nn

# Exactly one assignment for each of the 34 paired FreeSurfer cortical regions.
# Cingulate and insula are kept separate from the four broad cortical lobes.
# Some boundary regions (e.g., fusiform, paracentral) span conventions; these
# assignments are pragmatic hypotheses rather than strict biological truth.
ANATOMICAL_GROUPS: dict[str, list[str]] = {
    "frontal": [
        "caudalmiddlefrontal", "rostralmiddlefrontal", "superiorfrontal",
        "frontalpole", "lateralorbitofrontal", "medialorbitofrontal",
        "parsopercularis", "parsorbitalis", "parstriangularis", "precentral",
    ],
    "temporal": [
        "bankssts", "entorhinal", "fusiform", "inferiortemporal",
        "middletemporal", "parahippocampal", "superiortemporal",
        "temporalpole", "transversetemporal",
    ],
    "parietal": [
        "inferiorparietal", "postcentral", "precuneus",
        "superiorparietal", "supramarginal", "paracentral",
    ],
    "occipital": [
        "cuneus", "lateraloccipital", "lingual", "pericalcarine",
    ],
    "cingulate_insula": [
        "caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate",
        "rostralanteriorcingulate", "insula",
    ],
}


def group_indices(feature_names: list[str], groups: dict[str, list[str]]) -> dict[str, tuple[list[int], list[int]]]:
    """Validate the mapping covers the same 34 regional pairs exactly once."""
    feature_index = {name: i for i, name in enumerate(feature_names)}
    if len(feature_names) != 68 or len(feature_index) != 68:
        raise ValueError("Expected 68 unique input features")
    left_names = {name[3:-10] for name in feature_names if name.startswith("lh_") and name.endswith("_thickness")}
    right_names = {name[3:-10] for name in feature_names if name.startswith("rh_") and name.endswith("_thickness")}
    if left_names != right_names or len(left_names) != 34:
        raise ValueError("Expected 34 matching left/right cortical regions")
    grouped_names = [region for group in groups.values() for region in group]
    if len(grouped_names) != 34 or set(grouped_names) != left_names:
        raise ValueError("Anatomical mapping must include each paired region once")
    if len(set(grouped_names)) != 34:
        raise ValueError("Duplicate region in group mapping")
    return {
        name: (
            [feature_index[f"lh_{region}_thickness"] for region in regions],
            [feature_index[f"rh_{region}_thickness"] for region in regions],
        )
        for name, regions in groups.items()
    }


class PairedGroupEncoder(nn.Module):
    """Same region encoder for L and R; concatenate both for hemispheric fusion."""
    def __init__(self, n_regions: int, width: int = 12, dropout: float = 0.2):
        super().__init__()
        self.region_encoder = nn.Sequential(nn.Linear(n_regions, width), nn.GELU())
        self.hemisphere_fusion = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        h_l = self.region_encoder(left)
        h_r = self.region_encoder(right)
        return self.hemisphere_fusion(torch.cat([h_l, h_r], dim=1))


class AnatomyAwareMLP(nn.Module):
    """Hierarchical anatomy-aware architecture with no gates or attention.

    Within each anatomical group, L/R share a learned encoder. Group outputs
    are then concatenated for a global classifier, allowing cross-group mixing.
    """
    def __init__(self, feature_names: list[str], groups: dict[str, list[str]] | None = None,
                 width: int = 12, global_width: int = 24, dropout: float = 0.20):
        super().__init__()
        self.groups = groups or ANATOMICAL_GROUPS
        self.indices = group_indices(feature_names, self.groups)
        self.branches = nn.ModuleDict({
            name: PairedGroupEncoder(len(regions), width=width, dropout=dropout)
            for name, regions in self.groups.items()
        })
        self.classifier = nn.Sequential(
            nn.Linear(len(self.groups) * width, global_width),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(global_width, 3),
        )
        # Save feature indices as buffers so they move with the network and
        # survive save/load. Keep them as nonpersistent, reconstruct from names.
        for name, (left, right) in self.indices.items():
            self.register_buffer(f"idx_{name}_lh", torch.tensor(left, dtype=torch.long), persistent=False)
            self.register_buffer(f"idx_{name}_rh", torch.tensor(right, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = []
        for name, encoder in self.branches.items():
            left = x.index_select(1, getattr(self, f"idx_{name}_lh"))
            right = x.index_select(1, getattr(self, f"idx_{name}_rh"))
            embeddings.append(encoder(left, right))
        return self.classifier(torch.cat(embeddings, dim=1))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1]
    feature_names = json.loads((root / "models/preprocessing.json").read_text())["feature_names"]
    model = AnatomyAwareMLP(feature_names)
    out = model(torch.randn(4, 68))
    print("Anatomical group sizes:", {k: len(v) for k, v in ANATOMICAL_GROUPS.items()})
    print("Output shape:", tuple(out.shape))
    print("Trainable parameters:", parameter_count(model))
