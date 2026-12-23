# Kolkata_SpatialJournalAnalysis

Research project on the Joint Morphological Interface Score (JMIS), a proposed spatial analytical framework for measuring road-building morphological dissimilarity between neighbouring urban grid cells.

## Core Analysis
- Road Fractal Dimension (RFD)
- Building Fractal Dimension (BFD)
- Joint Morphological Interface Score (JMIS)
- Local Interface Intensity (LII)
- Sensitivity Analysis
- Spatial Similarity Domains
- Global and Local Spatial Autocorrelation
- Ward clustering for k=2-6
- Spatially constrained SKATER-style clustering for k=2-6
- Unified clustering evaluation against the JMIS Q75 boundary reference

## Reproducible clustering workflow
```bash
python3 standardize_cells.py
python3 build_adjacency.py
python3 calculate_jmis.py
python3 run_clustering_methods.py
python3 Spatial_clustering.py
python3 evaluate_clustering.py
```

JMIS remains the primary edge-level method. SKATER k=5 is the supporting
spatial regionalisation, and Ward k=5 is included for the unconstrained
feature-space comparison.

Publication-ready clustering exports are written to
`clustering_evaluation/`. They include raw and rounded CSV tables, LaTeX
tables, a 600-dpi PNG/PDF side-by-side cluster map, a 600-dpi PNG/PDF
metric-sensitivity figure, and `methodology_metadata.json`.

For the IEEE-facing methodology, result framing, evaluator concerns, and
publication checklist, see
[IEEE_EVALUATOR_REPORT.md](./IEEE_EVALUATOR_REPORT.md).

The SKATER outputs in this repository are a transparent SKATER-style
constrained-Ward implementation: Ward linkage is fitted with the 54-edge
rook adjacency matrix as a connectivity constraint. They should not be
described as a direct reimplementation of an external SKATER package.

## Study Area
Kolkata, India
