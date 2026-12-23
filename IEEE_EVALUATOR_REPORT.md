# Kolkata Spatial Journal Analysis: IEEE Evaluator Report

## 1. Recommended evaluator framing

The proposed pipeline should be presented as a two-level spatial analysis:

1. **JMIS is the primary edge-level result.** It measures morphological contrast between neighbouring 500 m grid cells from Road Fractal Dimension (RFD) and Building Fractal Dimension (BFD).
2. **Clustering is a supporting regionalisation method.** Ward, SKATER-style spatial clustering, and spectral clustering test whether continuous feature relationships and spatial constraints produce partitions consistent with JMIS high-interface boundaries.

The manuscript should not describe clustering as a replacement for JMIS or as an independently validated classification of morphological boundaries. JMIS should remain the central scientific contribution.

## 2. Proposed pipeline

### Stage 1: Cell preparation

- Load the master spatial dataset.
- Retain 34 valid 500 m grid cells.
- Standardize RFD and BFD to z-scores.
- Establish a rook-adjacency graph containing 54 edges.
- Use stable grid identifiers and preserve row and column coordinates.

### Stage 2: JMIS calculation

For each adjacent pair of cells:

1. Compare standardized RFD values.
2. Compare standardized BFD values.
3. Combine the two morphological contrasts into JMIS.
4. Use the empirical 75th percentile of edge-level JMIS as the boundary reference.

In this implementation:

- Mean JMIS: **0.7732**
- Median JMIS: **0.6758**
- JMIS standard deviation: **0.5779**
- Empirical Q75 threshold: **0.9426**
- High-interface edges: **14 of 54**

### Stage 3: Regionalisation

The pipeline evaluates:

- **Ward k=2-6:** unconstrained Euclidean feature-space baseline.
- **SKATER-style k=2-6:** Ward linkage fitted with rook-adjacency connectivity.
- **Spectral k=3:** graph-based sensitivity or optional secondary method.

The SKATER outputs should be described as:

> A transparent SKATER-style implementation using constrained Ward linkage, not a direct reimplementation of an external SKATER package.

Cluster labels should be canonicalized consistently. In the current implementation, labels are ordered by ascending RFD centroid and then BFD centroid.

### Stage 4: Unified evaluation

For each clustering configuration:

1. Convert cluster differences across each rook edge into binary boundary predictions.
2. Compare those predictions with JMIS edges above the empirical Q75 threshold.
3. Calculate boundary-agreement metrics.
4. Calculate internal feature-space clustering metrics.
5. Calculate within-cluster and between-cluster JMIS and affinity summaries.
6. Generate publication tables and cluster maps.

## 3. Core results

### JMIS primary summary

| Metric | Value |
|---|---:|
| Valid grid cells | 34 |
| Rook-adjacency edges | 54 |
| Mean JMIS | 0.7732 |
| Median JMIS | 0.6758 |
| JMIS standard deviation | 0.5779 |
| JMIS Q75 threshold | 0.9426 |
| High-interface edges | 14 |

### Boundary-agreement comparison

| Method | Predicted boundaries | Precision | Recall | F1 | Jaccard | MCC | Balanced accuracy | Boundary/interior JMIS ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SKATER k=2 | 3 | 1.0000 | 0.2143 | 0.3529 | 0.2143 | 0.4100 | 0.6071 | 3.1557 |
| SKATER k=3 | 5 | 1.0000 | 0.3571 | 0.5263 | 0.3571 | 0.5399 | 0.6786 | 3.2970 |
| SKATER k=4 | 9 | 1.0000 | 0.6429 | 0.7826 | 0.6429 | 0.7559 | 0.8214 | 3.1242 |
| SKATER k=5 | 11 | 1.0000 | 0.7857 | 0.8800 | 0.7857 | 0.8549 | 0.8929 | 3.0587 |
| SKATER k=6 | 15 | 0.7333 | 0.7857 | 0.7586 | 0.6111 | 0.6709 | 0.8429 | 2.6523 |
| Spectral k=3 | 7 | 1.0000 | 0.5000 | 0.6667 | 0.5000 | 0.6523 | 0.7500 | 2.2187 |
| Ward k=2 | 5 | 1.0000 | 0.3571 | 0.5263 | 0.3571 | 0.5399 | 0.6786 | 3.2970 |
| Ward k=3 | 22 | 0.5455 | 0.8571 | 0.6667 | 0.5000 | 0.5415 | 0.8036 | 2.5609 |
| Ward k=4 | 24 | 0.5000 | 0.8571 | 0.6316 | 0.4615 | 0.4914 | 0.7786 | 2.5262 |
| Ward k=5 | 32 | 0.3750 | 0.8571 | 0.5217 | 0.3529 | 0.3185 | 0.6786 | 2.4674 |
| Ward k=6 | 33 | 0.3939 | 0.9286 | 0.5532 | 0.3824 | 0.3853 | 0.7143 | 2.8079 |

The strongest result is **SKATER k=5**, with:

- Precision: **1.000**
- Recall: **0.786**
- F1: **0.880**
- Jaccard: **0.786**
- MCC: **0.855**
- Balanced accuracy: **0.893**
- 11 predicted boundaries against 14 JMIS-reference boundaries

Its boundary/interior JMIS ratio is **3.059**, indicating that edges classified as boundaries have considerably higher JMIS than edges inside clusters.

### Internal clustering metrics

| Method | k | Cluster sizes | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---|---:|---:|---:|
| SKATER k=2 | 2 | 3, 31 | 0.5495 | 21.8325 | 0.6346 |
| SKATER k=3 | 3 | 1, 3, 30 | 0.4981 | 19.3027 | 1.3326 |
| SKATER k=4 | 4 | 1, 3, 14, 16 | 0.1869 | 19.4747 | 1.5611 |
| SKATER k=5 | 5 | 1, 3, 2, 14, 14 | 0.2107 | 21.5652 | 1.2617 |
| SKATER k=6 | 6 | 1, 3, 2, 4, 10, 14 | 0.2024 | 23.5066 | 1.3027 |
| Spectral k=3 | 3 | 5, 15, 14 | 0.2477 | 18.2280 | 1.1575 |
| Ward k=2 | 2 | 4, 30 | 0.6095 | 39.1602 | 0.5499 |
| Ward k=3 | 3 | 4, 14, 16 | 0.3982 | 42.2944 | 0.8579 |
| Ward k=4 | 4 | 4, 4, 10, 16 | 0.4189 | 40.6990 | 0.6638 |
| Ward k=5 | 5 | 4, 4, 10, 7, 9 | 0.4065 | 41.8045 | 0.7201 |
| Ward k=6 | 6 | 1, 3, 4, 10, 7, 9 | 0.3972 | 43.7942 | 0.6603 |

### Spectral graph summary

For spectral k=3:

| Measure | Within-cluster mean | Between-cluster mean |
|---|---:|---:|
| JMIS | 0.6677 | 1.4814 |
| Affinity | 0.6463 | 0.1567 |

This shows that the spectral partition is aligned with graph discontinuities: larger JMIS and smaller affinity occur between clusters.

## 4. Recommended methodology roles

| Component | Recommended role | Selection basis |
|---|---|---|
| JMIS | Primary | Direct continuous edge-level morphological contrast |
| SKATER k=5 | Supporting | Highest F1 among the tested SKATER configurations |
| Ward k=5 | Comparison | Unconstrained feature-space benchmark |
| Spectral k=3 | Sensitivity | Graph-based optional sensitivity check |

JMIS defines the boundary reference. SKATER k=5 is the strongest supporting regionalisation. Ward k=5 is a baseline; Spectral k=3 is a sensitivity assessment.

## 5. Publication-ready outputs

The repository includes:

- JMIS summary tables
- Internal and external boundary-agreement tables
- Rounded publication CSVs
- LaTeX tables
- Cluster heatmaps
- Clustering metric sensitivity plots
- Spectral affinity summaries
- Methodology metadata
- 600-dpi PNG and PDF outputs
- A fixed numerical cross-check in `test_t13.py`

Relevant exports are in:

- [`clustering_evaluation/`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/clustering_evaluation/)
- [`skater_results/`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/skater_results/)
- [`ward_results/`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/ward_results/)
- [`spectral_results/`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/spectral_results/)
- [`skater_journal_heatmaps/`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/skater_journal_heatmaps/)

Recommended figures:

1. JMIS edge distribution with the empirical Q75 threshold.
2. Side-by-side Ward k=5, SKATER k=5, and Spectral k=3 cluster maps.
3. F1 and silhouette sensitivity across k.
4. JMIS distributions for boundary and interior edges.
5. RFD and BFD centroid profiles for the selected partitions.
6. Optional JMIS boundary map overlaid with the SKATER k=5 partition.

## 6. Critical evaluation concerns

### Circular reference

The empirical Q75 threshold is calculated from the same JMIS edges used to evaluate clustering. Therefore, this is internal validation rather than independent external validation.

The paper should explicitly distinguish:

- JMIS as a descriptive edge metric.
- JMIS Q75 as a reference partition.
- Clustering agreement with that reference.

### Small sample and spatial dependence

The data contain only 34 cells and 54 adjacent edges. Adjacent edges are spatially dependent, so ordinary edge-level metrics should not be interpreted as independent samples.

An IEEE-quality revision should include:

- Spatial-block bootstrap confidence intervals.
- Permutation or randomization tests.
- Resampling at the cell level rather than the edge level.
- A clear statement of effective sample size limitations.

### Cluster size imbalance

SKATER k=5 contains clusters of 1, 3, 2, 14, and 14 cells. An evaluator may question whether the two small clusters represent real spatial regions or feature-space outliers.

Report their:

- Geographic locations.
- RFD/BFD centroid values.
- Stability under mild perturbations.
- Relationship to excluded or boundary cells.

### Model-selection evidence

The result that k=5 performs best is partly selected by comparing F1 across k. The manuscript must state whether k was selected before the experiment or chosen based on the JMIS agreement curve.

To reduce bias:

- Predefine a range of candidate k values.
- Report all values.
- Use independent stability or spatial-quality criteria.
- Separate model selection from final held-out evaluation.

### Internal metric interpretation

Internal metrics describe feature-space compactness and separation. They do not independently validate JMIS.

Use them to identify:

- The behavior of Ward and SKATER over k.
- Trade-offs between compactness and boundary agreement.
- Highly fragmented or unstable partitions.

Do not claim that the highest silhouette is evidence that JMIS is correct.

### Spectral clustering qualification

Spectral clustering requires stronger reporting of:

- Sigma selection.
- Affinity exponent.
- Random seed or reproducibility control.
- Sensitivity to k.
- Assignment stability.
- Sensitivity to sigma scaling.

If graph-based clustering is not central to the contribution, retain it as a sensitivity method.

## 7. Recommended additional analysis

Before submission, add:

1. 95% confidence intervals for precision, recall, F1, Jaccard, MCC, and balanced accuracy.
2. Spatial permutation tests comparing SKATER k=5 with:
   - Ward k=5.
   - Random contiguous partitions.
   - Random edge labels preserving prevalence.
3. Adjusted Rand Index and Normalized Mutual Information among clustering methods.
4. Moran's I or spatial join-count statistics on cluster labels.
5. A robustness analysis for Q70, Q75, Q80, and Q85 thresholds.
6. Sensitivity to:
   - Rook versus alternative adjacency definitions.
   - RFD/BFD weighting.
   - 500 m grid construction.
   - Spatial exclusions.
7. Leave-one-cell-out stability.
8. Bootstrap or perturbation stability for cluster assignments.
9. Independent boundary data or a held-out spatial subset.
10. Cluster centroid and uncertainty plots.

For a small study, effect sizes and uncertainty intervals are more informative than relying only on point estimates.

## 8. Reproducibility statement

The clustering workflow should be documented as:

```bash
python3 standardize_cells.py
python3 build_adjacency.py
python3 calculate_jmis.py
python3 run_clustering_methods.py
python3 Spatial_clustering.py
python3 evaluate_clustering.py
```

The numerical output cross-check passes through [`test_t13.py`](/Users/sagniksinha/Downloads/Project/Kolkata_SpatialJournalAnalysis/test_t13.py). It verifies:

- Required output files.
- JMIS edge count.
- JMIS Q75.
- High-interface edge count.
- SKATER k=5 precision, recall, F1, Jaccard, and silhouette.
- Spectral within-cluster and between-cluster JMIS and affinity means.

This test is useful for implementation verification. It is not a substitute for independent scientific validation or inferential uncertainty.

## 9. Suggested abstract-level conclusion

A defensible manuscript conclusion could state:

> JMIS identified 14 high-interface edges among 54 rook-adjacent cell pairs. A spatially constrained SKATER-style Ward partition with five clusters reproduced 11 of these boundaries, achieving F1 0.880 and precision 1.000, while exceeding Ward k=5 boundary agreement. The result suggests that constrained regionalisation can recover major morphological discontinuities, but its small sample, derived Q75 reference, and unequal cluster sizes require spatial resampling, sensitivity analysis, and independent external validation before generalization.

## 10. Overall evaluator recommendation

The project has a coherent pipeline and clearly separates:

- Edge-level JMIS analysis.
- Spatial and non-spatial clustering.
- Internal clustering quality.
- Agreement with JMIS boundaries.
- Sensitivity and reproducibility outputs.

The current evidence is promising and suitable for a data study or methodological demonstration. Before IEEE publication, the work should be strengthened by:

1. Independent or held-out boundary validation.
2. Spatial uncertainty quantification.
3. Stability and sensitivity evidence.
4. Cluster-size interpretation.
5. A predeclared model-selection strategy.
6. A more precise distinction between JMIS, clustering, and external validation.
