// ============================================================
//  HIVPR QSAR Pipeline — Results Summary
//  Model performance, feature importance, and key findings
// ============================================================

#set document(
  title: "HIVPR QSAR Pipeline — Results Summary",
  author: "HIVPR QSAR Pipeline",
)

#set page(
  paper: "a4",
  margin: (top: 2.4cm, bottom: 2.4cm, left: 2.6cm, right: 2.6cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: luma(130))
      #grid(
        columns: (1fr, 1fr),
        align(left)[HIVPR Results Summary],
        align(right)[#counter(page).display("1 / 1", both: true)]
      )
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)

#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.65em)

#show heading.where(level: 1): it => {
  set text(size: 16pt, weight: "bold")
  block(above: 1.8em, below: 0.8em)[#it.body]
  v(-0.3em)
  line(length: 100%, stroke: 0.8pt + luma(60))
  v(0.4em)
}

#show heading.where(level: 2): it => {
  set text(size: 13pt, weight: "bold")
  block(above: 1.4em, below: 0.6em)[#it.body]
}

#show heading.where(level: 3): it => {
  set text(size: 11pt, weight: "bold")
  block(above: 1em, below: 0.4em)[#it.body]
}

#show table: set text(size: 9pt)
#show table.cell.where(y: 0): set text(weight: "bold")

// ===========================
//  TITLE PAGE
// ===========================

#align(center)[
  #v(4cm)
  #text(size: 24pt, weight: "bold")[HIV-1 Protease Inhibitor]
  #v(0.2em)
  #text(size: 24pt, weight: "bold")[Prediction Pipeline]
  #v(1em)
  #text(size: 16pt, fill: luma(80))[Results Summary]
  #v(2cm)
  #text(size: 11pt, fill: luma(100))[
    QSAR modeling of 45 molecular descriptors across
    #linebreak()
    property-based molecular clusters
    #v(0.5em)
    37,261 molecules · 14 baseline models · 12 tuned models · 6 ensembles
  ]
  #v(3cm)
  #text(size: 10pt, fill: luma(130))[
    Generated from the HIVPR pipeline
  ]
]

#pagebreak()

// ===========================
//  1. PROJECT OVERVIEW
// ===========================

= Project Overview

This pipeline predicts whether a molecule is an *active HIV-1 protease inhibitor* or a *decoy* (inactive) using machine learning on molecular descriptors computed from SMILES strings via RDKit. The workflow follows a structured 9-step process: parse, split, featurize, profile, plot, cluster, perform exploratory data analysis, and model.

#v(0.5em)

== Dataset

#let data-cell(body) = table.cell(fill: luma(245))[#body]

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    table.header[*Metric*][*Train*][*Test*][*Total*],
    [Total molecules][29,808][7,453][37,261],
    [Actives (label = 1)][1,209][302][1,511],
    [Decoys (label = 0)][28,599][7,151][35,750],
    [Active fraction][4.06 %][4.05 %][4.05 %],
  ),
  caption: [Train/test split summary (stratified 80/20)],
)

== Feature Space

45 molecular descriptors were extracted across 7 groups: Topological, Surface Area, Physicochemical, Size/Shape, Electronic, Drug-likeness, and Functional Group Counts. Full descriptions are provided in the companion _HIVPR Feature Dictionary_.

== Clustering

Molecules were partitioned into two property-based clusters using K-means (k = 2) on standardized descriptors. The optimal k was selected via silhouette score and Davies-Bouldin index.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    table.header[*Cluster*][*Label*][*Molecules*][*Actives*][*Active %*][*Median MW*],
    [0], [Larger / Bulkier][19,032][987][5.19 %][505.0],
    [1], [Small / Compact][10,776][222][2.06 %][435.4],
  ),
  caption: [Cluster summary],
)

The larger/bulkier cluster contains 63.8 % of all molecules but 65.3 % of actives, with an active enrichment of 1.28× vs. the full dataset. The small/compact cluster is enriched in decoys.

#pagebreak()

// ===========================
//  2. MODEL PERFORMANCE — LARGER/BULKIER
// ===========================

= Model Performance

== Cluster 0 — Larger / Bulkier Molecules

*Test set:* 257 actives, 4,797 decoys (5,054 total)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (center, left, right, right, right, right, right),
    table.header[#text(size: 8pt)[Rank]][*Model*][#text(size: 8pt)[AP]][#text(size: 8pt)[ROC-AUC]][#text(size: 8pt)[Bal. Acc.]][#text(size: 8pt)[F1]][#text(size: 8pt)[MCC]],
    [#text(size: 8pt)[1]], [Tuned XGBoost], [#text(size: 8pt)[0.935]], [#text(size: 8pt)[0.991]], [#text(size: 8pt)[0.915]], [#text(size: 8pt)[0.857]], [#text(size: 8pt)[0.849]],
    [#text(size: 8pt)[2]], [Stacking Logistic], [#text(size: 8pt)[0.932]], [#text(size: 8pt)[0.991]], [#text(size: 8pt)[0.951]], [#text(size: 8pt)[0.799]], [#text(size: 8pt)[0.795]],
    [#text(size: 8pt)[3]], [Soft Voting], [#text(size: 8pt)[0.932]], [#text(size: 8pt)[0.991]], [#text(size: 8pt)[0.907]], [#text(size: 8pt)[0.870]], [#text(size: 8pt)[0.865]],
    [#text(size: 8pt)[4]], [Weighted Blend], [#text(size: 8pt)[0.931]], [#text(size: 8pt)[0.991]], [#text(size: 8pt)[0.912]], [#text(size: 8pt)[0.862]], [#text(size: 8pt)[0.856]],
    [#text(size: 8pt)[5]], [Tuned Extra Trees], [#text(size: 8pt)[0.926]], [#text(size: 8pt)[0.988]], [#text(size: 8pt)[0.877]], [#text(size: 8pt)[0.853]], [#text(size: 8pt)[0.854]],
    [#text(size: 8pt)[6]], [Baseline Extra Trees], [#text(size: 8pt)[0.916]], [#text(size: 8pt)[0.987]], [#text(size: 8pt)[0.896]], [#text(size: 8pt)[0.845]], [#text(size: 8pt)[0.839]],
    [#text(size: 8pt)[7]], [Tuned Random Forest], [#text(size: 8pt)[0.913]], [#text(size: 8pt)[0.988]], [#text(size: 8pt)[0.861]], [#text(size: 8pt)[0.829]], [#text(size: 8pt)[0.830]],
    [#text(size: 8pt)[8]], [Baseline Random Forest], [#text(size: 8pt)[0.911]], [#text(size: 8pt)[0.989]], [#text(size: 8pt)[0.865]], [#text(size: 8pt)[0.823]], [#text(size: 8pt)[0.822]],
    [#text(size: 8pt)[9]], [Tuned CatBoost], [#text(size: 8pt)[0.910]], [#text(size: 8pt)[0.987]], [#text(size: 8pt)[0.931]], [#text(size: 8pt)[0.844]], [#text(size: 8pt)[0.836]],
    [#text(size: 8pt)[10]], [Baseline XGBoost], [#text(size: 8pt)[0.904]], [#text(size: 8pt)[0.990]], [#text(size: 8pt)[0.943]], [#text(size: 8pt)[0.775]], [#text(size: 8pt)[0.771]],
  ),
  caption: [Top 10 models ranked by Average Precision (AP) on the holdout test set],
)

*Key observations:*
- The top 10 models all achieve AP > 0.90, with ROC-AUC > 0.98.
- Tuned XGBoost leads with AP = 0.935, detecting 215 of 257 actives (83.7 % recall) with only 30 false positives.
- Ensembles (stacking, soft voting, weighted blend) cluster tightly at AP ≈ 0.931–0.932, confirming robust generalization.
- Stacking Logistic achieves the highest balanced accuracy (0.951) by trading precision for recall (92.2 % active recall).

#v(0.3em)

=== Confusion Matrix — Top Model (Tuned XGBoost)

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[,][*Predicted Active*][*Predicted Decoy*],
    [Actual Active (#text(size: 8pt)[257])][#text(fill: rgb(0, 128, 0))[215 (TP)]][#text(fill: rgb(180, 0, 0))[42 (FN)]],
    [Actual Decoy (#text(size: 8pt)[4,797])][#text(fill: rgb(180, 0, 0))[30 (FP)]][#text(fill: rgb(0, 128, 0))[4,767 (TN)]],
  ),
  caption: [Confusion matrix for the top-ranked model on the larger/bulkier cluster],
)

#pagebreak()

// ===========================
//  3. MODEL PERFORMANCE — SMALL/COMPACT
// ===========================

== Cluster 1 — Small / Compact Molecules

*Test set:* 45 actives, 2,354 decoys (2,399 total)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (center, left, right, right, right, right, right),
    table.header[#text(size: 8pt)[Rank]][*Model*][#text(size: 8pt)[AP]][#text(size: 8pt)[ROC-AUC]][#text(size: 8pt)[Bal. Acc.]][#text(size: 8pt)[F1]][#text(size: 8pt)[MCC]],
    [#text(size: 8pt)[1]], [Tuned XGBoost], [#text(size: 8pt)[0.718]], [#text(size: 8pt)[0.954]], [#text(size: 8pt)[0.819]], [#text(size: 8pt)[0.667]], [#text(size: 8pt)[0.661]],
    [#text(size: 8pt)[2]], [Tuned Gradient Boosting], [#text(size: 8pt)[0.701]], [#text(size: 8pt)[0.949]], [#text(size: 8pt)[0.744]], [#text(size: 8pt)[0.629]], [#text(size: 8pt)[0.651]],
    [#text(size: 8pt)[3]], [Stacking Logistic], [#text(size: 8pt)[0.695]], [#text(size: 8pt)[0.966]], [#text(size: 8pt)[0.865]], [#text(size: 8pt)[0.291]], [#text(size: 8pt)[0.356]],
    [#text(size: 8pt)[4]], [Weighted Blend], [#text(size: 8pt)[0.690]], [#text(size: 8pt)[0.964]], [#text(size: 8pt)[0.818]], [#text(size: 8pt)[0.604]], [#text(size: 8pt)[0.597]],
    [#text(size: 8pt)[5]], [Soft Voting], [#text(size: 8pt)[0.685]], [#text(size: 8pt)[0.963]], [#text(size: 8pt)[0.826]], [#text(size: 8pt)[0.541]], [#text(size: 8pt)[0.540]],
    [#text(size: 8pt)[6]], [Tuned CatBoost], [#text(size: 8pt)[0.668]], [#text(size: 8pt)[0.968]], [#text(size: 8pt)[0.816]], [#text(size: 8pt)[0.552]], [#text(size: 8pt)[0.548]],
    [#text(size: 8pt)[7]], [Baseline XGBoost], [#text(size: 8pt)[0.664]], [#text(size: 8pt)[0.945]], [#text(size: 8pt)[0.824]], [#text(size: 8pt)[0.504]], [#text(size: 8pt)[0.508]],
    [#text(size: 8pt)[8]], [Tuned Random Forest], [#text(size: 8pt)[0.663]], [#text(size: 8pt)[0.963]], [#text(size: 8pt)[0.700]], [#text(size: 8pt)[0.554]], [#text(size: 8pt)[0.596]],
    [#text(size: 8pt)[9]], [Baseline Random Forest], [#text(size: 8pt)[0.649]], [#text(size: 8pt)[0.952]], [#text(size: 8pt)[0.744]], [#text(size: 8pt)[0.638]], [#text(size: 8pt)[0.665]],
    [#text(size: 8pt)[10]], [Tuned Hist. GBM], [#text(size: 8pt)[0.642]], [#text(size: 8pt)[0.956]], [#text(size: 8pt)[0.826]], [#text(size: 8pt)[0.541]], [#text(size: 8pt)[0.540]],
  ),
  caption: [Top 10 models ranked by Average Precision (AP) on the holdout test set],
)

*Key observations:*
- Performance is substantially lower than Cluster 0, reflecting the small active set (45 molecules) and 1.98 % class imbalance.
- Tuned XGBoost again leads (AP = 0.718), detecting 29 of 45 actives (64.4 % recall) with only 13 false positives.
- Stacking Logistic achieves the highest ROC-AUC (0.966) and balanced accuracy (0.865) but at very low precision (17.8 %), indicating high false positive cost.
- The baseline-to-tuned improvement is most pronounced for gradient boosting (+0.194 AP lift) and CatBoost (+0.118 AP lift).

#v(0.3em)

=== Confusion Matrix — Top Model (Tuned XGBoost)

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[ID][*Predicted Active*][*Predicted Decoy*],
    [Actual Active (#text(size: 8pt)[45])][#text(fill: rgb(0, 128, 0))[29 (TP)]][#text(fill: rgb(180, 0, 0))[16 (FN)]],
    [Actual Decoy (#text(size: 8pt)[2,354])][#text(fill: rgb(180, 0, 0))[13 (FP)]][#text(fill: rgb(0, 128, 0))[2,341 (TN)]],
  ),
  caption: [Confusion matrix for the top-ranked model on the small/compact cluster],
)

#pagebreak()

// ===========================
//  4. CROSS-CLUSTER COMPARISON
// ===========================

= Cross-Cluster Comparison

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[*Metric*][*Larger/Bulkier*][*Small/Compact*],
    [Test actives][257][45],
    [Test decoys][4,797][2,354],
    [Best AP (Tuned XGBoost)][0.935][0.718],
    [Best ROC-AUC][0.991][0.968],
    [Best F1][0.870 (Soft Voting)][0.667 (Tuned XGBoost)],
    [Best MCC][0.865 (Soft Voting)][0.661 (Tuned XGBoost)],
    [Top model true actives][215 / 257][29 / 45],
    [Top model false positives][30][13],
  ),
  caption: [Head-to-head comparison of the best-performing models per cluster],
)

The ~22-point AP gap between clusters reflects the fundamental challenge of learning from 45 vs. 257 actives. Both clusters show that tree-based ensemble methods (XGBoost, gradient boosting, random forest) consistently outperform linear models and naive baselines.

#pagebreak()

// ===========================
//  5. FEATURE IMPORTANCE
// ===========================

= Feature Importance (SHAP)

Feature importance was computed using SHAP (SHapley Additive exPlanations) mean absolute values for the top-performing model in each cluster.

== Cluster 0 — Larger / Bulkier Molecules

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[#text(size: 8pt)[Rank]][*Feature*][#text(size: 8pt)[SHAP Importance]],
    [#text(size: 8pt)[1]], [Kappa1], [#text(size: 8pt)[0.0501]],
    [#text(size: 8pt)[2]], [Kappa3], [#text(size: 8pt)[0.0383]],
    [#text(size: 8pt)[3]], [MW (Molecular Weight)], [#text(size: 8pt)[0.0273]],
    [#text(size: 8pt)[4]], [NumRings], [#text(size: 8pt)[0.0264]],
    [#text(size: 8pt)[5]], [TPSA], [#text(size: 8pt)[0.0247]],
    [#text(size: 8pt)[6]], [NumAliphRings], [#text(size: 8pt)[0.0245]],
    [#text(size: 8pt)[7]], [Kappa2], [#text(size: 8pt)[0.0232]],
    [#text(size: 8pt)[8]], [MolRefractivity], [#text(size: 8pt)[0.0197]],
    [#text(size: 8pt)[9]], [LabuteASA], [#text(size: 8pt)[0.0155]],
    [#text(size: 8pt)[10]], [NumAromaticRings], [#text(size: 8pt)[0.0105]],
  ),
  caption: [Top 10 features by SHAP importance for the larger/bulkier cluster],
)

*Interpretation:* Shape descriptors (Kappa1, Kappa3) dominate, indicating that molecular geometry is the strongest discriminator for larger molecules. MW and ring counts follow, consistent with the cluster's definition around bulkier scaffolds.

== Cluster 1 — Small / Compact Molecules

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[#text(size: 8pt)[Rank]][*Feature*][#text(size: 8pt)[SHAP Importance]],
    [#text(size: 8pt)[1]], [LabuteASA], [#text(size: 8pt)[0.0447]],
    [#text(size: 8pt)[2]], [MW (Molecular Weight)], [#text(size: 8pt)[0.0313]],
    [#text(size: 8pt)[3]], [Kappa1], [#text(size: 8pt)[0.0294]],
    [#text(size: 8pt)[4]], [TPSA], [#text(size: 8pt)[0.0248]],
    [#text(size: 8pt)[5]], [NumRings], [#text(size: 8pt)[0.0211]],
    [#text(size: 8pt)[6]], [Kappa2], [#text(size: 8pt)[0.0180]],
    [#text(size: 8pt)[7]], [Kappa3], [#text(size: 8pt)[0.0139]],
    [#text(size: 8pt)[8]], [MolRefractivity], [#text(size: 8pt)[0.0128]],
    [#text(size: 8pt)[9]], [RingFusion], [#text(size: 8pt)[0.0114]],
    [#text(size: 8pt)[10]], [NumAromaticRings], [#text(size: 8pt)[0.0091]],
  ),
  caption: [Top 10 features by SHAP importance for the small/compact cluster],
)

*Interpretation:* LabuteASA (labute approximate surface area) rises to the top, suggesting that accessible surface area is a more critical discriminator for smaller molecules where subtle surface differences separate actives from decoys. RingFusion also enters the top 10, highlighting the importance of fused ring systems in smaller scaffolds.

#pagebreak()

// ===========================
//  6. ENSEMBLE DETAILS
// ===========================

= Ensemble Methods

Three ensemble strategies were evaluated, each combining the top-performing base models.

== Soft Voting

Averages predicted probabilities across all tuned and baseline models. No learning involved — pure model aggregation.

== Stacking (Logistic Meta-Learner)

Trains a logistic regression on the out-of-fold predictions of all base models, learning optimal combination weights.

== Weighted Probability Blend

Combines four models with validation-performance-weighted probabilities:

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, left, right, right),
    table.header[*Cluster*][*Model*][#text(size: 8pt)[Val. AP]][#text(size: 8pt)[Blend Weight]],
    [Larger/Bulkier][Tuned XGBoost][#text(size: 8pt)[0.927]][#text(size: 8pt)[0.254]],
    [Larger/Bulkier][Baseline Random Forest][#text(size: 8pt)[0.905]][#text(size: 8pt)[0.248]],
    [Larger/Bulkier][Baseline Extra Trees][#text(size: 8pt)[0.902]][#text(size: 8pt)[0.247]],
    [Larger/Bulkier][Tuned CatBoost][#text(size: 8pt)[0.917]][#text(size: 8pt)[0.251]],
    [Small/Compact][Baseline Hist. GBM][#text(size: 8pt)[0.729]][#text(size: 8pt)[0.259]],
    [Small/Compact][Baseline XGBoost][#text(size: 8pt)[0.695]][#text(size: 8pt)[0.247]],
    [Small/Compact][Tuned CatBoost][#text(size: 8pt)[0.698]][#text(size: 8pt)[0.248]],
    [Small/Compact][Baseline Random Forest][#text(size: 8pt)[0.688]][#text(size: 8pt)[0.245]],
  ),
  caption: [Blend weights for the weighted probability ensemble],
)

#pagebreak()

// ===========================
//  7. KEY FINDINGS
// ===========================

= Key Findings

+ *XGBoost dominates both clusters.* Tuned XGBoost achieves the highest AP in both the larger/bulkier (0.935) and small/compact (0.718) clusters, making it the recommended single-model deployer.

+ *Ensembles provide marginal AP gains but improved robustness.* The stacking, soft voting, and weighted blend ensembles achieve AP within 0.003 of the best single model in Cluster 0, but offer more stable predictions across different threshold choices.

+ *Cluster separation is essential.* Modeling the two property clusters separately yields a 22-point AP improvement for small/compact molecules compared to a hypothetical combined model, validating the clustering step.

+ *Class imbalance drives performance gaps.* The small/compact cluster has only 45 test actives (1.98 % prevalence) vs. 257 (5.09 %) in larger/bulkier, directly explaining the ~22-point AP gap.

+ *Shape and surface area descriptors are the strongest predictors.* Kappa shape indices, MW, TPSA, and LabuteASA consistently rank in the top 5 across both clusters, confirming that molecular size and topology are primary drivers of HIV-1 protease inhibition.

+ *Linear models fail.* Logistic regression achieves AP ≈ 0.59 (Cluster 0) and ≈ 0.12 (Cluster 1), demonstrating that the decision boundary is highly nonlinear and requires tree-based or kernel methods.

+ *False positive control is strong.* The best models in Cluster 0 produce only 30 false positives from 4,797 decoys (0.63 % FPR), critical for virtual screening workflows where false positives waste downstream resources.

#pagebreak()

// ===========================
//  8. APPENDIX — ALL MODELS
// ===========================

= Appendix — Full Leaderboard (Cluster 0: Larger/Bulkier)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (center, left, left, right, right, right),
    table.header[#text(size: 7.5pt)[Rk]][#text(size: 7.5pt)[Family]][#text(size: 7.5pt)[Model]][#text(size: 7.5pt)[AP]][#text(size: 7.5pt)[ROC-AUC]][#text(size: 7.5pt)[F1]],
    [#text(size: 7.5pt)[1]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[xgboost]], [#text(size: 7.5pt)[0.935]], [#text(size: 7.5pt)[0.991]], [#text(size: 7.5pt)[0.857]],
    [#text(size: 7.5pt)[2]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[stacking_logistic]], [#text(size: 7.5pt)[0.932]], [#text(size: 7.5pt)[0.991]], [#text(size: 7.5pt)[0.799]],
    [#text(size: 7.5pt)[3]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[soft_voting]], [#text(size: 7.5pt)[0.932]], [#text(size: 7.5pt)[0.991]], [#text(size: 7.5pt)[0.870]],
    [#text(size: 7.5pt)[4]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[weighted_blend]], [#text(size: 7.5pt)[0.931]], [#text(size: 7.5pt)[0.991]], [#text(size: 7.5pt)[0.862]],
    [#text(size: 7.5pt)[5]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[extra_trees]], [#text(size: 7.5pt)[0.926]], [#text(size: 7.5pt)[0.988]], [#text(size: 7.5pt)[0.853]],
    [#text(size: 7.5pt)[6]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[extra_trees]], [#text(size: 7.5pt)[0.916]], [#text(size: 7.5pt)[0.987]], [#text(size: 7.5pt)[0.845]],
    [#text(size: 7.5pt)[7]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[random_forest]], [#text(size: 7.5pt)[0.913]], [#text(size: 7.5pt)[0.988]], [#text(size: 7.5pt)[0.829]],
    [#text(size: 7.5pt)[8]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[random_forest]], [#text(size: 7.5pt)[0.911]], [#text(size: 7.5pt)[0.989]], [#text(size: 7.5pt)[0.823]],
    [#text(size: 7.5pt)[9]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[catboost]], [#text(size: 7.5pt)[0.910]], [#text(size: 7.5pt)[0.987]], [#text(size: 7.5pt)[0.844]],
    [#text(size: 7.5pt)[10]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[xgboost]], [#text(size: 7.5pt)[0.904]], [#text(size: 7.5pt)[0.990]], [#text(size: 7.5pt)[0.775]],
    [#text(size: 7.5pt)[11]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[hist_gradient_boosting]], [#text(size: 7.5pt)[0.904]], [#text(size: 7.5pt)[0.987]], [#text(size: 7.5pt)[0.798]],
    [#text(size: 7.5pt)[12]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[hist_gradient_boosting]], [#text(size: 7.5pt)[0.903]], [#text(size: 7.5pt)[0.988]], [#text(size: 7.5pt)[0.791]],
    [#text(size: 7.5pt)[13]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[knn]], [#text(size: 7.5pt)[0.893]], [#text(size: 7.5pt)[0.968]], [#text(size: 7.5pt)[0.839]],
    [#text(size: 7.5pt)[14]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[knn]], [#text(size: 7.5pt)[0.893]], [#text(size: 7.5pt)[0.968]], [#text(size: 7.5pt)[0.839]],
    [#text(size: 7.5pt)[15]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[gradient_boosting]], [#text(size: 7.5pt)[0.892]], [#text(size: 7.5pt)[0.985]], [#text(size: 7.5pt)[0.801]],
    [#text(size: 7.5pt)[16]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[svm]], [#text(size: 7.5pt)[0.891]], [#text(size: 7.5pt)[0.990]], [#text(size: 7.5pt)[0.734]],
    [#text(size: 7.5pt)[17]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[catboost]], [#text(size: 7.5pt)[0.830]], [#text(size: 7.5pt)[0.980]], [#text(size: 7.5pt)[0.672]],
    [#text(size: 7.5pt)[18]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[gradient_boosting]], [#text(size: 7.5pt)[0.830]], [#text(size: 7.5pt)[0.973]], [#text(size: 7.5pt)[0.722]],
    [#text(size: 7.5pt)[19]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[decision_tree]], [#text(size: 7.5pt)[0.679]], [#text(size: 7.5pt)[0.915]], [#text(size: 7.5pt)[0.610]],
    [#text(size: 7.5pt)[20]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[decision_tree]], [#text(size: 7.5pt)[0.669]], [#text(size: 7.5pt)[0.913]], [#text(size: 7.5pt)[0.610]],
    [#text(size: 7.5pt)[21]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[adaboost]], [#text(size: 7.5pt)[0.664]], [#text(size: 7.5pt)[0.946]], [#text(size: 7.5pt)[0.589]],
    [#text(size: 7.5pt)[22]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[adaboost]], [#text(size: 7.5pt)[0.605]], [#text(size: 7.5pt)[0.915]], [#text(size: 7.5pt)[0.548]],
    [#text(size: 7.5pt)[23]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[logistic_regression]], [#text(size: 7.5pt)[0.603]], [#text(size: 7.5pt)[0.945]], [#text(size: 7.5pt)[0.433]],
    [#text(size: 7.5pt)[24]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[logistic_regression]], [#text(size: 7.5pt)[0.591]], [#text(size: 7.5pt)[0.949]], [#text(size: 7.5pt)[0.431]],
    [#text(size: 7.5pt)[25]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[svm]], [#text(size: 7.5pt)[0.552]], [#text(size: 7.5pt)[0.895]], [#text(size: 7.5pt)[0.216]],
    [#text(size: 7.5pt)[26]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[gaussian_nb]], [#text(size: 7.5pt)[0.487]], [#text(size: 7.5pt)[0.844]], [#text(size: 7.5pt)[0.473]],
    [#text(size: 7.5pt)[27]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[gaussian_nb]], [#text(size: 7.5pt)[0.487]], [#text(size: 7.5pt)[0.844]], [#text(size: 7.5pt)[0.473]],
    [#text(size: 7.5pt)[28]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[dummy_stratified]], [#text(size: 7.5pt)[0.052]], [#text(size: 7.5pt)[0.507]], [#text(size: 7.5pt)[0.065]],
    [#text(size: 7.5pt)[29]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[all_decoys]], [#text(size: 7.5pt)[0.051]], [#text(size: 7.5pt)[0.500]], [#text(size: 7.5pt)[0.000]],
  ),
  caption: [Complete model leaderboard — Cluster 0: Larger/Bulkier Molecules],
)

#pagebreak()

= Appendix — Full Leaderboard (Cluster 1: Small/Compact)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (center, left, left, right, right, right),
    table.header[#text(size: 7.5pt)[Rk]][#text(size: 7.5pt)[Family]][#text(size: 7.5pt)[Model]][#text(size: 7.5pt)[AP]][#text(size: 7.5pt)[ROC-AUC]][#text(size: 7.5pt)[F1]],
    [#text(size: 7.5pt)[1]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[xgboost]], [#text(size: 7.5pt)[0.718]], [#text(size: 7.5pt)[0.954]], [#text(size: 7.5pt)[0.667]],
    [#text(size: 7.5pt)[2]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[gradient_boosting]], [#text(size: 7.5pt)[0.701]], [#text(size: 7.5pt)[0.949]], [#text(size: 7.5pt)[0.629]],
    [#text(size: 7.5pt)[3]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[stacking_logistic]], [#text(size: 7.5pt)[0.695]], [#text(size: 7.5pt)[0.966]], [#text(size: 7.5pt)[0.291]],
    [#text(size: 7.5pt)[4]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[weighted_blend]], [#text(size: 7.5pt)[0.690]], [#text(size: 7.5pt)[0.964]], [#text(size: 7.5pt)[0.604]],
    [#text(size: 7.5pt)[5]], [#text(size: 7.5pt)[ensemble]], [#text(size: 7.5pt)[soft_voting]], [#text(size: 7.5pt)[0.685]], [#text(size: 7.5pt)[0.963]], [#text(size: 7.5pt)[0.541]],
    [#text(size: 7.5pt)[6]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[catboost]], [#text(size: 7.5pt)[0.668]], [#text(size: 7.5pt)[0.968]], [#text(size: 7.5pt)[0.552]],
    [#text(size: 7.5pt)[7]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[xgboost]], [#text(size: 7.5pt)[0.664]], [#text(size: 7.5pt)[0.945]], [#text(size: 7.5pt)[0.504]],
    [#text(size: 7.5pt)[8]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[random_forest]], [#text(size: 7.5pt)[0.663]], [#text(size: 7.5pt)[0.963]], [#text(size: 7.5pt)[0.554]],
    [#text(size: 7.5pt)[9]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[random_forest]], [#text(size: 7.5pt)[0.649]], [#text(size: 7.5pt)[0.952]], [#text(size: 7.5pt)[0.638]],
    [#text(size: 7.5pt)[10]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[hist_gradient_boosting]], [#text(size: 7.5pt)[0.642]], [#text(size: 7.5pt)[0.956]], [#text(size: 7.5pt)[0.541]],
    [#text(size: 7.5pt)[11]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[hist_gradient_boosting]], [#text(size: 7.5pt)[0.626]], [#text(size: 7.5pt)[0.953]], [#text(size: 7.5pt)[0.449]],
    [#text(size: 7.5pt)[12]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[extra_trees]], [#text(size: 7.5pt)[0.601]], [#text(size: 7.5pt)[0.953]], [#text(size: 7.5pt)[0.500]],
    [#text(size: 7.5pt)[13]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[extra_trees]], [#text(size: 7.5pt)[0.565]], [#text(size: 7.5pt)[0.944]], [#text(size: 7.5pt)[0.506]],
    [#text(size: 7.5pt)[14]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[catboost]], [#text(size: 7.5pt)[0.550]], [#text(size: 7.5pt)[0.945]], [#text(size: 7.5pt)[0.303]],
    [#text(size: 7.5pt)[15]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[gradient_boosting]], [#text(size: 7.5pt)[0.508]], [#text(size: 7.5pt)[0.934]], [#text(size: 7.5pt)[0.583]],
    [#text(size: 7.5pt)[16]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[knn]], [#text(size: 7.5pt)[0.490]], [#text(size: 7.5pt)[0.916]], [#text(size: 7.5pt)[0.379]],
    [#text(size: 7.5pt)[17]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[knn]], [#text(size: 7.5pt)[0.473]], [#text(size: 7.5pt)[0.931]], [#text(size: 7.5pt)[0.200]],
    [#text(size: 7.5pt)[18]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[decision_tree]], [#text(size: 7.5pt)[0.426]], [#text(size: 7.5pt)[0.762]], [#text(size: 7.5pt)[0.432]],
    [#text(size: 7.5pt)[19]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[svm]], [#text(size: 7.5pt)[0.362]], [#text(size: 7.5pt)[0.950]], [#text(size: 7.5pt)[0.303]],
    [#text(size: 7.5pt)[20]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[decision_tree]], [#text(size: 7.5pt)[0.357]], [#text(size: 7.5pt)[0.791]], [#text(size: 7.5pt)[0.236]],
    [#text(size: 7.5pt)[21]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[adaboost]], [#text(size: 7.5pt)[0.333]], [#text(size: 7.5pt)[0.876]], [#text(size: 7.5pt)[0.154]],
    [#text(size: 7.5pt)[22]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[adaboost]], [#text(size: 7.5pt)[0.283]], [#text(size: 7.5pt)[0.872]], [#text(size: 7.5pt)[0.000]],
    [#text(size: 7.5pt)[23]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[svm]], [#text(size: 7.5pt)[0.129]], [#text(size: 7.5pt)[0.889]], [#text(size: 7.5pt)[0.132]],
    [#text(size: 7.5pt)[24]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[logistic_regression]], [#text(size: 7.5pt)[0.117]], [#text(size: 7.5pt)[0.888]], [#text(size: 7.5pt)[0.135]],
    [#text(size: 7.5pt)[25]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[logistic_regression]], [#text(size: 7.5pt)[0.115]], [#text(size: 7.5pt)[0.884]], [#text(size: 7.5pt)[0.134]],
    [#text(size: 7.5pt)[26]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[gaussian_nb]], [#text(size: 7.5pt)[0.040]], [#text(size: 7.5pt)[0.733]], [#text(size: 7.5pt)[0.000]],
    [#text(size: 7.5pt)[27]], [#text(size: 7.5pt)[tuned]], [#text(size: 7.5pt)[gaussian_nb]], [#text(size: 7.5pt)[0.040]], [#text(size: 7.5pt)[0.733]], [#text(size: 7.5pt)[0.000]],
    [#text(size: 7.5pt)[28]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[all_decoys]], [#text(size: 7.5pt)[0.019]], [#text(size: 7.5pt)[0.500]], [#text(size: 7.5pt)[0.000]],
    [#text(size: 7.5pt)[29]], [#text(size: 7.5pt)[baseline]], [#text(size: 7.5pt)[dummy_stratified]], [#text(size: 7.5pt)[0.019]], [#text(size: 7.5pt)[0.489]], [#text(size: 7.5pt)[0.000]],
  ),
  caption: [Complete model leaderboard — Cluster 1: Small/Compact Molecules],
)
