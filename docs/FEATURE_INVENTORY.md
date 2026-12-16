# Feature inventory: what related tools use, and what MOMENT does with it

Gene-level feature families used by the related tools (sources: the papers and repositories listed in [LANDSCAPE.md](LANDSCAPE.md)), and the status of each family in MOMENT. "Label-derived" means the feature is computed from known disease genes or from a model trained on them: such features are tested as ablation arms only, never in the headline model.

Status: **have** = in the frozen feature set v0.2; **tested** = evaluated against v0.2 on the same cross-validation folds; **planned** = data not yet in our reference layer; **label-derived** = ablation only.

| Feature family | DOMINO | MOI-Pred (gene part) | MAPPIN | MAVERICK | SCoNeS | Saadat & Fellay | MechPredict | PEPPER / OMELET | pHaplo / pTriplo | LoGoFunc | MOMENT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LoF constraint (pLI, LOEUF, o/e) | | o/e | pLI | pLI | pLI, LOEUF | pLI, LOEUF | | LOEUF-MIS | | | have |
| pRec / pNull | pRec | | | pRec, pNull | | pRec, pNull | | | | | have |
| s_het | | yes | | | | yes | | PEPPER-XGB input | | | have |
| Missense constraint | missense z | | | missense z | | missense z | | LOEUF-MIS | | | have |
| Other intolerance scores (UNEECON, RVIS, GDI, GeVIR) | | | | RVIS, GDI | six scores | UNEECON | | | | | UNEECON have; RVIS / GDI / GeVIR planned |
| Dosage sensitivity | | HI, Episcore | HI list | | | | | | the score itself | | label-derived (ablation) |
| Conservation: coding | | yes | GERP | yes | | yes | | | | yes | have (GeneBayes) |
| Conservation: TSS / 5' UTR / 3' UTR / promoter | TSS phyloP | | | | | 5' UTR phyloP | | | | | **tested** (features v0.4 draft) |
| Upstream ORFs, Ribo-seq ORFs | | | | | | | | | | | **tested** (no meaningful gain) |
| Splice-site variation ratio | donor / synonymous | | | | | yes | | | | | planned |
| mRNA half-life | yes | | | | | yes | | | | | planned |
| Paralogs (count, identity) | | | yes | | | yes | | | | | planned (needs Ensembl Compara) |
| Expression breadth / tissue specificity | | | GTEx, entropy | | | tau, variance | | | GTEx intolerance | | have (GTEx RNA / protein) |
| Enhancer / promoter load, TF flag | | | | | | EDS, ABC, Roadmap, TF | | | chromatin | | partly have (GeneBayes) |
| Subcellular localisation (mitochondrial etc.) | | | | | | yes | | | | | **tested** (features v0.4 draft) |
| Protein properties (length, isoforms, disorder) | | | domains, PTMs | sequence model | | describePROT, pLDDT | structure | | SwissProt | | length, isoforms tested; disorder, pLDDT planned |
| Complex membership, homo-oligomer | | | | | | homomer status | interface / oligomer | | | | **tested** (features v0.4 draft) |
| Protein-interaction topology (label-free) | | | | | | graph network | | | | embeddings | have (degree); **tested** (clustering, spectral embedding) |
| Protein-interaction neighbours of known disease genes | to training AD genes | StringAD / StringAR | path to OMIM genes | | | | | | | | label-derived; fold-wise arm planned |
| Structure summaries (FoldX ddG, interface, ESM-1v) | | | | | | ESM-1v / FoldX | yes | | | yes | planned (Badonyi & Marsh files) |
| Functional embeddings (PLM, expression, omics) | | | | ProtT5 | | | ProtNLM | | | | have (omics, CellGemma, GeneBayes protein embedding) |
| Literature / LLM scores | | | | | | | | the score | | | label-derived (ablation) |

Results of the tests (same outer folds as the baseline, paired gene bootstrap, Holm correction over the eight questions, adoption rule fixed before each run):

| tested family | result |
|---|---|
| Ribo-seq ORFs and UTRannotator uORFs (10 columns) | no meaningful gain (best +0.0025 AUPRC, dominant); not adopted |
| complexes, protein properties, network topology, UTR / promoter conservation (34 columns) | dominant +0.0043 AUPRC (adjusted p < 0.001), largest gain +0.0094 (gain of function) below the +0.01 threshold; not adopted; network topology carries most of the signal |

Each test is repeated for the headline feature set only if a family passes its rule.
