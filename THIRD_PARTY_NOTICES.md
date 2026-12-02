# Scientific credit and third-party notices

Release review for HEFS 0.1.0a3, 2026-12-02. This file records sources and permissions separately from the proposed software license. No third-party affiliation or endorsement is implied.

## Model publications

- P. V. de Campos Souza and E. Lughofer, EFNN-Gen (IEEE EAIS, 2022), https://doi.org/10.1109/EAIS51927.2022.9787690.
- P. V. de Campos Souza and E. Lughofer, EFNC-U (Evolving Systems 14, 319–341, 2023), https://doi.org/10.1007/s12530-022-09455-z. The article is CC BY 4.0; this is not a license grant for separate historical code.
- P. V. de Campos Souza and E. Lughofer, EFNC-Exp (Fuzzy Sets and Systems 466, 108438, 2023), https://doi.org/10.1016/j.fss.2022.11.009.

The Python learners are independent educational reconstructions with explicit approximations and stabilization choices; not the historical MATLAB code or reproductions of the papers' reported benchmarks. The original source-archive SHA-256 manifest is under `reference/SOURCE_MANIFEST.json`. The mathematical implementation is unchanged in this review. The original packages lacked a software license; maintainer verification of rights (including coauthors, employers, funding and third-party contributions where applicable) is required before distribution. AI assistance was used in code reconstruction, integration, experimental tooling and documentation; human review remains required.

## Mathematical foundations

Credit the original ADP/ADPA and SODA research: Gu, Angelov and Principe, *A method for autonomous data partitioning*, https://doi.org/10.1016/j.ins.2018.05.030; Gu, Angelov, Kangin and Principe, *Self-Organised direction aware data partitioning algorithm*, https://doi.org/10.1016/j.ins.2017.09.025. Credit the relevant original feature-selection, fuzzy-operator and recursive learning sources from the model papers. The partitioning and weighted SODA implementations in this archive are equation-guided reconstructions; the source manifests and module headers do not indicate that the original ADP/SODA MATLAB code is bundled. This is a lineage review, not a legal determination or full plagiarism audit.

## Dependencies

The core installs NumPy (BSD-3-Clause). Optional scientific, plotting and UI dependencies include scikit-learn (BSD-3-Clause), Matplotlib (its own Matplotlib license), Streamlit (Apache-2.0) and IEFS (GPL-3.0-only). The documentation generator uses markdown-it-py (MIT) and Pygments (BSD-2-Clause). These packages are installed separately; their own license notices and terms apply, including their transitive dependencies. No third-party wheel or source archive is intentionally included in the repository or software distributions. The IEFS bridge imports IEFS APIs; it does not vendor them. Cite the exact IEFS version (0.3.0a2 for the tested bridge), https://github.com/pdecampossouza/IEFS. The previous IEFS 0.3.0a1 archive DOI is https://doi.org/10.5281/zenodo.24733716; it is neither the current IEFS version DOI nor a HEFS DOI.

## Data and generated results

See `DATA_ATTRIBUTION.md`. Dataset-derived tables and figures are not relicensed as software. No original scientific article PDFs, MATLAB packages, original raw clinical data, or actual human annotation sessions are included. Archived annotator IDs and reference audits come from simulation. Review any new exported sessions separately before sharing.
