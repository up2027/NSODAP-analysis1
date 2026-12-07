#All analysis code

## Input data
Place the public-use files of the National Survey of Organ Donation Attitudes and Practices (NSODAP) in `data/`:
`NSODAP2012.xlsx`, `NSODAP2019.xlsx` and `NSODAP2025.xlsx`. 
https://data.hrsa.gov/topics/health-systems/organ_donation_opinion_survey-data

## Requirements
Python 3.13 with pandas 3.0, numpy 2.5, scipy 1.18, statsmodels 0.15, matplotlib 3.11, openpyxl 3.1, stepmix 3.0,
scikit-learn 1.9 and factor_analyzer 0.5.

## Run in order
Run the scripts from this folder in numerical order. `01_build_data.py` creates `output/`; all results are written there
(Excel files, figures and intermediate files). Bootstrap seeds are fixed.

1. `01_build_data.py`: Harmonized, weighted analysis file.
2. `02_main_models.py`: Main models: decompositions by wave and pooled, descriptives, logit models, non-registrants, survey mode.
3. `03_robustness.py`: Robustness of the decomposition: Oaxaca-Blinder, unweighted, agree/disagree items, other groups (Table S14).
4. `04_supplementary.py`: Supplementary analyses: sample, race x wave tests, education and income, subgroups, survey mode, E-value.
5. `05_items_2025.py`: 2025 concern items: correlations, components, wording check (Text S4), minority-patients item (Table S15), extended decomposition (Table S23).
6. `06_causal_decomposition.py`: Causal decomposition of the registration gap by g-computation (Table S12).
7. `07_figures.py`: Figures 2-5, S1 and S2.
8. `08_invariance_2025.py`: Two-group confirmatory factor analysis of seven 2025 items: measurement invariance (Table S9).
9. `09_latent_classes.py`: Latent classes of the four concern items, three waves pooled (Table S10).
10. `10_decision_matrix.py`: Concerns and the Black-White gap in nine donation decisions, pooled (Tables S20 and S22).
11. `11_optout_by_concern.py`: Opt-out intention among non-registrants by bodily integrity concern and race (Fig. 5C; Table S19).
12. `12_figS3_decision_gaps.py`: Black-White difference in nine donation decisions (Fig. S3).
13. `13_fig6_concerns_by_decision.py`: Odds ratio per SD of each concern in nine donation decisions (Fig. 6).
14. `14_decisions_by_wave.py`: Black-White difference in nine donation decisions, by wave (Table S21).
15. `15_minority_item_by_wave.py`: Minority-patients item as a fourth concern, by wave (Table S15).
16. `16_alone_vs_together_by_wave.py`: Share of the gap for each concern alone and with the other two, by wave and pooled (Table S16).
17. `17_supporters_decomposition.py`: Decomposition among respondents who support donation, by wave and pooled (Table S24).
18. `18_items_by_wave.py`: Principal components of the eight concern items in each wave (Table S8).
19. `19_invariance_2019.py`: Two-group confirmatory factor analysis, 2019 (Table S9); same model as 08_invariance_2025.py.
20. `20_robustness_by_wave.py`: Robustness of the decomposition within each wave, and E-values (Table S14).
21. `21_optout_decisions_by_wave.py`: Concerns, opt-out intention and nine donation decisions within each wave, with a summary across waves (Tables S18 and S22).
22. `22_registration_by_mode.py`: Registration and concerns by wave and survey mode (Table S5).
23. `23_invariance_2012.py`: Two-group confirmatory factor analysis, 2012 (Table S9); same model as 08_invariance_2025.py.
24. `24_share_differences_between_waves.py`: Differences in decomposition shares between each pair of waves (Text S3).
25. `25_wording_check_by_wave.py`: Wording check in each wave: agreement tendency removed from each item (Text S4).
26. `26_extended_decomposition_by_wave.py`: Extended decomposition with further measures, 2012 and 2019 (Table S23; 2025 in 05_items_2025.py).
27. `27_education_income_contrasts.py`: Registration contrasts by education and income, by wave (Table S4, Panel C).
28. `28_efa_by_wave.py`: Exploratory factor analysis of the eight concern items in each wave (Table S8).
29. `29_concern_differences_pooled.py`: Pooled Black-White difference in each concern and its association with registration (Table S17).
