#!/usr/bin/env python3
"""Rewrite the response document's table/figure references to the revised
manuscript's final numbering, and mark references to the ORIGINAL submission
explicitly so a reviewer can never confuse the two."""

P = "RESPONSE_TO_REVIEWERS.md"
s = open(P).read()

# ---- (1) protect references that point at the ORIGINAL submission --------- #
PROTECT = [
    # reviewer's own words, quoting the submitted manuscript
    ("used to generate Table 4 and provide all parameter values",
     "used to generate Table ~4~ and provide all parameter values"),
    ("The Figure 6 caption states that CNN-MPC is the least expensive",
     "The Figure ~6~ caption states that CNN-MPC is the least expensive"),
    ("Figure 8 should be replaced with empirical distributions",
     "Figure ~8~ should be replaced with empirical distributions"),
    # author text about the original submission
    ("Figure 2 and Tables 4–5 disagreed",
     "Figure ~2~ and Tables ~4~–~5~ of the original submission disagreed"),
    ("The policy that actually produced Table 4 was the *untuned* rule",
     "The policy that actually produced original Table ~4~ was the *untuned* rule"),
    ("Original Tables 4 and 5 are preserved verbatim in the new Appendix A",
     "The original Tables ~4~ and ~5~ are preserved verbatim in the new Appendix A"),
    ("**(b) Figure 6 caption.** The phrase \"in any scenario\" is removed; the caption "
     "is scope-limited to the configuration shown, and Figure 6 has been superseded by "
     "Figure 5, which shows all six configurations with confidence intervals.",
     "**(b) Figure ~6~ caption.** The phrase \"in any scenario\" is removed; the caption "
     "is scope-limited to the configuration shown, and the original Figure ~6~ has been "
     "superseded by Figure 5 of the revision, which shows all six configurations with "
     "confidence intervals."),
    ("Fig. 6 caption scope-limited", "original Fig. ~6~ caption scope-limited"),
    ("| Fig. 8 reconstructed |", "| original Fig. ~8~ reconstructed |"),
    ("Different demand realisations per policy; Fig. 8 reconstructed",
     "Different demand realisations per policy; original Fig. ~8~ reconstructed"),
]
for a, b in PROTECT:
    if a not in s:
        print("  WARNING (protect) not found:", a[:70])
    s = s.replace(a, b)

# ---- (2) explicit rewrites of revision references ------------------------- #
#   old number -> new number, applied phrase by phrase so nothing is guessed
EDITS = [
    # --- summary-of-revisions table, Location column ---
    ("Section 3.1, Eqs. (3a)–(3e), Fig. 2; `scim/env.py`",
     "Section 3.1, Eqs. (3a)–(3e), Figure 2; `scim/env.py`"),
    ("Sections 4.3, 4.4, Table 3, Table 10", "Sections 4.3, 4.4, Tables 6 and 12"),
    ("Title, Sections 4.4–4.5, Algorithms 1–2, Table 10",
     "Title, Sections 4.4–4.5, Algorithms 1–2, Table 12"),
    ("Section 3.1, Section 4.1, Table 2; `scim/models.py`",
     "Section 3.1, Section 4.1, Table 3; `scim/models.py`"),
    ("Sections 3.2, 5.2, Tables 8, 13, 14", "Sections 3.2, 5.2, Tables 5, 13 and 14"),
    ("Section 6.3, Tables 7–8, Fig. 13", "Section 6.3, Tables 9 and 10, Figure 9"),
    ("Section 5.3, Section 6.2, Tables 4, 6, Fig. 8, Fig. 11",
     "Sections 5.3 and 6.2, Tables 7 and 8, Figures 6 and 8"),
    ("Section 5.4, Section 6.6, Tables 5, 13",
     "Sections 5.4 and 6.6, Tables 13 and 14"),
    ("Section 4.5, Algorithm 1, Table 9, Fig. 12",
     "Section 4.5, Algorithm 1, Tables 15 and 16, Figure 12"),
    ("Section 6.3, Tables 7–8", "Section 6.3, Tables 9 and 10"),
    ("Sections 6.4, 6.9, 7.3, Tables 7, 17, 21, Figs. 13, 16",
     "Sections 6.4, 6.9 and 7.3, Tables 9, 21 and 23, Figures 9 and 13"),
    ("Section 6.9, Section 7.3, Tables 16–23, Fig. 16",
     "Sections 6.9 and 7.3, Tables 19–23, Figure 13"),
    ("Section 5.1, Table 3", "Section 5.1, Table 4"),
    ("Sections 3.2, 6.2, 7.2, Tables 4, 14", "Sections 3.2, 6.2 and 7.2, Tables 5 and 7"),
    ("Section 4.5, Section 6.7, Table 9, Figs. 12, 15",
     "Sections 4.5 and 6.7, Tables 15 and 16, Figures 10 and 12"),
    ("Section 5.3, Section 6.8, Tables 4, 6, 11, Fig. 12",
     "Sections 5.3 and 6.8, Tables 7, 8, 17 and 18, Figure 12"),
    # --- Reviewer 1 responses ---
    ("Table 13 reports, per setting, the solver (CBC via PuLP 3.3.2)",
     "Table 14 reports, per setting, the solver (CBC via PuLP 3.3.2)"),
    ("All parameters, bounds, the optimiser configuration, the number of function "
     "evaluations, the 60-episode training block and its seed base (500 000, disjoint "
     "from the evaluation block at 900 000) are in Table 14.",
     "All parameters, bounds, the optimiser configuration, the number of function "
     "evaluations, the 60-episode training block and its seed base (500 000, disjoint "
     "from the evaluation block at 900 000) are in Table 5."),
    ("Sections 3.2, 5.2; Tables 4, 13, 14; Appendix A",
     "Sections 3.2 and 5.2; Tables 5, 7 and 14; Appendix A"),
    ("Table 10 reports the full horizon ablation", "Table 12 reports the full horizon ablation"),
    ("Sections 4.3, 4.4, 6.5; Tables 3, 10; Fig. 15",
     "Sections 4.3, 4.4 and 6.5; Tables 6 and 12; Figure 10"),
    ("Title; Section 4.4 (Eq. 9, Algorithm 2); Section 4.5 (Algorithm 1); Tables 10, 12; Section 8.1",
     "Title; Section 4.4 (Eq. 9, Algorithm 2); Section 4.5 (Algorithm 1); Tables 12 and 24; Section 8.1"),
    ("the contribution table (Table 12) distinguishes",
     "the contribution table (Table 24) distinguishes"),
    ("This is now stated in Section 4.1, tabulated in Table 2, and",
     "This is now stated in Section 4.1, tabulated in Table 3, and"),
    ("**(c) The stored realised demand.** Table 2 is reorganised into two blocks",
     "**(c) The stored realised demand.** Table 3 is reorganised into two blocks"),
    ("Section 3.1; Section 4.1; Table 2; `scim/models.py::feature_columns`",
     "Section 3.1; Section 4.1; Table 3; `scim/models.py::feature_columns`"),
    ("Section 6.3, Section 6.4, Section 7; Tables 7, 8; Fig. 13",
     "Sections 6.3, 6.4 and 7; Tables 9 and 10; Figure 9"),
    ("and Table 8 gives the peak/off-peak split", "and Table 10 gives the peak/off-peak split"),
    ("**(b) Paired inference.** Table 4 reports mean cost with a 95 % confidence "
     "interval; Table 6 reports, for every (CNN-MPC, baseline) pair",
     "**(b) Paired inference.** Table 7 reports mean cost with a 95 % confidence "
     "interval; Table 8 reports, for every (CNN-MPC, baseline) pair"),
    ("Figure 11 plots the paired differences with their CIs",
     "Figure 8 plots the paired differences with their CIs"),
    ("Section 5.3, Section 6.2; Tables 4, 6; Figs. 8, 11; `results/episode_level_costs.csv`",
     "Sections 5.3 and 6.2; Tables 7 and 8; Figures 6 and 8; `results/episode_level_costs.csv`"),
    ("**(a) Both units, everywhere.** Table 4 and Table 5 now report mean ms/decision",
     "**(a) Both units, everywhere.** Tables 7 and 13 now report mean ms/decision"),
    ("The shared PPO production forward pass costs 0.44–0.51 ms per decision in every "
     "setting (Table 13)", "The shared PPO production forward pass costs 0.44–0.51 ms per "
     "decision in every setting (Table 14)"),
    ("For DRLBD, Table 13 separates MILP model construction (1.5–5.2 ms)",
     "For DRLBD, Table 14 separates MILP model construction (1.5–5.2 ms)"),
    ("Section 5.4, Section 6.6; Tables 4, 5, 13; Fig. 14",
     "Sections 5.4 and 6.6; Tables 7, 13 and 14; Figure 11"),
    ("**(e) N sweep.** Table 9 and Figure 12 sweep N ∈ {25, 50, 100, 200, 500, 1000, 2000, 5000}",
     "**(e) N sweep.** Tables 15 and 16 and Figure 12 sweep N ∈ {25, 50, 100, 200, 500, 1000, 2000, 5000}"),
    ("Section 4.5, Algorithm 1, Section 6.7; Table 9; Figs. 12, 15; `scim/env.py::FeasibleSampler`",
     "Section 4.5, Algorithm 1, Section 6.7; Tables 15 and 16; Figures 10 and 12; `scim/env.py::FeasibleSampler`"),
    ("Title, Abstract, Highlights, Sections 6, 7, 8; Table 4; Figs. 5, 8, 11; Appendix A",
     "Title, Abstract, Highlights, Sections 6, 7 and 8; Table 7; Figures 5, 6 and 8; Appendix A"),
    ("the complete cost coefficients (Table 3), the demand-generation equation",
     "the complete cost coefficients (Table 4), the demand-generation equation"),
    # --- Reviewer 2 responses ---
    ("We have added Table 7, Table 8 and Figure 13, and Section 7 is rewritten",
     "We have added Tables 9 and 10 and Figure 9, and Section 7 is rewritten"),
    ("Section 6.3; Tables 7, 8; Fig. 13; Section 7",
     "Section 6.3; Tables 9 and 10; Figure 9; Section 7"),
    ("The regime breakdown (Table 8) localises it further",
     "The regime breakdown (Table 10) localises it further"),
    ("Section 4.1 (augmentation), Section 6.4, Section 7.3, Section 8.1; Table 7; Fig. 13",
     "Section 4.1 (augmentation), Sections 6.4, 6.9, 7.3 and 8.1; Tables 9, 21 and 23; Figures 9 and 13"),
    ("The evaluation now spans **six** configurations rather than two (Table 3):",
     "The evaluation now spans **six** configurations rather than two (Table 4):"),
    ("Section 5.1, Section 6.2, Section 8.1; Tables 3, 4",
     "Sections 5.1, 6.2 and 8.1; Tables 4 and 7"),
    ("Sections 3.2, 6.2, 7.2; Tables 4, 13, 14",
     "Sections 3.2, 6.2 and 7.2; Tables 5, 7 and 14"),
    ("**Wider sweep.** N is swept over {25, 50, 100, 200, 500, 1000, 2000, 5000} for both "
     "controllers across three candidate-sampling seeds on common demand trajectories "
     "(Table 9, Fig. 12).",
     "**Wider sweep.** N is swept over {25, 50, 100, 200, 500, 1000, 2000, 5000} for both "
     "controllers across three candidate-sampling seeds on common demand trajectories "
     "(Tables 15 and 16, Figure 12)."),
    ("Section 4.5, Section 6.7, Section 7.3; Table 9; Figs. 12, 15",
     "Sections 4.5, 6.7 and 7.3; Tables 15 and 16; Figures 10 and 12"),
    ("Table 4 reports 95 % CIs and Table 6 reports paired bootstrap CIs",
     "Table 7 reports 95 % CIs and Table 8 reports paired bootstrap CIs"),
    ("the across-seed standard deviation as a band in Figure 12",
     "the across-seed standard deviation as a band in Figure 12"),
    ("with the across-seed spread reported in Table 11.",
     "with the across-seed spread reported in Tables 17 and 18."),
    ("Section 5.3, Section 6.8; Tables 4, 6, 11; Fig. 12",
     "Sections 5.3 and 6.8; Tables 7, 8, 17 and 18; Figure 12"),
    ("Sections 6.9 and 7.3, Tables 16–23, Figure 13",
     "Sections 6.9 and 7.3, Tables 19–23, Figure 13"),
]
for a, b in EDITS:
    if a not in s:
        print("  WARNING (edit) not found:", a[:75])
    s = s.replace(a, b)

s = s.replace("~", "")
open(P, "w").write(s)
print("response references updated")
