#!/usr/bin/env python3
"""Disambiguate duplicated caption numbers, then renumber every figure and
table sequentially in document order and rewrite all cross-references."""

import re

PARTS = [f"MANUSCRIPT_PART{i}.md" for i in range(1, 7)]

# ---- 1. disambiguate colliding caption numbers with temporary tokens ------ #
FIX = [
    ("MANUSCRIPT_PART3.md", [
        ("**Table 2.** Variables stored in each row", "**Table 102.** Variables stored in each row"),
        ("depending on J (Table 3), which is what makes", "depending on J (Table 103), which is what makes"),
        ("Table 3 reports the achieved accuracy, epochs run",
         "Table 103 reports the achieved accuracy, epochs run"),
    ]),
    ("MANUSCRIPT_PART4.md", [
        ("**Table 3 (continued).** Surrogate accuracy", "**Table 103.** Surrogate accuracy"),
        ("(Table 3, Figure 4)", "(Table 103, Figure 4)"),
        ("**Table 9 (summary).**", "**Table 109.**"),
        ("**Table 11 (detail).**", "**Table 111.**"),
        ("⟦Table 9 and Figure 12 sweep N over {25, 50, 100, 200, 500, 1000, 2000, 5000} "
         "for both controllers, across three candidate-sampling seeds, on the same demand "
         "trajectories.",
         "⟦Table 109 summarises the sweep, Table 9 reports it in full and Figure 12 plots "
         "it. N is swept over {25, 50, 100, 200, 500, 1000, 2000, 5000} for both "
         "controllers, across three candidate-sampling seeds, on the same demand "
         "trajectories."),
    ]),
    ("MANUSCRIPT_PART5.md", [
        ("⟦Original Table 4, reproduced verbatim", "⟦Original Table §§4§§, reproduced verbatim"),
        ("⟦Original Table 5, reproduced verbatim", "⟦Original Table §§5§§, reproduced verbatim"),
    ]),
]
for fn, subs in FIX:
    s = open(fn).read()
    for a, b in subs:
        if a not in s:
            print(f"  WARNING: not found in {fn}: {a[:60]}")
        s = s.replace(a, b)
    open(fn, "w").write(s)

# ---- 2. build old -> new maps from caption order -------------------------- #
CAP = re.compile(r"\*\*(Table|Figure) ([A-Z]?\d+)\.\*\*")
fig_order, tbl_order = [], []
for fn in PARTS:
    for line in open(fn):
        m = CAP.match(line)
        if not m:
            continue
        (fig_order if m.group(1) == "Figure" else tbl_order).append(m.group(2))

FIGMAP = {old: str(i + 1) for i, old in enumerate(fig_order)}
TBLMAP = {}
n = 0
for old in tbl_order:
    if old.startswith("A"):
        TBLMAP[old] = old
    else:
        n += 1
        TBLMAP[old] = str(n)

print("FIGMAP", FIGMAP)
print("TBLMAP", TBLMAP)

# ---- 3. rewrite every reference ------------------------------------------ #
NUMLIST = r"([A-Z]?\d+(?:\s*(?:,|–|-|and|to)\s*[A-Z]?\d+)*)"
PAT_T = re.compile(r"\b(Tables?)\s+" + NUMLIST)
PAT_F = re.compile(r"\b(Figs?\.|Figures?)\s+" + NUMLIST)


def remap(text, mapping, pattern):
    def one(m):
        head, body = m.group(1), m.group(2)
        body = re.sub(r"[A-Z]?\d+",
                      lambda k: "§" + mapping.get(k.group(0), k.group(0)) + "§", body)
        return f"{head} {body}"
    return pattern.sub(one, text)


def apply(fn):
    s = open(fn).read()
    s = remap(s, TBLMAP, PAT_T)
    s = remap(s, FIGMAP, PAT_F)
    s = re.sub(r"§([A-Z]?\d+)§", r"\1", s)
    s = s.replace("§§", "")
    open(fn, "w").write(s)


for fn in PARTS:
    apply(fn)
print("renumbered")
