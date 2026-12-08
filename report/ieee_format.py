"""Apply IEEE caption conventions to report/FINAL_REPORT.md and print the result.

    python report/ieee_format.py report/FINAL_REPORT.md > ieee.md

Every table gets "TABLE <Roman>" and a title above it, every figure gets "Fig. <n>." below it,
both numbered in order of appearance, and the in-text references are renumbered to match.
"""
import re
import sys

TITLES = """Stakeholders and end users
Risks and responses
Functional requirements
Nonfunctional requirements
Business requirements
Success criteria and key performance indicators
AI-powered requirements
Data requirements
Project deliverables
Current technologies with KV-cache features
Comparison of solution approaches
Methods in the literature and their role in this project
Data sources and controls
Life-cycle phases, activities and exit evidence
Work breakdown structure
Dependencies between work packages
Project resources
Project milestones
Setup of the RestoreKV experiments
RestoreKV against eviction baselines on LongBench
Quantization at equal memory
Change from 16-bit RestoreKV at the same memory
Follow-up questions from one cache
RULER average by context length
Time and memory cost of RestoreKV
Full-cache baseline scores
Comparison with published full-cache scores
Methods at about 6% of the full cache
Methods at about 11% of the full cache
Methods at about 15% of the full cache
Methods at about 18% to 22% of the full cache
Methods at about 24% to 30% of the full cache
Scores by task category
Review points and where they are answered
Hybrid against eviction only at 10% of the bytes
Hybrids and quantization alone against the uncompressed model
Score by task type at 10% measured memory
KVzip and RestoreKV at three byte budgets
Points lost against the full cache by task type at about 11% memory
Per-task budgets at equal total memory
Adaptive rule without the task label
Gain from adapting, by method and memory
Adaptive rule fitted on training records
Serving measurements at removal ratio 0.9
Decode speed with unpacking at every step and once per question
Sessions held on one GPU
ResidualKV timing
Overhead per document over the 100 timing records
Costs in the two-record profile
Score over 16 questions from one cache
A cache compressed for the first question
Real documents and real questions
Points against the full cache at smaller budgets
Seconds per question when compression is shared
Long documents at 10% of the cache, eviction only
Score by kind of document, eviction only
Eviction with 4-bit storage at 10% of the bytes
Score by kind of document at 64K with more tokens kept
Other methods on long documents
Location of code and data
Repository layout
Benchmark table
Ablation table
Failure taxonomy
Reproducibility checklist
Individual contribution record""".split("\n")


def roman(n):
    out = ""
    for v, s in [(100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while n >= v:
            out, n = out + s, n - v
    return out


def split_caption(text):
    """First sentence is the title; the rest stays under the table as a note."""
    m = re.match(r"(.+?\.)\s+(.+)$", text)
    if m and len(m.group(1)) > 12:
        return m.group(1).rstrip("."), m.group(2)
    return text.rstrip("."), ""


def main(path):
    lines = open(path).read().split("\n")
    out, i, n_tab, n_fig, free = [], 0, 0, 0, iter(TITLES)
    tab_map, fig_map, first_table = {}, {}, True
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            cap = re.match(r"\*Table (\w+)\. (.+)\*$", lines[k]) if k < len(lines) else None
            if first_table:                      # the team table on the title page has no caption
                first_table = False
                out += lines[i:j]
                i = j
                continue
            n_tab += 1
            if cap:
                tab_map[cap.group(1)] = roman(n_tab)
                title, note = split_caption(cap.group(2))
            else:
                title, note = next(free), ""
            out += ['::: {custom-style="Table Caption"}', f"TABLE {roman(n_tab)}\\", f"[{title}]{{.smallcaps}}", ":::", ""]
            out += lines[i:j]
            if cap:
                out += ["", f"*{note}*"] if note else []
                i = k + 1
            else:
                i = j
            continue
        if line.startswith("!["):
            alt = re.match(r"!\[([^\]]*)\]", line).group(1)
            k = i + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            cap = re.match(r"\*Figure ([\w.]+)\. (.+)\*$", lines[k]) if k < len(lines) else None
            n_fig += 1
            text = cap.group(2) if cap else alt + "."
            if cap:
                fig_map[cap.group(1)] = n_fig
            out += [re.sub(r"!\[[^\]]*\]", "![]", line), "", '::: {custom-style="Figure Caption"}', f"Fig. {n_fig}. {text}", ":::"]
            i = k + 1 if cap else i + 1
            continue
        out.append(line)
        i += 1
    assert next(free, None) is None, "unused table titles"
    text = "\n".join(out)
    keys = sorted(fig_map, key=len, reverse=True)
    text = re.sub(r"\bFigure (%s)(?![\w.]*\w)" % "|".join(map(re.escape, keys)), lambda m: f"Fig. {fig_map[m.group(1)]}", text)
    text = re.sub(r"all metrics in Table 13\b", f"all metrics in Table {tab_map['13']}", text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1])
