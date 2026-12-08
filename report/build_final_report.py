"""Build report/FINAL_REPORT.md from the parts in report/final/ and the section files.

    python report/build_final_report.py            # writes report/FINAL_REPORT.md
    pandoc report/FINAL_REPORT.md -f markdown-implicit_figures -o FINAL_REPORT.docx --resource-path=report

The chapters that were written for the report are in report/final/. Sections that already exist
elsewhere in the repository are pulled in by {{INCLUDE path first_line last_line mode}} lines and by
SECTIONS below, so each result is described in one place only.
"""

import re
from pathlib import Path

REPORT = Path(__file__).resolve().parent
REPO = REPORT.parent
PARTS = ["00_front.md", "01_introduction.md", "02_management.md", "03_data_engineering.md",
         "04a_model_development.md", "04b_first_model.md", "04c_baseline.md", "04d_comparison.md",
         "04e_extensions_intro.md", "SECTIONS", "04f_conclusion.md", "99_references.md", "100_appendix.md", "101_appendix_tables.md",
         "102_appendix_contributions.md"]
# (file, number, who ran the experiments)
SECTIONS = [("hybrid_section.md", "4.8.1", "Manjot Kaur"),
            ("task_adaptive_section.md", "4.8.2", "Anees Saheba Guddi"),
            ("serving_section.md", "4.8.3", "Vedant Vilas Vartak"),
            ("many_questions_section.md", "4.8.4", "Charvee Pragnesh Saraiya"),
            ("long_documents_section.md", "4.8.5", "Samruddhi Chitnis")]
CROSS_REFERENCES = [("the hybrid section", "Section 4.8.1"), ("The hybrid section", "Section 4.8.1"),
                    ("the serving section", "Section 4.8.3"), ("The serving section", "Section 4.8.3"),
                    ("the many-questions section", "Section 4.8.4"), ("the main results", "the main comparison (Section 4.7)")]


def first_model(text):
    """Setup and results of the RestoreKV chapter, renumbered to sit under Section 4.5."""
    text = text.replace("## 2. Setup", "### Setup").replace("## 3. Results\n", "")
    text = re.sub(r"^### 3\.\d (.*?)( \(N\d[^)]*\))?$", r"### \1", text, flags=re.M)
    text = text.replace("../../../report/figures/", "figures/")
    for old, new in (("1", "7"), ("2", "8"), ("3", "9")):
        text = text.replace(f"*Figure {old}.", f"*Figure {new}.")
    return text.replace("(`results/comparison/COMPARISON.md`)", "(Section 4.7)")


def comparison(text):
    """The generated comparison tables, one heading level down, without the list of skipped files."""
    text = re.sub(r"^## ", "### ", text, flags=re.M)
    return "\n".join(line for line in text.split("\n") if not line.startswith("Files skipped"))


def section(name, number, runs_by):
    """A stand-alone section file as a numbered subsection of 4.8."""
    text = (REPORT / name).read_text()
    text = text.replace("Draft section for the final report. ", "")
    text = re.sub(r"^## ", "#### ", text, flags=re.M)
    text = re.sub(r"^# (.*)$", rf"### {number} \1\n\n*Experiments by: {runs_by}. Analysis and text by: Anees Saheba Guddi*", text, count=1, flags=re.M)
    for old, new in CROSS_REFERENCES:
        text = text.replace(old, new)
    return text.strip()


def include(match):
    path, first, last, mode = match.group(1), int(match.group(2)), int(match.group(3)), match.group(4)
    lines = (REPO / path).read_text().split("\n")[first - 1:last]
    return {"first_model": first_model, "comparison": comparison}[mode]("\n".join(lines)).strip()


def main():
    out = []
    for part in PARTS:
        if part == "SECTIONS":
            out += [section(*s) for s in SECTIONS]
            continue
        text = (REPORT / "final" / part).read_text()
        out.append(re.sub(r"\{\{INCLUDE (\S+) (\d+) (\d+) (\w+)\}\}", include, text).strip())
    text = "\n\n".join(out) + "\n"
    text = re.sub(r"\)\{width=[\d.]+in\}", ")", text)
    missing = [m for m in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text) if not (REPORT / m).exists()]
    if missing:
        raise SystemExit(f"figures not found: {missing}")
    (REPORT / "FINAL_REPORT.md").write_text(text)
    print(f"report/FINAL_REPORT.md: {len(text.split()):,} words, {text.count('![')} figures")


if __name__ == "__main__":
    main()
