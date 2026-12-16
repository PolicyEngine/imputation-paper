"""The manuscript's word count, as the journal counts it."""

from __future__ import annotations

from pathlib import Path

from imputation_paper.cli.words import (
    ABSTRACT_LIMIT,
    ARTICLE_LIMIT,
    abstract_words,
    count_abstract,
    count_manuscript,
    manuscript_sections,
    name_macros,
    printed_words,
    run_words,
)

PAPER = Path(__file__).resolve().parents[1] / "paper"

NAMES = {"scf": "SCF", "populacefit": "microcosm-fit", "populace": "Microcosm"}


def test_plain_text_counts_one_word_per_word() -> None:
    assert printed_words("Net worth is 4.3 to 6.1 times worse.", {}) == [
        "Net",
        "worth",
        "is",
        "4.3",
        "to",
        "6.1",
        "times",
        "worse.",
    ]


def test_headings_run_in_labels_and_footnotes_are_counted() -> None:
    source = (
        "\\subsection{Wealth within the SCF}\n\\label{sec:x}\n\n"
        "\\paragraph{The extreme tail.} One sentence.\\footnote{A note here.}"
    )
    assert len(printed_words(source, {})) == 4 + 3 + 2 + 3


def test_tables_and_figures_are_left_out_with_their_notes() -> None:
    source = (
        "Before.\n"
        "\\landscapefloat{table}{A title of five words}{tab:x}{%\n"
        "\\generatedtable[2pt]{x}}{%\nNotes: these words are in a table's notes.}\n"
        "\\begin{table}[p]\n\\caption{Another title}\n\\tablenote{More notes.}\n"
        "\\end{table}\n"
        "\\landscapelongtable{Verdicts}{tab:y}{file}{%\nNotes: and these.}\n"
        "After."
    )
    assert printed_words(source, {}) == ["Before.", "After."]


def test_comments_and_inputs_are_not_counted() -> None:
    source = "% a comment line\n\\input{tables/numbers}\nTen percent, 10\\%, counts.\n"
    assert printed_words(source, {}) == ["Ten", "percent,", "10,", "counts."]


def test_a_name_macro_counts_as_the_name_it_prints() -> None:
    words = printed_words("The \\scf{} and \\populacefit{}, in \\populace{}.", NAMES)
    assert words == ["The", "SCF", "and", "microcosm-fit,", "in", "Microcosm."]


def test_numbers_references_and_formulas_count_once() -> None:
    source = (
        "It is \\rep{nw-w1:2025} in Section~\\ref{sec:results}, where $W_1$ and "
        "$\\kappa = 5$ apply.\n\\begin{equation}\nW_1(F, G) = \\int_0^1 x\\, du\n"
        "\\end{equation}"
    )
    assert printed_words(source, {}) == [
        "It",
        "is",
        "0",
        "in",
        "Section",
        "0,",
        "where",
        "X",
        "and",
        "X",
        "apply.",
        "X",
    ]


def test_a_citation_counts_two_words_for_each_work() -> None:
    one = printed_words("As shown \\citep{rubin1987multiple}.", {})
    two = printed_words(
        "As shown \\citep{rubin1987multiple, little2002statistical}.", {}
    )
    assert len(one) == 2 + 2
    assert len(two) == 2 + 4


def test_the_abstract_count_leaves_out_its_heading_and_keywords() -> None:
    source = (
        "\\section*{Abstract}\n\nWe present \\populacefit{} here.\n\n"
        "\\vspace{1em}\n\\noindent\\textbf{Keywords:} imputation, survey weights\n"
    )
    assert abstract_words(source, NAMES) == ["We", "present", "microcosm-fit", "here."]
    assert len(printed_words(source, NAMES)) == 1 + 4 + 4


def test_name_macros_are_read_from_the_macro_file() -> None:
    names = name_macros((PAPER / "macros.tex").read_text())
    assert names["populacefit"] == "microcosm-fit"
    assert names["scf"] == "SCF"
    assert "todo" not in names  # takes an argument, so it is not a name


def test_every_section_of_the_manuscript_is_counted() -> None:
    sections = manuscript_sections(PAPER)
    assert sections[0] == "abstract"
    assert {"appendix_scf2025", "appendix_conditional", "disclosures"} <= set(sections)
    assert set(sections) == {path.stem for path in (PAPER / "sections").glob("*.tex")}
    assert list(count_manuscript(PAPER)) == sections


def test_the_manuscript_is_within_the_journal_limits() -> None:
    """Under 15,000 words with the appendices, and an abstract of at most 250."""
    assert sum(count_manuscript(PAPER).values()) < ARTICLE_LIMIT
    assert count_abstract(PAPER) <= ABSTRACT_LIMIT


def test_the_command_prints_each_section_and_the_total(capsys) -> None:
    assert run_words(PAPER) == 0
    out = capsys.readouterr().out
    assert "results" in out and "total" in out and "abstract body" in out
