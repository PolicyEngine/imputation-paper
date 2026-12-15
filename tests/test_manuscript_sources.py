"""Checks on the manuscript's Quarto source that need no TeX installation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "paper" / "index.qmd"
DISCLOSURES = ROOT / "paper" / "sections" / "disclosures.tex"


def markdown_lines(text: str) -> Iterator[tuple[int, str]]:
    """Numbered lines of a Quarto document that Pandoc reads as Markdown.

    Leaves out the YAML header and fenced blocks (raw LaTeX among them),
    where a percent sign keeps the meaning its own language gives it.
    """
    in_header = False
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if number == 1 and line.strip() == "---":
            in_header = True
            continue
        if in_header:
            in_header = line.strip() != "---"
            continue
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield number, line


def latex_comment_lines(text: str) -> list[tuple[int, str]]:
    return [
        (number, line)
        for number, line in markdown_lines(text)
        if line.lstrip().startswith("%")
    ]


def test_latex_comment_lines_are_found_only_where_pandoc_prints_them():
    text = "\n".join(
        [
            "---",
            "title: x",
            "% a percent sign inside the header is YAML's business",
            "---",
            "",
            "<!-- an HTML comment is dropped -->",
            "% printed in the PDF",
            "```{=latex}",
            "% a real comment inside raw LaTeX",
            "```",
            "  % also printed",
            r"\input{sections/abstract}",
        ]
    )
    assert latex_comment_lines(text) == [
        (7, "% printed in the PDF"),
        (11, "  % also printed"),
    ]


def test_manuscript_source_has_no_latex_comment_lines():
    # Pandoc reads index.qmd as Markdown, so a line that starts with "%" is
    # text: it is escaped and printed in the PDF. Comments in the Quarto
    # source are HTML comments; LaTeX comments belong in the .tex sections.
    assert latex_comment_lines(MANUSCRIPT.read_text()) == []


def test_availability_statement_quotes_the_registered_input_hashes():
    # The statement gives each input file's SHA-256 by its first eight
    # characters. Each prefix must belong to a hash the loaders register, so
    # the paper cannot name a file the repository does not record.
    import re

    from imputation_paper.data.cps import ASEC_BUNDLE_SHA256
    from imputation_paper.data.scf import KNOWN_EXTRACTS

    registered = [*ASEC_BUNDLE_SHA256.values(), *KNOWN_EXTRACTS]
    quoted = re.findall(r"\\texttt\{([0-9a-f]{8})\}", DISCLOSURES.read_text())
    assert len(quoted) == 4, quoted
    for prefix in quoted:
        assert any(digest.startswith(prefix) for digest in registered), prefix


def test_generative_ai_statement_and_methods_name_the_same_models():
    # The journal asks for a statement on the use of generative AI and for a
    # description in the Methods section with each model's name and version.
    # The two must name the same models.
    import re

    methods = (ROOT / "paper" / "sections" / "methodology.tex").read_text()
    statement = DISCLOSURES.read_text().split(
        r"\section*{Use of generative AI and AI-assisted technologies}"
    )
    assert len(statement) == 2
    paragraph = methods.split(r"\paragraph{Use of generative AI.}")
    assert len(paragraph) == 2

    def models(text: str) -> set[str]:
        flat = " ".join(text.split())
        found = set(re.findall(r"GPT-[0-9]+(?:\.[0-9]+)?", flat))
        for family, version in re.findall(
            r"Claude (Fable|Opus) ([0-9]+(?:\.[0-9]+)?)", flat
        ):
            found.add(f"Claude {family} {version}")
        return found

    named = models(statement[1])
    assert named == models(paragraph[1])
    assert len(named) == 5
    # The second provider's tools are named in both places as well.
    for text in (statement[1], paragraph[1]):
        flat = " ".join(text.split())
        assert "GPT-6.1 Sol (OpenAI)" in flat
        assert "OpenAI's Codex" in flat
    assert "full responsibility" in " ".join(statement[1].split())
