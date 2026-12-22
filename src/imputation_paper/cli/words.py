"""``imp words``: count the manuscript's words as the journal counts them.

The International Journal of Microsimulation asks for research articles of
under 15,000 words, "excluding tables, figures, algorithms, and references,
but including appendixes", and for an abstract of at most 250 words.

The count here is of the words a reader sees in the PDF, taken from the
section sources the manuscript index inputs:

* tables and figures are left out with their titles and notes;
* the reference list is not in the section sources, so it is not counted;
* headings, run-in paragraph labels, footnotes, the keywords, the statements
  after the conclusion, and both appendices are counted;
* a product name written as a macro counts as the name it prints;
* a generated number, a cross-reference and a formula count as one word each;
* a citation counts as two words for each work it names, an author and a
  year.

The count is a little above what the journal's rule needs, because the rule
does not say whether the abstract and the statements count, and both are in.
"""

from __future__ import annotations

import re
from pathlib import Path

#: The journal's limits: the article is under the first, the abstract at most
#: the second.
ARTICLE_LIMIT = 15_000
ABSTRACT_LIMIT = 250

#: Float macros of ``paper/ijm.sty``, with their number of arguments.
_FLOAT_MACROS = {
    "\\landscapefloat": 5,
    "\\landscapelongtable": 4,
    "\\portraitfloat": 5,
}
_FLOAT_ENVIRONMENTS = ("table", "figure", "algorithm", "longtable")


def _drop_macro(text: str, name: str, n_args: int) -> str:
    """Remove every call of a macro, with its brace-delimited arguments."""
    out, i = [], 0
    while True:
        j = text.find(name + "{", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        k = j + len(name)
        for _ in range(n_args):
            while text[k] in " \n":
                k += 1
            if text[k] != "{":
                raise ValueError(f"{name} has fewer than {n_args} arguments")
            depth = 0
            while True:
                if text[k] == "\\":
                    k += 2
                    continue
                depth += text[k] == "{"
                depth -= text[k] == "}"
                k += 1
                if depth == 0:
                    break
        i = k


def name_macros(macros: str) -> dict[str, str]:
    r"""The macros of ``paper/macros.tex`` that print a plain name.

    ``\newcommand{\scf}{SCF}`` gives ``{"scf": "SCF"}``. A macro that takes
    arguments or prints other commands is not a name and is left out.
    """
    found = re.findall(r"(?m)^\\newcommand\{\\([A-Za-z]+)\}\{([^\\{}#]+)\}", macros)
    return dict(found)


def printed_words(source: str, names: dict[str, str]) -> list[str]:
    """The words a section source prints, floats and comments left out."""
    text = re.sub(r"(?m)(?<!\\)%.*$", "", source)
    for macro, n_args in _FLOAT_MACROS.items():
        text = _drop_macro(text, macro, n_args)
    for env in _FLOAT_ENVIRONMENTS:
        text = re.sub(
            rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", text, flags=re.S
        )
    text = re.sub(
        r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " X ", text, flags=re.S
    )
    text = re.sub(r"\\(input|label|vspace|hspace)\{[^}]*\}", " ", text)
    text = re.sub(r"\\(begin|end)\{[^}]*\}", " ", text)
    text = re.sub(
        r"\\cite[pt]?\{([^}]*)\}",
        lambda match: " Author 2000" * len(match.group(1).split(",")) + " ",
        text,
    )
    text = re.sub(r"\\(rep|ref)\{[^}]*\}", "0", text)
    for macro, name in sorted(names.items(), key=lambda item: -len(item[0])):
        text = re.sub(rf"\\{macro}\{{\}}", lambda _match, name=name: name, text)
    # an escaped sign prints with the word it is in
    text = re.sub(r"\\([$%&_#])", "", text)
    text = re.sub(r"\$[^$]*\$", " X ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    text = re.sub(r"[{}~]", " ", text)
    return [token for token in text.split() if re.search(r"[A-Za-z0-9]", token)]


def abstract_words(source: str, names: dict[str, str]) -> list[str]:
    """The abstract's own words, without its heading and its keywords."""
    body = source.split("\\vspace")[0]
    body = re.sub(r"\\section\*?\{[^}]*\}", " ", body)
    return printed_words(body, names)


def manuscript_sections(paper: Path) -> list[str]:
    """The section files the manuscript index inputs, in its order."""
    index = (paper / "index.qmd").read_text()
    return re.findall(r"(?m)^\\input\{sections/([A-Za-z0-9_]+)\}", index)


def count_manuscript(paper: Path) -> dict[str, int]:
    """Words printed by each section of the manuscript, in its order."""
    names = name_macros((paper / "macros.tex").read_text())
    return {
        section: len(
            printed_words((paper / "sections" / f"{section}.tex").read_text(), names)
        )
        for section in manuscript_sections(paper)
    }


def count_abstract(paper: Path) -> int:
    """Words in the abstract's body."""
    names = name_macros((paper / "macros.tex").read_text())
    return len(abstract_words((paper / "sections" / "abstract.tex").read_text(), names))


def run_words(paper: Path) -> int:
    """Print the count for each section, the total, and the abstract's."""
    counts = count_manuscript(paper)
    for section, words in counts.items():
        print(f"{words:>7,}  {section}")
    total = sum(counts.values())
    print(f"{total:>7,}  total (the journal asks for under {ARTICLE_LIMIT:,})")
    abstract = count_abstract(paper)
    print(f"{abstract:>7,}  abstract body (at most {ABSTRACT_LIMIT})")
    return 0
