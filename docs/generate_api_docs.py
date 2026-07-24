"""Generate the project API documentation, pydoc pages, HTML, and PDF.

Run from any directory with the project virtual environment::

    .venv/bin/python docs/generate_api_docs.py

The script imports the same modules that users import, so an import failure is
treated as a documentation build failure instead of producing incomplete API
pages silently.
"""

from __future__ import annotations

import html
import importlib
import inspect
import os
from pathlib import Path
import pkgutil
import pydoc
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
PYDOC_DIR = DOCS_DIR / "pydoc"
SOURCE = DOCS_DIR / "api_reference.md"
HTML_OUTPUT = DOCS_DIR / "api_reference.html"
PDF_OUTPUT = DOCS_DIR / "api_reference.pdf"
PROLOG_MANUAL_SOURCE = DOCS_DIR / "prolog_zelda_environment.md"
PROLOG_MANUAL_HTML_OUTPUT = DOCS_DIR / "prolog_zelda_environment.html"
PROLOG_REFERENCE_SOURCE = DOCS_DIR / "prolog_predicate_reference.md"
PROLOG_REFERENCE_HTML_OUTPUT = DOCS_DIR / "prolog_predicate_reference.html"
NEURO_PREDICATE_TEMPLATE_SOURCE = DOCS_DIR / "neurosymbolic_predicate_template.md"
NEURO_PREDICATE_TEMPLATE_HTML_OUTPUT = (
    DOCS_DIR / "neurosymbolic_predicate_template.html"
)
PACKAGE_ROOTS = ("neurosymbolic", "zelda_env", "training.dreamerv3_tail_cave_r2")
EXTRA_MODULES = (
    "examples.manual_debug_viewer",
    "examples.neurosymbolic_predicate_template",
    "examples.random_agent",
)
HTML_REFERENCE_LINKS = {
    "api_reference.md": "api_reference.html",
    "neurosymbolic_predicate_template.md": "neurosymbolic_predicate_template.html",
    "prolog_predicate_reference.md": "prolog_predicate_reference.html",
    "prolog_zelda_environment.md": "prolog_zelda_environment.html",
}


def discover_modules() -> list[str]:
    """Return every importable project module included in the pydoc build."""

    names: set[str] = set(EXTRA_MODULES)
    for root_name in PACKAGE_ROOTS:
        root = importlib.import_module(root_name)
        names.add(root_name)
        names.update(
            module.name
            for module in pkgutil.walk_packages(root.__path__, root_name + ".")
        )
    return sorted(names)


def build_pydoc_pages(module_names: list[str]) -> None:
    """Write standard-library pydoc HTML for all selected modules."""

    PYDOC_DIR.mkdir(parents=True, exist_ok=True)
    for stale_page in PYDOC_DIR.glob("*.html"):
        stale_page.unlink()

    previous_directory = Path.cwd()
    try:
        os.chdir(PYDOC_DIR)
        for module_name in module_names:
            pydoc.writedoc(module_name)
    finally:
        os.chdir(previous_directory)

    # pydoc emits indentation-only separator lines for decorated dataclasses.
    # Normalize generated pages so repository whitespace checks stay clean.
    for page in PYDOC_DIR.glob("*.html"):
        source = page.read_text(encoding="utf-8")
        normalized = "\n".join(line.rstrip() for line in source.splitlines()) + "\n"
        page.write_text(normalized, encoding="utf-8")

    rows = []
    for module_name in module_names:
        module = importlib.import_module(module_name)
        summary = inspect.getdoc(module) or "No module summary."
        summary = summary.splitlines()[0]
        source = Path(module.__file__).resolve().relative_to(PROJECT_ROOT)
        rows.append(
            "<tr>"
            f'<td><a href="{html.escape(module_name)}.html"><code>{html.escape(module_name)}</code></a></td>'
            f"<td>{html.escape(summary)}</td>"
            f'<td><a href="../../{html.escape(source.as_posix())}"><code>{html.escape(source.as_posix())}</code></a></td>'
            "</tr>"
        )
    index = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Zelda RL pydoc index</title>
<style>
body {{ max-width: 1180px; margin: 2rem auto; padding: 0 1rem; font: 16px/1.5 system-ui, sans-serif; color: #17212b; }}
h1 {{ color: #174f42; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: .6rem; border: 1px solid #b9c7c2; text-align: left; vertical-align: top; }}
th {{ background: #e4f0ec; }}
tr:nth-child(even) {{ background: #f7faf9; }}
code {{ color: #754500; }}
.links a {{ margin-right: 1rem; }}
</style>
</head>
<body>
<h1>Zelda RL generated pydoc</h1>
<p>Standard-library pydoc pages generated from the checked-out Python modules.</p>
<p class="links"><a href="../api_reference.html">Python API reference</a><a href="../api_reference.pdf">PDF reference</a><a href="../prolog_zelda_environment.html">Prolog user manual</a><a href="../prolog_predicate_reference.html">Prolog predicate reference</a><a href="../neurosymbolic_predicate_template.html">Neuro-predicate template</a><a href="../../README.md">Project README</a></p>
<table><thead><tr><th>Module</th><th>Purpose</th><th>Source</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</body></html>
"""
    (PYDOC_DIR / "index.html").write_text(index, encoding="utf-8")


def run_pandoc(
    source: Path,
    output: Path,
    title: str,
    *extra_args: str,
) -> None:
    """Convert one checked-in Markdown reference with the system Pandoc."""

    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError("pandoc is required to generate HTML/PDF documentation")
    subprocess.run(
        [
            pandoc,
            source.name,
            "--standalone",
            "--toc",
            "--number-sections",
            "--highlight-style=tango",
            "--metadata",
            f"title={title}",
            "--output",
            output.name,
            *extra_args,
        ],
        cwd=DOCS_DIR,
        check=True,
    )
    if output.suffix == ".html":
        rewrite_html_reference_links(output)


def rewrite_html_reference_links(output: Path) -> None:
    """Point generated-site links at generated HTML companion pages."""

    source = output.read_text(encoding="utf-8")
    for markdown_name, html_name in HTML_REFERENCE_LINKS.items():
        source = source.replace(f'href="{markdown_name}"', f'href="{html_name}"')
    normalized = "\n".join(line.rstrip() for line in source.splitlines()) + "\n"
    output.write_text(normalized, encoding="utf-8")


def run_md2html(source: Path, output: Path, title: str) -> None:
    """Build a styled HTML manual when Pandoc is unavailable."""

    md2html = shutil.which("md2html")
    if md2html is None:
        raise RuntimeError(
            "pandoc or md2html is required to generate HTML documentation"
        )
    subprocess.run(
        [
            md2html,
            "--github",
            "--full-html",
            f"--html-title={title}",
            "--html-css=reference.css",
            f"--output={output.name}",
            source.name,
        ],
        cwd=DOCS_DIR,
        check=True,
    )
    rewrite_html_reference_links(output)


def run_companion_html(source: Path, output: Path, title: str) -> None:
    """Build companion HTML with stable md2html styling when available."""

    if shutil.which("md2html") is not None:
        run_md2html(source, output, title)
    else:
        run_pandoc(source, output, title, "--embed-resources")


def main() -> int:
    """Build all documentation outputs and return a process exit status."""

    sys.path.insert(0, str(PROJECT_ROOT))
    module_names = discover_modules()
    build_pydoc_pages(module_names)
    if shutil.which("pandoc") is not None:
        run_pandoc(
            SOURCE,
            HTML_OUTPUT,
            "Zelda RL and Neuro-Symbolic Python API Reference",
            "--embed-resources",
        )
        run_pandoc(
            SOURCE,
            PDF_OUTPUT,
            "Zelda RL and Neuro-Symbolic Python API Reference",
            "--pdf-engine=xelatex",
            "--variable=geometry:margin=18mm",
            "--variable=fontsize:10pt",
            "--variable=mainfont:Liberation Serif",
            "--variable=sansfont:Adwaita Sans",
            "--variable=monofont:Adwaita Mono",
            "--variable=colorlinks:true",
            "--variable=linkcolor:blue",
            "--variable=urlcolor:blue",
        )
        run_companion_html(
            PROLOG_MANUAL_SOURCE,
            PROLOG_MANUAL_HTML_OUTPUT,
            "Prolog Zelda Environment Manual",
        )
        run_companion_html(
            PROLOG_REFERENCE_SOURCE,
            PROLOG_REFERENCE_HTML_OUTPUT,
            "Prolog Zelda Predicate Reference",
        )
        run_companion_html(
            NEURO_PREDICATE_TEMPLATE_SOURCE,
            NEURO_PREDICATE_TEMPLATE_HTML_OUTPUT,
            "Neuro-Symbolic Predicate Development Template",
        )
    else:
        if not HTML_OUTPUT.exists() or not PDF_OUTPUT.exists():
            raise RuntimeError(
                "pandoc is required for the narrative Python HTML/PDF reference"
            )
        run_md2html(
            PROLOG_MANUAL_SOURCE,
            PROLOG_MANUAL_HTML_OUTPUT,
            "Prolog Zelda Environment Manual",
        )
        run_md2html(
            PROLOG_REFERENCE_SOURCE,
            PROLOG_REFERENCE_HTML_OUTPUT,
            "Prolog Zelda Predicate Reference",
        )
        run_md2html(
            NEURO_PREDICATE_TEMPLATE_SOURCE,
            NEURO_PREDICATE_TEMPLATE_HTML_OUTPUT,
            "Neuro-Symbolic Predicate Development Template",
        )
        print("Pandoc unavailable; preserved existing Python HTML/PDF references")
    print(f"Generated {len(module_names)} module pages in {PYDOC_DIR}")
    print(f"Generated {HTML_OUTPUT}")
    print(f"Generated {PDF_OUTPUT}")
    print(f"Generated {PROLOG_MANUAL_HTML_OUTPUT}")
    print(f"Generated {PROLOG_REFERENCE_HTML_OUTPUT}")
    print(f"Generated {NEURO_PREDICATE_TEMPLATE_HTML_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
