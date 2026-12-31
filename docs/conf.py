"""Sphinx configuration for the pipeline documentation.

The pages are plain Markdown parsed by MyST and rendered with the Furo
theme. See docs/requirements.txt for the pinned toolchain and
.readthedocs.yaml for how ReadTheDocs invokes this build.
"""

# -- Project information -----------------------------------------------------

# Define the project title shown across the documentation.
project = "Complete YOLO Classification Pipeline Launcher"
# Define the author credited on every page.
author = "Hossam Magdy Balaha"
# Define the copyright line carried by the documentation footer.
copyright = "Hossam Magdy Balaha — CC BY-NC 4.0"

# The version is NOT typed by hand — it is read from the repository's
# CITATION.cff (the same single source of truth the release workflow's
# tag gate follows).
# Import the regular expression module for the version extraction.
import re
# Import the path module for reading the citation file.
from pathlib import Path

# Resolve the repository root as the parent of the docs folder.
RepoRoot = Path(__file__).resolve().parent.parent

# Read the release version from the citation file with a guarded block.
try:
  # Read the full citation file text with the UTF-8 encoding.
  CffText = (RepoRoot / "CITATION.cff").read_text(encoding="utf-8")
  # Search the citation text for the version field.
  CffMatch = re.search(r'^version:\s*"?([^"\n]+)"?', CffText, re.M)
  # Extract the matched version or fall back to the empty string.
  CffVersion = CffMatch.group(1).strip() if (CffMatch) else ""
except Exception:
  # Fall back to the empty version when the citation file is unreadable.
  CffVersion = ""

# Define the short and full documentation versions.
version = CffVersion or "2027-01-01"
release = CffVersion or "2027-01-01"

# -- General configuration ---------------------------------------------------

# Register the Markdown parser and the mermaid diagram extension.
extensions = [
  "myst_parser",
  "sphinxcontrib.mermaid",
]

# Render ```mermaid fences as diagrams, not code blocks.
myst_fence_as_directive = ["mermaid"]

# -- Options for HTML output -------------------------------------------------

# Use the Furo theme.
html_theme = "furo"
# Never show the sourceline noise on the pages.
html_show_sourcelink = False
