# Contributing to LipiGrade

Thank you for helping improve `indicread`, the benchmark data, and the human-rating protocol. Small, focused pull requests are easiest to review.

## Set up

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Checks

Run the unit tests and the release audit before opening a pull request:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m indicread.cli audit --release
```

The audit should finish with zero errors and zero warnings for the checked corpus files.

## Data, privacy and licensing

- Never add DIKSHA, copyrighted NCERT, state-board textbook, or other restricted textbook files.
- Do not commit names, email addresses, contact details, or other personally identifiable information from rater sheets.
- Keep code under the MIT license and preserve each dataset's upstream license and attribution.
- Keep generated caches, virtual environments, and local reports out of commits.

## Good first contributions

- Improve CLI messages or tests.
- Add focused tests for a script, language, or edge case.
- Review script-segmentation vectors with evidence from a native speaker.
- Improve documentation without changing the benchmark data.

## Pull requests

Keep one topic per pull request. Explain the user-facing effect, list the checks you ran, and call out any dataset or license impact. Please use the pull request checklist and link the related issue.
