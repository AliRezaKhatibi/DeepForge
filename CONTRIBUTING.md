# Contributing

1. Create a focused branch and describe the problem being solved.
2. Install the development dependencies with `python -m pip install -e '.[dev]'`.
3. Add deterministic tests that do not require network access or private datasets.
4. Run `python -m pytest -q` and update documentation for behavior changes.
5. Open a pull request describing what changed, validation performed, and known limitations.

Do not upload credentials, personal data, patient identifiers, or datasets without permission. Disclose AI assistance when it materially contributes to a change, and review and understand all submitted code.

## Optional interfaces and smoke checks

The development extra supplies pytest and Pillow. Features that require PyTorch, system resource monitoring, IPython or widgets have separate extras declared in [pyproject.toml](pyproject.toml). Install only the extras needed for the feature under test, for example `python -m pip install -e '.[dev,interactive]'` for notebook-widget work.

For CLI changes, verify the installed entry point with `deepforge --help` in the same environment. A successful help command is an import/entry-point smoke check, not a substitute for feature tests. For desktop changes, report whether a graphical display was available and distinguish a headless test from a real desktop interaction.
