# Code and data from others

**Part of the program at run time** (exact versions with fingerprints in `requirements.lock`): numpy, scipy, scikit-learn, pyarrow, PyYAML, requests, threadpoolctl and
what they need. All have permissive licences according to their packages.

**Typeface:** Anek Latin by Ek Type, SIL Open Font Licence 1.1, unchanged (`src/truthchecker/app/web/anek.woff2`, licence beside it).

**Only for tests,** not part of the program and not needed to run it: pytest, hypothesis, pandas, ruff, mypy and **backtesting.py (AGPL-3.0)**. The last one is
used in `tests/test_outside_engine.py` as an independent check of the engine. Nothing of it was copied.

**No code of other trading programs was copied.**

**Prices** come from the public candle pages of Upstox. They are for private use, are not part of this repository, and no login is involved.

Rule for the future: code from elsewhere is untrusted. Fix the version, read it, and only then run it, never with passwords present.
