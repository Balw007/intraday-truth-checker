# Security

## What this program cannot do
Place an order, log in anywhere, or hold a password or key. There is no code for it, and a test fails if somebody adds words of a trading interface
(`tests/test_layers.py`).

## What could go wrong, and what is done about it

| Threat | Protection | Test |
|---|---|---|
| A web page in the same browser talks to the program | Listens on 127.0.0.1 only; every request must name this address as host; changes need the right origin and JSON | `test_app.py::test_only_these_pages_may_talk_to_the_program` |
| Hostile text in a strategy or a note | Pages write text, never HTML; strict content policy; a saved report cannot be broken out of | `test_app.py::test_the_report_is_one_file_and_harmless` |
| A strategy file that runs code | Strategies are data in a language of its own; unknown words, objects, endless searches and files over 64 KB are refused | `test_rules.py` |
| A name that leads out of the folder | Share, strategy and experiment names are checked before they become file names; files are handed out by number only | `test_core.py`, `test_app.py::test_nothing_else_is_handed_out` |
| A wrong or malicious answer of the price service | Size, form, times and numbers are checked; nothing from it is run | `test_upstream.py` |
| Changed records | Each row holds the hash of the one before; fingerprints outside the folder, shared by all folders of the program on the PC; every start checks all rows | `test_records.py` |
| Changed packages | `requirements.lock` with fingerprints; pip refuses anything else | `setup_env.cmd` |
| Details of errors on a page | Logged, not shown | `test_app.py::test_an_unexpected_error_is_not_told_in_detail` |

## What is not protected
* **Whoever owns the PC can change anything,** and could rebuild the record from the start together with its second copy. The record shows accidents and hasty changes, not a
  determined forger.
* Other programs of the same Windows user can read the folder and the pages.
* `SEND_HELP.bat` packs logs, settings, own strategies and records. It sends nothing; look inside before you pass it on.
