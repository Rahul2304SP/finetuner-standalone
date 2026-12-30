# Contributing

Start with [the project map](AGENTS.md). The browser uses JavaScript modules and the API uses Node built-ins. Python trainers emit newline-delimited JSON.

1. Fork the repository, create a topic branch and use Node.js 20.19+ and Python 3.11+.
2. Run setup for your operating system. For the core checks, only Node is needed.
3. Run `node tests/test_reliability.mjs` and `node tests/test_optimise.mjs`. For training changes, also run `python tests/test_intelligence.py` and the relevant CPU tests listed in AGENTS.md with the training environment active.
4. Open a pull request with the problem, change and test results. Include a small synthetic reproduction or screenshot where it helps.

Use fictional documents and temporary directories. Keep private paths, datasets, logs, credentials, model files and third-party content out of commits and issue reports. Never start a real rental in tests. Preserve explicit rental approval, document exclusions and owner control over promotion.

Contributions are submitted under Apache-2.0. Please keep existing credit and attribution notices.
