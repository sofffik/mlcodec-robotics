# Contributing

**Report a bug.** Look into the [troubleshooting table](docs/guide.md#troubleshooting) first. Then open an issue with the versions of this package, LeRobot, Python and the operating system, the smallest example that shows
the problem and the whole error message. A value or pixel that does not come back exactly is always a bug.

**Change the code.** Talk about larger changes in an issue first. Contributions can only be accepted from people who agree in writing that the author may distribute them under this licence and under
commercial licences, see [LICENSE.md](LICENSE.md). Set-up, tests and the rules that must stay true are in [AGENTS.md](AGENTS.md).

A change is ready when the tests, `ruff check .`, `ruff format --check .` and `mypy` pass, and a new claim about speed or size has a script in `benchmarks/` and its raw output in `results/`.
