# Asqav SDK Agent Rules

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, test commands, and pull request requirements.

## Release & Version Governance

Keep all five governed version files equal on every release:
- `typescript/package.json`
- `python/pyproject.toml`
- `python/src/asqav/__init__.py`
- `typescript/src/userAgent.ts`
- `CHANGELOG.md`

Rules:
- Published versions are immutable; never overwrite or re-tag an existing release.
- Default to a PATCH bump unless an explicit MINOR or MAJOR change is planned.
- Publish the PyPI (Python) and npm (TypeScript) halves together unless only one half changed.
- Install and smoke-test the exact would-be built artifact in a clean virtualenv before tagging.
- Licensing: keep Elastic License 2.0 (ELv2) / Apache-2.0 compatibility; add no copyleft (GPL/AGPL/LGPL) dependency.
