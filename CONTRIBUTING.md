# Contributing to WebNet v2

Thank you for your interest in contributing! 🎉

## ⚠️ Issue First — Always

**Before writing any code or opening a Pull Request, you MUST open an Issue first.**

This applies to:
- Bug fixes
- New features
- Refactors or architectural changes
- Documentation improvements

> PRs opened without a linked Issue will be **closed without review**.

## How to Contribute

### 1. Open an Issue

Go to [Issues](https://github.com/Rishisharma029/live-internet-neural-net/issues/new/choose) and pick a template:

- 🐛 **Bug Report** — something is broken
- 🚀 **Feature Request** — something you'd like added
- 🏗️ **Architecture Discussion** — design or structural change

Describe your intent clearly. Wait for a maintainer to comment before proceeding.

### 2. Fork & Branch

```bash
git clone https://github.com/Rishisharma029/live-internet-neural-net.git
cd live-internet-neural-net
git checkout -b fix/your-issue-123
# or
git checkout -b feat/your-feature-123
```

Branch naming convention:
- `fix/<issue-number>-short-description`
- `feat/<issue-number>-short-description`
- `docs/<issue-number>-short-description`

### 3. Make Changes

- Keep changes focused — one issue per PR
- Follow existing code style (PEP 8 for Python)
- Do not commit `.pt` checkpoints, `.db` files, `logs/`, or secrets (see `.gitignore`)
- Add comments for any non-obvious logic, especially in `brain_v2.py` or `lora_engine.py`

### 4. Test Your Changes

```bash
# Verify the server starts cleanly
python server_v2.py

# Check imports and basic health
python -c "import brain_v2, lora_engine, archive_db; print('OK')"
```

### 5. Open a Pull Request

- Reference your issue: `Closes #123` in the PR description
- Fill out the PR template completely
- The automated code review will run on your PR — fix any flagged issues before requesting human review

## Code Review

All PRs are automatically reviewed by **GitHub Actions** (flake8 linting + basic import checks).  
Human review is done by the maintainer [@Rishisharma029](https://github.com/Rishisharma029).

## Questions?

Open a [Discussion](https://github.com/Rishisharma029/live-internet-neural-net/discussions) or comment on the relevant Issue.
