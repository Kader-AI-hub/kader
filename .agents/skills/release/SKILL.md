---
name: release
description: Prepare and execute a Python package release with verification steps. Use for releasing Python packages with uv and ruff.
argument-hint: "[version-override]"
user-invocable: true
disable-model-invocation: true
---

# Python Release Manager

Execute a complete pre-release workflow for Python packages using `uv` and `ruff`. This command verifies the package, calculates the next version from conventional commits, bumps `pyproject.toml` through a feature branch and PR, and tags the merged commit.

## Arguments

- `$ARGUMENTS` - Optional version override (e.g., `1.0.0`). If not provided, the version is calculated from conventional commits since the last tag.

## Workflow

Execute these steps in order. **Fail fast**: stop immediately if any verification step fails.

---

### Step 1: Pre-flight Checks

Run these checks and stop if any fail:

```bash
# Check current branch
git branch --show-current
```
- **Must be on `main` branch**. If not, stop and report: "Release must be run from the main branch. Currently on: {branch}"

```bash
# Check for uncommitted changes
git status --porcelain
```
- **Must have clean working directory**. If output is not empty, stop and report: "Working directory has uncommitted changes. Please commit or stash them first."

```bash
# Pull latest changes
git pull origin main
```
- Report any merge conflicts and stop if they occur.

---

### Step 2: Run Tests

Execute the test suite:

```bash
uv run pytest
```

- If tests fail, stop and report the failure output
- If tests pass, report: "All tests passed"

---

### Step 3: Run Linting

Execute linting checks:

```bash
uv run ruff check
```

```bash
uv run ruff format --check
```

- If either command fails, stop and report the issues
- If both pass, report: "Linting and formatting checks passed"

---

### Step 4: Verify Build

Build the package:

```bash
uv build
```

- If build fails, stop and report the error
- If build succeeds, report: "Package builds successfully"

---

### Step 5: Verify Version Consistency

The last git tag and the version in `pyproject.toml` must match before anything else happens.

```bash
# Last tag reachable from HEAD
git describe --tags --abbrev=0
```

```toml
# pyproject.toml
version = "2.14.5"
```

- Compare the tag **without** its leading `v` against the `pyproject.toml` value.
- **If they differ, stop** and report both values:

  ```
  Version mismatch: last tag is v2.14.4 but pyproject.toml says 2.14.5.
  Reconcile the tag and pyproject.toml before releasing.
  ```

- **If they match**, report: "Last tag {tag} and pyproject.toml agree at {version}"

---

### Step 6: Calculate Suggested Version

Read the conventional commits since the last tag:

```bash
git log {last_tag}..HEAD --pretty=format:"%s%n%b---"
```

Classify them, ignoring merge commits (subjects starting with `Merge `):

| Evidence in commits since last tag | Bump | Example |
|------------------------------------|------|---------|
| Breaking change: `type!:` subject, or a `BREAKING CHANGE:` / `BREAKING-CHANGE:` footer — and current version >= 1.0.0 | MAJOR | 2.14.5 → 3.0.0 |
| Breaking change — and current version < 1.0.0 | MINOR | 0.2.3 → 0.3.0 |
| Any `feat` commit | MINOR | 2.14.5 → 2.15.0 |
| Anything else (`fix`, `docs`, `chore`, `refactor`, `perf`, `test`, `build`, `ci`, `revert`) | PATCH | 2.14.5 → 2.14.6 |

Edge cases:

- **No commits since the last tag**: warn "No commits since {last_tag}. Are you sure you want to release?" and require confirmation before continuing.
- **Version override provided**: use `$ARGUMENTS` as the version instead of calculating it, but still report what the calculation would have suggested.
- **Version override that already exists as a tag**: stop and report "Tag v{$ARGUMENTS} already exists."

Report the evidence before asking anything:

```
- Found: {count} feat, {count} fix, {count} breaking, {count} other commits since {last_tag}
- Current version: {current}
- Suggested version: {suggested} ({bump_type} bump)
```

---

### Step 7: Confirm Version

Use AskUserQuestion to confirm the version:

```
Confirm version or provide override:
```

Options:
1. "Confirm {suggested}"
2. "Enter different version"
3. "Cancel release"

- If the user enters a different version, validate it is valid `MAJOR.MINOR.PATCH`, is not already tagged, and differs from the current version. Re-ask if it fails validation.
- If the user cancels, stop and report: "Release cancelled. Nothing was changed."

---

### Step 8: Bump the Version on a Feature Branch

Never commit on `main` — the version bump goes through a feature branch and PR.

```bash
# Still on main (Step 1 pulled it)
git checkout -b release/v{version}
```

Edit `pyproject.toml` so `version = "{version}"`, then:

```bash
git add pyproject.toml
git commit -m "chore(release): bump version to {version}"
git push -u origin release/v{version}
```

Open the pull request:

```bash
gh pr create --base main --head release/v{version} \
  --title "chore(release): v{version}" \
  --body "Bumps pyproject.toml to {version}. Merging this PR is required before tagging."
```

**STOP here and tell the user to merge the PR.** Do not tag an unmerged commit — the tag must point at a commit on `main` so the released source matches the tag.

Wait for the user to confirm the merge, then continue to Step 9.

---

### Step 9: Tag the Merged Commit

```bash
# Confirm the PR actually merged
gh pr view {pr_number} --json state,mergeCommit
```

- If the PR is not merged, stop and report its state.

```bash
git checkout main
git pull origin main
```

Guard against the merge landing a different version:

```bash
grep -m1 '^version = ' pyproject.toml
```

- If it does not equal `{version}`, stop and report the mismatch.

Create and push the annotated tag on `main`:

```bash
git tag -a v{version} -m "Release v{version}"
git push origin v{version}
```

Pushing the tag triggers `.github/workflows/release.yml`, which runs `uv build` and `uv publish` to PyPI.

#### Final Report

Report success with details:
```
Release v{version} completed successfully!

- Version bumped: pyproject.toml (merged via {pr_url})
- Tag created: v{version}
- Tag URL: {repository_url}/releases/tag/v{version}

Next steps:
- Watch the Release workflow publish to PyPI
- Verify the package version on PyPI matches {version}
```

---

## Error Recovery

If any step fails after Step 7 (version confirmation):

- Report which step failed and the error
- Provide commands to manually complete or rollback:

```bash
git checkout pyproject.toml          # Revert an uncommitted version bump
git checkout main                    # Leave the release branch
git branch -D release/v{version}     # Delete the local release branch
git push origin --delete release/v{version}   # Delete the remote release branch
git tag -d v{version}                # Delete local tag if created
git push origin :refs/tags/v{version}         # Delete remote tag if pushed
```

If the tag was already pushed, the Release workflow may already be publishing — check the Actions run before deleting the tag, and never delete a tag from PyPI history (yank the release instead).
