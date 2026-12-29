# Contributing to SNCosmo

Contributions are welcome. SNCosmo has very little maintainer time, so please make your change easy to check. For setup, git and testing instructions, see the [documentation](https://sncosmo.readthedocs.io/en/stable/contributing.html).

## Pull requests

1. **Show that your change works with a test.** At least one test, new or existing, must fail on `master` and pass with your change. Your change must not break any other tests. This is checked automatically.
2. **Keep each PR to one change**, and describe what it actually does.
3. **Reply to review comments.**

You don't need a test if you only change documentation, CI or tooling, docstrings, comments or formatting, or the built-in filters and models in `builtins.py` and `bandpasses.py`.

Passing the checks doesn't guarantee that a PR will be merged.

## Who to contact

@benjaminrose tracks pull requests. Tag him in a comment on your PR if:

- your change can't have a test (say why)
- a check failed for a reason unrelated to your change (say which check)
- you'd like a closed PR reopened

## Inactive pull requests

A PR is closed after 21 days without a push or comment from its author if it fails the new-tests check or a maintainer has requested changes. This includes PRs waiting on an exception that hasn't been granted.

You're welcome to come back to it later. Either open a new PR that links to the old one, or ask for the old one to be reopened. Ask before you rebase or force-push, because GitHub can't reopen a PR after that.

## Using AI tools

AI help is fine. You are responsible for what you submit: understand the change, run the tests, and answer questions about it yourself. We may close PRs and issues without a detailed review if they appear to be unreviewed AI output or don't do what they say.

## Bugs, questions and ideas

Issues are for bugs. Include a short script that reproduces the problem, the full error or wrong output, and your SNCosmo and Python versions. Run the script before you submit it to confirm that it fails. For a documentation error, link to the page instead.

Please use [Discussions](https://github.com/sncosmo/sncosmo/discussions) for questions, support and feature ideas. We may close or move issues that don't follow this.
