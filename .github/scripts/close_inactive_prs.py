"""Close pull requests whose author has been inactive for 21 days.

A PR is closed if it failed the new-tests check (Rule A) or a maintainer
requested changes (Rule B). CONTRIBUTING.md has the policy. Reads PRs through
the GitHub API only; never checks out or runs their code.

Only reports what it would do unless PR_AUTOCLOSE_LIVE is "true".
"""
import datetime
import json
import os
import subprocess
import sys

DAYS = 21
REPO = "sncosmo/sncosmo"
LABEL = "no-test-needed"

# Keep these in sync with .github/workflows/check_new_tests.yml.
CHECK_WORKFLOW = ".github/workflows/check_new_tests.yml"
CHECK_STEP = "Report the result"

COMMENT = (
    "Closing because {why} and there has been no push or comment from the "
    "author in 21 days. You’re welcome to come back to it: open a new PR that "
    "links to this one, or ask for this one to be reopened before you rebase "
    "or force-push. See [our contribution policy](https://github.com/sncosmo/"
    "sncosmo/blob/master/CONTRIBUTING.md#inactive-pull-requests)."
)
RULE_A = "the new-tests check failed"
RULE_B = "changes were requested"


def gh(*args):
    """Run a ``gh`` command and return its output."""
    return subprocess.run(["gh", *args], check=True, capture_output=True,
                          text=True).stdout


def get(path):
    """Get one object from the repository's API."""
    return json.loads(gh("api", f"repos/{REPO}/{path}"))


def get_list(path):
    """Get every item of a list from the repository's API."""
    pages = json.loads(gh("api", "--paginate", "--slurp",
                          f"repos/{REPO}/{path}?per_page=100"))
    return [item for page in pages for item in page]


def time(text):
    return datetime.datetime.fromisoformat(text)


def is_maintainer(login):
    # author_association can hide private organization members.
    permission = get(f"collaborators/{login}/permission")["permission"]
    return permission in ("admin", "write")


def failed_check(runs):
    """Return when the new-tests check failed, or None if it didn't.

    Reads the reporting step, because a run can also fail when an install
    breaks or when nobody approves a fork's workflows.
    """
    runs = [run for run in runs if run["path"] == CHECK_WORKFLOW]
    if not runs:
        return None
    newest = max(runs, key=lambda run: time(run["created_at"]))
    for job in get(f"actions/runs/{newest['id']}/jobs")["jobs"]:
        for step in job["steps"]:
            if step["name"] == CHECK_STEP and step["conclusion"] == "failure":
                return time(step["completed_at"])
    return None


def requested_changes(reviews):
    """Return the newest standing "Request changes" review, or None."""
    latest = {}
    for review in sorted(reviews, key=lambda r: r.get("submitted_at") or ""):
        if review["state"] in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            latest[review["user"]["login"]] = review
    standing = [review for login, review in latest.items()
                if review["state"] == "CHANGES_REQUESTED"
                and is_maintainer(login)]
    return max(standing, key=lambda r: time(r["submitted_at"]), default=None)


def examine(pr, now):
    """Decide whether to close a PR.

    Returns
    -------
    why : str or None
        ``RULE_A`` or ``RULE_B`` if the PR should be closed.
    reason : str
        Explanation for the report.
    """
    number, author = pr["number"], pr["user"]["login"]
    if pr["draft"]:
        return None, "draft"
    if is_maintainer(author):
        return None, "by a maintainer"

    reviews = get_list(f"pulls/{number}/reviews")
    replies = (get_list(f"issues/{number}/comments")
               + get_list(f"pulls/{number}/comments") + reviews)
    activity = [time(r.get("submitted_at") or r["created_at"])
                for r in replies if r["user"]["login"] == author]
    activity += [time(event["created_at"])
                 for event in get_list(f"issues/{number}/events")
                 if event["event"] in ("reopened", "head_ref_force_pushed")]

    # The first workflow run for a commit is created when it is pushed, even
    # if the run then waits for approval. Commit dates can be much older.
    sha = pr["head"]["sha"]
    runs = get(f"actions/runs?head_sha={sha}&per_page=100")["workflow_runs"]
    pushed = min((time(run["created_at"]) for run in runs), default=None)
    if pushed:
        activity.append(pushed)

    reasons = []
    failed = failed_check(runs)
    if not failed:
        reasons.append("no failed new-tests check")
    elif LABEL in [label["name"] for label in pr["labels"]]:
        reasons.append(f"check failed, but labeled {LABEL}")
    else:
        idle = (now - max(activity + [failed])).days
        if idle >= DAYS:
            return RULE_A, f"check failed, {idle} days without a response"
        reasons.append(f"check failed, day {idle} of {DAYS}")

    review = requested_changes(reviews)
    if not review:
        reasons.append("no changes requested")
    else:
        since = time(review["submitted_at"])
        # With merge conflicts there are no runs, so compare commits instead.
        new_commit = not pushed and review["commit_id"] != sha
        if new_commit or any(when > since for when in activity):
            reasons.append("author responded to requested changes")
        else:
            idle = (now - since).days
            if idle >= DAYS:
                return RULE_B, (f"changes requested, {idle} days without a "
                                "response")
            reasons.append(f"changes requested, day {idle} of {DAYS}")
    return None, "; ".join(reasons)


def main(now):
    """Examine every open PR, then close or report. Return an exit status."""
    live = os.environ.get("PR_AUTOCLOSE_LIVE") == "true"
    report = [f"Mode: {'live' if live else 'report only'}", "",
              "| PR | Status | Reason |", "| --- | --- | --- |"]
    errors = 0
    for pr in get_list("pulls"):
        number = pr["number"]
        try:
            why, reason = examine(pr, now)
            status = "open"
            if why:
                status = "would close"
                if live:
                    gh("pr", "close", str(number), "--repo", REPO,
                       "--comment", COMMENT.format(why=why))
                    status = "closed"
        except Exception as error:  # Never let one PR stop the others.
            errors += 1
            detail = getattr(error, "stderr", None) or repr(error)
            status, reason = "error", " ".join(detail.split())
            print(f"::error::PR {number}: {reason}")
        report.append(f"| #{number} | {status} | {reason} |")

    text = "\n".join(report) + "\n"
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(datetime.datetime.now(datetime.timezone.utc)))
