"""Check that a change is covered by a test.

Passes if at least one test fails without the change and passes with it, and
no test passes without the change and fails with it. CONTRIBUTING.md has the
policy.

Usage: python .github/scripts/check_new_tests.py <base> <head>

Compares two commits, so commit your work first. Exits with an error only if
the comparison itself goes wrong, not if the change doesn't meet the rule.
"""
import ast
import io
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTACT = ("https://github.com/sncosmo/sncosmo/blob/master/CONTRIBUTING.md"
           "#who-to-contact")
TESTS = "sncosmo/tests/"

# The "Download all of the builtins" job already loads everything in these.
EXEMPT = ("sncosmo/builtins.py", "sncosmo/bandpasses.py")


def git(*args):
    """Run a git command in the repository and return its output as bytes."""
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          stdout=subprocess.PIPE).stdout


def strip_docstrings(source):
    """Return a dump of the syntax tree of ``source`` without docstrings."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                              ast.AsyncFunctionDef))
                and ast.get_docstring(node, clean=False) is not None):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def is_exempt(status, path, base, head):
    """Return whether a changed file can go without a test."""
    if not path.startswith("sncosmo/") or path.startswith(TESTS):
        return True
    if path in EXEMPT:
        return True
    if status != "M" or not path.endswith(".py"):
        return False
    try:
        return (strip_docstrings(git("show", f"{base}:{path}"))
                == strip_docstrings(git("show", f"{head}:{path}")))
    except (SyntaxError, ValueError):
        return False


def files_needing_test(base, head):
    """Return the changed files that aren't exempt."""
    fields = git("diff", "--name-status", "--no-renames", "-z", base,
                 head).decode().split("\0")
    return [path for status, path in zip(fields[::2], fields[1::2])
            if not is_exempt(status, path, base, head)]


def extract(commit, folder, *paths):
    """Write the files of a commit into a folder, over any already there."""
    archive = git("archive", "--format=tar", commit, *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")


def install(source, env):
    """Build and install the package in a new environment."""
    subprocess.run([sys.executable, "-m", "venv", env], check=True)
    python = env / ("Scripts" if os.name == "nt" else "bin") / "python"
    subprocess.run([python, "-m", "pip", "install", "--quiet",
                    f"{source}[test,all]"], check=True)
    return python


def run_tests(python, folder, *options):
    """Run the test suite, in full by default, and return its results.

    Returns
    -------
    results : dict
        Outcome of each test: "passed", "failed" or "skipped".
    broken : set
        Prefixes of the names of tests that couldn't be imported.
    """
    folder.mkdir(exist_ok=True)
    xml = folder / "results.xml"
    # Run outside the source tree, to test the installed package.
    code = subprocess.run([python, "-m", "pytest", "--pyargs", "sncosmo",
                           "--continue-on-collection-errors",
                           f"--junitxml={xml}", *options],
                          cwd=folder).returncode
    if code not in (0, 1):
        sys.exit(f"pytest stopped with exit status {code}")
    return read_results(xml)


def read_results(xml):
    """Read test outcomes from a JUnit XML file. See `run_tests`."""
    results, broken = {}, set()
    for case in ET.parse(xml).iter("testcase"):
        # Names include the path of the environment.
        module, name = (re.sub(r"^.*site-packages[./]", "", case.get(key))
                        for key in ("classname", "name"))
        failed = (case.find("failure") is not None
                  or case.find("error") is not None)
        if not module:
            # A module that fails to import has one entry, under its own name.
            # The name is empty if the whole package fails to import.
            if failed:
                broken.add(name + "." if name else "")
            continue
        test = f"{module}.{name}"
        if failed:
            results[test] = "failed"
        else:
            skipped = case.find("skipped") is not None
            results.setdefault(test, "skipped" if skipped else "passed")
    return results, broken


def compare(base, head):
    """Compare two sets of results.

    Returns
    -------
    caught, regressed : list of str
        Tests that only pass with the change, and that only pass without it.
    """
    def passes_only_in(one, other):
        results, broken = other
        return [test for test, outcome in one[0].items()
                if outcome == "passed"
                and (results.get(test) == "failed"
                     or any(test.startswith(name) for name in broken))]
    return passes_only_in(head, base), passes_only_in(base, head)


def report(verdict, reason, details=()):
    """Print the verdict and pass it to GitHub Actions if running there."""
    text = "\n".join([f"New-tests check: **{verdict}**. {reason}", "",
                      *(f"- `{line}`" for line in details)]) + "\n"
    print(text)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"verdict={verdict}\nreason={reason}\n")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)


def main(base, head):
    # Leave out anything added to master since the branch was made.
    base = git("merge-base", base, head).decode().strip()
    files = files_needing_test(base, head)
    if not files:
        return report("exempt", "No changed file needs a test.")
    print("Files that need a test:", *files, sep="\n  ", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp).resolve()
        extract(head, tmp / "head-source")
        extract(base, tmp / "base-source")
        extract(head, tmp / "base-source", TESTS)
        head_python = install(tmp / "head-source", tmp / "head-env")
        base_python = install(tmp / "base-source", tmp / "base-env")
        # Run the change first. Both runs share SNCosmo's data cache, so a
        # download that fails only in the second run can't look like a test
        # that catches a bug.
        head_results = run_tests(head_python, tmp / "head-run")
        base_results = run_tests(base_python, tmp / "base-run")
        caught, regressed = compare(base_results, head_results)
        if regressed:
            # A download may have failed in the first run only, so give the
            # change's failed tests a second try.
            results, broken = run_tests(head_python, tmp / "head-run",
                                        "--last-failed")
            head_results = {**head_results[0], **results}, broken
            caught, regressed = compare(base_results, head_results)

    if regressed:
        report("fail", f"{len(regressed)} test(s) pass on master but fail "
               f"with this change. Need help? See {CONTACT}", regressed)
    elif not caught:
        report("fail", "No test fails on master and passes with this change. "
               f"Need help? See {CONTACT}", files)
    else:
        report("pass", f"{len(caught)} test(s) fail on master and pass with "
               "this change.", caught)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
