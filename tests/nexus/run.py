"""Run the enterprise regression suites locally and compare JUnit results across merges."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Final
from xml.etree import ElementTree

HERE: Final = Path(__file__).resolve().parent
ROOT: Final = HERE.parents[1]
DASHBOARD: Final = ROOT / "litellm/ui/litellm-dashboard"
BASELINE_COUNTS: Final = {"unit": 2123, "integration": 63, "ui": 166}
SUITES: Final = tuple(BASELINE_COUNTS)
INHERIT: Final = ("HOME", "USER", "LANG", "TMPDIR", "TIKTOKEN_CACHE_DIR", "XDG_CACHE_HOME")
ENV: Final = {
    **{key: os.environ[key] for key in INHERIT if key in os.environ},
    "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
    "PYTHON_DOTENV_DISABLED": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "PRISMA_HIDE_UPDATE_MESSAGE": "1",
}


def postgres_bin() -> Path:
    if "PG_BIN" in os.environ:
        return Path(os.environ["PG_BIN"]).resolve()
    binary: Final = shutil.which("postgres")
    if binary:
        return Path(binary).parent
    for prefix in (Path("/opt/homebrew/opt"), Path("/usr/local/opt")):
        servers: Final = tuple(prefix.glob("postgresql@*/bin/postgres"))
        if len(servers) == 1:
            return servers[0].parent
    if shutil.which("pg_config"):
        return Path(subprocess.check_output(["pg_config", "--bindir"], text=True).strip())
    raise SystemExit("Set PG_BIN to the PostgreSQL server bin directory.")


@contextmanager
def isolated_database() -> Iterator[Mapping[str, str]]:
    binaries: Final = postgres_bin()
    if not (binaries / "postgres").is_file() or not shutil.which("redis-server"):
        raise SystemExit(
            "Install PostgreSQL server tools and redis-server. Set PG_BIN to the PostgreSQL bin directory."
        )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: Final = probe.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="nexus-pg-") as directory:
        password: Final = secrets.token_hex(24)
        data: Final = Path(directory) / "data"
        secret: Final = Path(directory) / "password"
        secret.write_text(password + "\n")
        db_env: Final = {
            **ENV,
            "PGHOST": "127.0.0.1",
            "PGPORT": str(port),
            "PGUSER": "nexus_test",
            "PGDATABASE": "postgres",
            "PGPASSWORD": password,
            "DATABASE_URL": f"postgresql://nexus_test:{password}@127.0.0.1:{port}/postgres",
        }
        subprocess.run(
            [
                binaries / "initdb",
                "-D",
                data,
                "-U",
                "nexus_test",
                "-A",
                "scram-sha-256",
                f"--pwfile={secret}",
                "--no-sync",
                "--no-locale",
                "-E",
                "UTF8",
            ],
            check=True,
            env=ENV,
            stdout=subprocess.DEVNULL,
        )
        control: Final = (binaries / "pg_ctl", "-D", data, "-w")
        subprocess.run(
            [*control, "-o", f"-h 127.0.0.1 -k '' -p {port}", "-l", Path(directory) / "server.log", "start"],
            check=True,
            env=ENV,
        )
        try:
            subprocess.run([binaries / "psql", "-X", "-c", "CREATE EXTENSION pgcrypto"], env=db_env, check=True)
            schema: Final = Path(directory) / "schema.prisma"
            shutil.copyfile(ROOT / "litellm/proxy/schema.prisma", schema)
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "prisma",
                    "db",
                    "push",
                    "--skip-generate",
                    "--schema",
                    schema,
                ],
                cwd=directory,
                env=db_env,
                check=True,
            )
            yield db_env
        finally:
            subprocess.run([*control, "-m", "fast", "stop"], env=ENV, check=True)


def run_suite(suite: str, report: Path) -> int:
    logging.info(f"\nRunning {suite}")
    directory: Final = DASHBOARD if suite == "ui" else ROOT
    selection: Final = "disclosure" if suite == "disclosure-full" else suite
    selections: Final = (HERE / f"{selection}.txt").read_text().splitlines()
    if not selections:
        raise SystemExit(f"Empty selection in {suite}.txt")
    for item in selections:
        if not (directory / item.partition("::")[0]).is_file():
            raise SystemExit(f"Missing test file in {suite}.txt — {item}")
    command: Final = (
        ("node_modules/.bin/vitest", "run", "--reporter=junit", f"--outputFile={report}", "--maxWorkers=2")
        if suite == "ui"
        else (
            sys.executable,
            "-I",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--tb=short",
            "--disable-warnings",
            f"--junitxml={report}",
        )
    )
    with isolated_database() if suite == "integration" else nullcontext(ENV) as env:
        options: Final = {"NEXUS_DISCLOSURE_FULL": "1"} if suite == "disclosure-full" else {}
        return subprocess.run([*command, *selections], cwd=directory, env={**env, **options}, check=False).returncode


def outcomes(path: Path) -> Mapping[str, str]:
    if not path.is_file():
        raise SystemExit(f"Missing JUnit report at {path}. Check the test command output.")
    cases: Final = ElementTree.parse(path).findall(".//testcase")
    if not cases:
        raise SystemExit(f"No test cases in {path}")
    statuses: Final = {
        f"{case.get('classname', '')}::{case.attrib['name']}": next(
            (tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed"
        )
        for case in cases
    }
    if len(statuses) != len(cases):
        raise SystemExit(f"Duplicate case names in {path}. Check the report before comparing.")
    return statuses


def case_id(name: str) -> str:
    module, _, title = name.partition("::")
    function, bracket, _ = title.partition("[")
    if function.isidentifier() and not bracket:
        return name
    group, separator, _ = title.partition(" > ")
    label: Final = function if function.isidentifier() else group if separator else "case"
    digest: Final = hashlib.sha256(title.encode()).hexdigest()[:24]
    return f"{module}::{label}[{digest}]"


def fixed_baseline(suite: str) -> frozenset[str]:
    path: Final = HERE / "baseline.json"
    if not path.is_file():
        raise SystemExit(f"Missing enterprise baseline at {path}")
    manifest: Final = json.loads(path.read_text(encoding="utf-8"))
    cases: Final = manifest["passed"][suite]
    expected: Final = frozenset(cases)
    if len(expected) != BASELINE_COUNTS[suite] or len(expected) != len(cases):
        raise SystemExit(f"Invalid {suite} case count or duplicate IDs in {path}")
    logging.info(f"Enterprise baseline {manifest['revision']} ({suite})")
    return expected


def check_baseline(suite: str, current: Mapping[str, str]) -> bool:
    expected: Final = fixed_baseline(suite)
    actual: Final = {case_id(name): status for name, status in current.items()}
    if len(actual) != len(current):
        raise SystemExit(f"Duplicate baseline IDs in {suite}")
    missing: Final = expected - actual.keys()
    added: Final = actual.keys() - expected
    passed: Final = sum(actual.get(key) == "passed" for key in expected)
    logging.info(f"  {passed}/{len(expected)} passed, {len(missing)} missing, {len(added)} added")
    for key in sorted(missing):
        logging.info(f"  passed -> missing  {key}")
    return passed == len(expected)


def summarize(report: Path, baseline: Path | None) -> bool:
    current: Final = outcomes(report)
    fixed_ok: Final = report.stem in ("smoke", "disclosure", "disclosure-full") or check_baseline(report.stem, current)
    prior: Final = outcomes(baseline / report.name) if baseline else {}
    missing: Final = prior.keys() - current.keys()
    passed: Final = sum(value == "passed" for value in current.values())
    comparison: Final = f", missing {len(missing)} vs {baseline}" if baseline else ""
    logging.info(f"{report.stem} passed {passed}/{len(current)}{comparison}")
    for name in sorted(current.keys() | prior.keys()):
        previous: Final = prior.get(name, "new")
        result: Final = current.get(name, "missing")
        if result != "passed" or previous not in ("passed", "new"):
            logging.info(f"  {previous} -> {result}  {name}" if baseline else f"  {result}  {name}")
    return fixed_ok and not missing and passed == len(current)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=("smoke", "disclosure", "disclosure-full", "disclosure-live", *SUITES, "all"),
        default="unit",
        nargs="?",
    )
    parser.add_argument("--out", type=Path, help="New directory for JUnit reports")
    parser.add_argument("--compare", type=Path, help="Also compare against a previous report directory")
    parser.add_argument("--regression", type=Path, help="Passed disclosure-full directory for live inference")
    parser.add_argument("--model", help="Live model on the local proxy at port 4000")
    args: Final = parser.parse_args()
    if args.suite == "disclosure-live":
        if not args.regression or not args.model or args.compare:
            parser.error("Live inference requires --regression and --model, without --compare.")
    elif args.regression or args.model:
        parser.error("Only disclosure-live accepts --regression and --model.")
    suites: Final = SUITES if args.suite == "all" else (args.suite,)
    if args.compare and not all((args.compare / f"{suite}.xml").is_file() for suite in suites):
        parser.error("The comparison directory must contain a JUnit report for every selected suite.")
    if args.out and args.out.exists():
        parser.error("Choose a new output directory to preserve previous reports.")
    if args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache: Final = ROOT / ".pytest_cache/nexus"
    cache.mkdir(parents=True, exist_ok=True)
    output: Final = args.out.resolve() if args.out else Path(tempfile.mkdtemp(dir=cache))
    commit: Final = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    changes: Final = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    (output / "revision.txt").write_text(f"{commit}\n{changes}")
    logging.info(f"Reports in {output}")
    if args.suite == "disclosure-live":
        return subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "tests.e2e.management.disclosure",
                str(args.regression.resolve()),
                str(output),
                args.model,
            ],
            cwd=ROOT,
            env=ENV,
            check=False,
        ).returncode
    results: Final = tuple((suite, run_suite(suite, output / f"{suite}.xml")) for suite in suites)
    summaries: Final = tuple(summarize(output / f"{suite}.xml", args.compare) for suite in suites)
    return 0 if all(summaries) and all(code == 0 for _, code in results) else 1


if __name__ == "__main__":
    sys.exit(main())
