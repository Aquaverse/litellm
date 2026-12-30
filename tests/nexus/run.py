"""Run the enterprise regression suites locally and compare JUnit results across merges."""

from __future__ import annotations

import argparse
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
SUITES: Final = ("unit", "integration", "ui")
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
    selections: Final = (HERE / f"{suite}.txt").read_text().splitlines()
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
        return subprocess.run([*command, *selections], cwd=directory, env=env, check=False).returncode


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


def summarize(report: Path, baseline: Path | None) -> bool:
    current: Final = outcomes(report)
    prior: Final = outcomes(baseline / report.name) if baseline else {}
    missing: Final = prior.keys() - current.keys()
    passed: Final = sum(value == "passed" for value in current.values())
    logging.info(f"{report.stem} passed {passed}/{len(current)}, missing {len(missing)}")
    for name in sorted(current.keys() | prior.keys()):
        previous: Final = prior.get(name, "new")
        result: Final = current.get(name, "missing")
        if result != "passed" or previous not in ("passed", "new"):
            logging.info(f"  {previous} -> {result}  {name}" if baseline else f"  {result}  {name}")
    return not missing and passed == len(current)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("smoke", *SUITES, "all"), default="unit", nargs="?")
    parser.add_argument("--out", type=Path, help="New directory for JUnit reports")
    parser.add_argument("--compare", type=Path, help="Previous report directory for the same suite")
    args: Final = parser.parse_args()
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
    results: Final = tuple((suite, run_suite(suite, output / f"{suite}.xml")) for suite in suites)
    summaries: Final = tuple(summarize(output / f"{suite}.xml", args.compare) for suite in suites)
    return 0 if all(summaries) and all(code == 0 for _, code in results) else 1


if __name__ == "__main__":
    sys.exit(main())
