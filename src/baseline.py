"""Collect static grep invocations from pinned shell script repositories."""

import re
import tarfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .download import DATA_DIR, download_archive
from .parse import GrepInvocation, _parse

REVISIONS = {
    "rvm/rvm": "6a988891757cfd25b906da712f302a7a3d21a7f6",
    "openstack/devstack": "353c3f9cb1e70929898116b0b6c0020c43d93aea",
    "RetroPie/RetroPie-Setup": "dc3cbfeceeea13b13875b63a0745c302ca66273e",
    "dokku/dokku": "c75fe998e25e7ac4a35c7b98f03ccc9cd6fa0021",
    "GameServerManagers/LinuxGSM": "dda4af8a0a3e1a63c15fd19010088b6e26904ae3",
}
MAX_BYTES = 2_000_000
SHEBANG = re.compile(
    rb"^#![ \t]*(?:/(?:usr/)?bin/|/usr/bin/env[ \t]+(?:-S[ \t]+)?)(?:ba)?sh(?:\s|$)"
)


@dataclass(frozen=True)
class ShellScript:
    repo: str
    path: str
    source: str
    decoding_issue: bool


@dataclass(frozen=True)
class BaselineInvocation:
    repo: str
    path: str
    call: GrepInvocation


def iter_scripts(repo: str, archive_path: Path) -> Iterator[ShellScript]:
    """Read eligible regular files in archive order, dropping the GitHub root."""
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not 0 < member.size <= MAX_BYTES:
                continue
            path = member.name.split("/", 1)[1]
            data = archive.extractfile(member).read()
            if b"\0" in data:
                continue
            if not path.endswith((".sh", ".bash")) and not SHEBANG.match(data):
                continue
            try:
                source = data.decode("utf-8")
                issue = False
            except UnicodeDecodeError:
                source = data.decode("utf-8", errors="replace")
                issue = True
            yield ShellScript(repo, path, source, issue)


def iter_baseline_scripts() -> Iterator[ShellScript]:
    """Download or reuse each pinned archive and stream its scripts."""
    for repo, revision in REVISIONS.items():
        name = f"{repo.replace('/', '--')}-{revision}.tar.gz"
        archive = download_archive(repo, revision, DATA_DIR / "baseline" / name)
        yield from iter_scripts(repo, archive)


def parse_script(script: ShellScript) -> tuple[list[BaselineInvocation], bool]:
    """Keep the file warning even if no direct grep call was recognized."""
    calls, warning = _parse(script.source)
    return [BaselineInvocation(script.repo, script.path, call) for call in calls], warning


def iter_baseline_invocations() -> Iterator[BaselineInvocation]:
    """Yield all recognized calls, including exclusions, with source locations."""
    for script in iter_baseline_scripts():
        records, _ = parse_script(script)
        yield from records


def report(repo: str, files: Counter, records: list[BaselineInvocation]) -> None:
    """Report counts with a separate retained denominator for each interpretation."""
    print(f"\n{repo}")
    print("Scripts:", files["scripts"], "with grep:", files["grep"],
          "parse warnings:", files["warnings"], "decoding issues:", files["decoding"])
    print("Direct invocations:", len(records))
    reasons = Counter(r.call.exclusion_reason for r in records if r.call.strict is None)
    print("Strict excluded:", reasons.total(), dict(reasons))
    for mode in ("strict", "visible"):
        counts = Counter()
        for record in records:
            options = getattr(record.call, mode)
            if options is not None:
                counts[len(options)] += 1
        retained = counts.total()
        high = sum(n for size, n in counts.items() if size >= 3)
        percent = f"{high / retained:.2%}" if retained else "n/a"
        print(mode, "retained:", retained, "distribution:", dict(sorted(counts.items())),
              "3+:", high, percent)


def main() -> None:
    """Collect each script once and separate the summary from diagnostics."""
    files = {repo: Counter() for repo in REVISIONS}
    records = {repo: [] for repo in REVISIONS}
    for script in iter_baseline_scripts():
        calls, warning = parse_script(script)
        totals = files[script.repo]
        totals["scripts"] += 1
        totals["grep"] += bool(calls)
        totals["warnings"] += warning
        totals["decoding"] += script.decoding_issue
        records[script.repo].extend(calls)

    print("\n=== Aggregate statistics ===")
    for repo in REVISIONS:
        report(repo, files[repo], records[repo])
    combined = [record for group in records.values() for record in group]
    report("Combined", sum(files.values(), Counter()), combined)

    print("\n=== Diagnostics: first strict exclusion per repository and reason ===")
    seen = set()
    for record in combined:
        call = record.call
        key = (record.repo, call.exclusion_reason)
        if call.strict is None and key not in seen:
            seen.add(key)
            print(f"{record.repo}/{record.path!r}:{call.line} {call.command!r}",
                  call.exclusion_reason, "visible:", call.visible)
    print("\n=== Diagnostics: all calls with 3+ options in either interpretation ===")
    for record in combined:
        call = record.call
        if len(call.strict or ()) >= 3 or len(call.visible or ()) >= 3:
            print(f"{record.repo}/{record.path!r}:{call.line} {call.command!r}",
                  "strict:", call.strict, "visible:", call.visible)


if __name__ == "__main__":
    main()
