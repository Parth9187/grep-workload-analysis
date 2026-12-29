"""Leave-one-repository-out evaluation of exact grep option combinations."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from . import baseline, extract
from .download import PROJECT_ROOT
from .parse import GrepInvocation, Options, parse_bash

MODES = ("strict", "visible", "no_linuxgsm", "no_warnings", "distinct",
         "budget_two", "equal_budget")
STRATEGIES = ("two", "four", "script", "agent")


@dataclass(frozen=True)
class Record:
    workload: str
    repo: str
    call: GrepInvocation
    task_id: str | None = None
    path: str | None = None
    message_index: int | None = None
    action_index: int | None = None


def collect() -> tuple[dict[str, str], list[Record]]:
    """Keep the full task roster, even for trajectories without any actions."""
    tasks = {}
    records = []
    for task, messages in extract._iter_tasks(None):
        tasks[task] = task.rsplit("-", 1)[0]
        for action in extract._task_actions(task, messages):
            for call in parse_bash(action.command):
                records.append(Record("agent", action.repo, call, task_id=task,
                                      message_index=action.message_index,
                                      action_index=action.action_index))
    for item in baseline.iter_baseline_invocations():
        records.append(Record("script", item.repo, item.call, path=item.path))
    return tasks, records


def interpret(records: list[Record], mode: str) -> dict[int, Options | None]:
    """Use stable zero-based IDs into the original record list for every mode."""
    if mode not in MODES:
        raise ValueError(mode)
    result = {}
    for i, record in enumerate(records):
        if mode == "no_linuxgsm" and record.repo == "GameServerManagers/LinuxGSM":
            continue
        if mode == "no_warnings" and record.call.source_warning:
            continue
        options = record.call.visible if mode == "visible" else record.call.strict
        if mode == "distinct" and options is not None:
            options = tuple(sorted(set(options)))
        result[i] = options
    return result


def rank(counts: Counter, budget: int) -> dict[Options, int]:
    """Rank exact triples and quadruples by frequency, then tuple order."""
    eligible = [key for key in counts if 3 <= len(key) <= 4 and counts[key] > 0]
    ordered = sorted(eligible, key=lambda key: (-counts[key], key))
    return {key: counts[key] for key in ordered[:budget]}


def percent(n: int, d: int) -> str:
    return f"{100 * n / d:.4f}" if d else "NA"


def describe(mode, records, view, tasks):
    """Produce pooled and repository-specific distributions and frequencies."""
    distributions, combinations = [], []
    for workload in ("agent", "script"):
        repos = set(tasks.values()) if workload == "agent" else set(baseline.REVISIONS)
        if mode == "no_linuxgsm":
            repos.discard("GameServerManagers/LinuxGSM")
        groups = {repo: [] for repo in sorted(repos)}
        groups["ALL"] = []
        for i, options in view.items():
            record = records[i]
            if record.workload == workload:
                groups.setdefault(record.repo, []).append(options)
                groups["ALL"].append(options)
        for repo, values in groups.items():
            counts = Counter(x for x in values if x is not None)
            sizes = Counter(min(len(x), 5) for x in values if x is not None)
            total, retained = len(values), counts.total()
            high = sizes[3] + sizes[4] + sizes[5]
            group = dict(mode=mode, workload=workload, repo=repo)
            distributions.append(dict(
                **group, recognized=total, retained=retained, excluded=total-retained,
                excluded_pct=percent(total-retained, total), distinct=len(counts),
                **{f"n{k}": sizes[k] for k in range(5)}, n5plus=sizes[5],
                n3plus=high, n3plus_pct=percent(high, retained)))
            for options in sorted(counts, key=lambda x: (-counts[x], x)):
                combinations.append(dict(**group, options=json.dumps(options),
                                         frequency=counts[options]))
    return distributions, combinations


def decisions(options, script, agent):
    """One Boolean per strategy, with exact combination membership."""
    two = len(options) <= 2
    return dict(two=two, four=len(options) <= 4,
                script=two or options in script, agent=two or options in agent)


def cross_validate(mode, records, view, tasks):
    """Fit each fold independently and predict once per retained agent call."""
    groups = {repo: [] for repo in sorted(set(tasks.values()))}
    scripts = Counter()
    expected = set()
    for i, options in view.items():
        if options is None:
            continue
        record = records[i]
        if record.workload == "script":
            scripts[options] += 1
        else:
            if tasks[record.task_id] != record.repo:
                raise ValueError(f"Task repository mismatch at record {i}")
            groups[record.repo].append(i)
            expected.add(i)

    folds, predictions = [], []
    budget = 2 if mode == "budget_two" else 3
    for repo, test in groups.items():
        training = [i for other, ids in groups.items() if other != repo for i in ids]
        if any(records[i].repo == repo for i in training):
            raise AssertionError(f"Training leakage in {repo}")
        frequencies = Counter(view[i] for i in training)
        limit = budget
        if mode == "equal_budget":
            limit = min(budget, len(rank(scripts, budget)), len(rank(frequencies, budget)))
        script = rank(scripts, limit)
        agent = rank(frequencies, limit)
        fold = dict(mode=mode, repo=repo, train_calls=len(training), test_calls=len(test),
                    script_train_calls=scripts.total(), budget=limit)
        for name, selected in (("script", script), ("agent", agent)):
            if any(len(key) not in (3, 4) for key in selected):
                raise AssertionError(f"Ineligible selection in {repo}")
            fold[name + "_count"] = len(selected)
            fold[name + "_selection"] = json.dumps(list(selected.items()))
        covered = Counter()
        for i in test:
            flags = decisions(view[i], script, agent)
            if not all(flags["two"] <= flags[s] <= flags["four"] for s in ("script", "agent")):
                raise AssertionError(f"Invalid coverage at record {i}")
            predictions.append(dict(mode=mode, repo=repo, task_id=records[i].task_id,
                                    record_id=i, options=json.dumps(view[i]), **flags))
            covered.update(flags)
        folds.append({**fold, **{s: covered[s] for s in STRATEGIES}})
    if Counter(p["record_id"] for p in predictions) != Counter(expected):
        raise AssertionError(f"Missing or duplicate predictions in {mode}")
    return folds, predictions


def metrics(mode, predictions, tasks):
    """Pool held-out counts. A single miss disqualifies a retained task."""
    eligible = {p["task_id"] for p in predictions}
    totals = {s: sum(p[s] for p in predictions) for s in STRATEGIES}
    gap = totals["four"] - totals["two"]
    coverage, contributions = [], []
    for strategy, covered in totals.items():
        missed = {p["task_id"] for p in predictions if not p[strategy]}
        complete = len(eligible) - len(missed)
        gain = covered - totals["two"]
        if not 0 <= gain <= gap:
            raise AssertionError(f"Invalid recovery in {mode}, {strategy}")
        coverage.append(dict(
            mode=mode, strategy=strategy, covered=covered, calls=len(predictions),
            coverage_pct=percent(covered, len(predictions)), complete=complete,
            tasks=len(eligible), tasks_excluded=len(tasks)-len(eligible),
            task_pct=percent(complete, len(eligible)), gain=gain, gap=gap,
            recovery_pct=percent(gain, gap)))
        groups = defaultdict(Counter)
        for p in predictions:
            if not p["two"]:
                outcome = "added" if p[strategy] else "uncovered"
                groups[outcome, p["options"]][p["repo"]] += 1
        for (outcome, options), counts in sorted(groups.items()):
            contributions.append(dict(mode=mode, strategy=strategy, outcome=outcome,
                                      options=options, calls=counts.total(), repos=len(counts),
                                      by_repo=json.dumps(counts, sort_keys=True)))
    return coverage, contributions


def write_results(directory: Path, tasks: dict, records: list[Record]) -> None:
    """Keep raw command text local and out of every aggregate file."""
    local = directory / "local"
    local.mkdir(parents=True, exist_ok=True)
    with (local / "invocations.jsonl").open("w", encoding="utf-8") as output:
        for i, record in enumerate(records):
            row = asdict(record)
            row.update(row.pop("call"))
            print(json.dumps(dict(record_id=i, **row)), file=output)

    tables = defaultdict(list)
    summary = [f"Agent tasks {len(tasks)}, repositories {len(set(tasks.values()))}",
               "Percentages use retained calls and tasks with retained calls. NA = undefined.",
               "Selections are [option tuple, training frequency] pairs in folds.csv."]
    for mode in MODES:
        view = interpret(records, mode)
        distributions, combos = describe(mode, records, view, tasks)
        folds, predictions = cross_validate(mode, records, view, tasks)
        coverage, contributions = metrics(mode, predictions, tasks)
        tables["distributions"].extend(distributions)
        tables["combinations"].extend(combos)
        tables["folds"].extend(folds)
        tables["predictions"].extend(predictions)
        tables["coverage"].extend(coverage)
        tables["contributions"].extend(contributions)
        summary.append(f"\n[{mode}]")
        for d in distributions:
            if d["repo"] == "ALL":
                summary.append(f"{d['workload']} retained {d['retained']}/{d['recognized']}, "
                               f"distinct {d['distinct']}, 3+ {d['n3plus']} ({d['n3plus_pct']}%)")
        for row in coverage:
            ratios = []
            for label, n, d, pct in (("calls", "covered", "calls", "coverage_pct"),
                                     ("tasks", "complete", "tasks", "task_pct"),
                                     ("recovery", "gain", "gap", "recovery_pct")):
                value = row[pct] + "%" if row[d] else "NA"
                ratios.append(f"{label} {row[n]}/{row[d]} ({value})")
            summary.append(f"{row['strategy']} " + ", ".join(ratios))
        summary.append(f"Tasks excluded {coverage[0]['tasks_excluded']}")
    for name, rows in tables.items():
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
            if rows:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    text = "\n".join(summary) + "\n"
    (directory / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    write_results(PROJECT_ROOT / "results", *collect())
