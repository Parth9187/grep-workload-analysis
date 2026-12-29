"""Read Bash actions from the pinned mini-SWE-agent trajectories."""

import argparse
import json
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass

from .download import COMMIT_SHA, REPOSITORY, download_agent_data

ROOT = f"{REPOSITORY.split('/')[-1]}-{COMMIT_SHA}"
MODEL = "deepseek/deepseek-chat"
AGENT_VERSION = "2.4.6"


@dataclass(frozen=True)
class AgentAction:
    """A command and its zero-based position in the original trajectory."""

    repo: str
    task_id: str
    message_index: int
    action_index: int
    command: str


def _iter_tasks(task_limit: int | None) -> Iterator[tuple[str, list]]:
    """Buffer selected files in archive order, then decode in config order."""
    if task_limit is not None and task_limit < 0:
        raise ValueError("Task limit must be nonnegative")

    config = f"{ROOT}/configs/instances-100.txt"
    with tarfile.open(download_agent_data(), "r|gz") as archive:
        for member in archive:
            if member.name == config and member.isfile():
                tasks = archive.extractfile(member).read().decode("utf-8").splitlines()
                break
        else:
            raise ValueError(f"Missing {config}")

        if len(tasks) != 100 or len(set(tasks)) != 100 or "" in tasks:
            raise ValueError(f"Expected 100 unique nonempty task IDs in {config}")
        selected = tasks[:task_limit]
        paths = {f"{ROOT}/data/runs/{task}/trajectory.json": task for task in selected}
        trajectories = {}
        for member in archive:
            if member.name in paths:
                task = paths[member.name]
                if not member.isfile() or task in trajectories:
                    raise ValueError(f"Invalid or duplicate trajectory for {task}")
                trajectories[task] = archive.extractfile(member).read()

    for task in selected:
        if task not in trajectories:
            raise ValueError(f"Missing trajectory for {task} after {config}")
        try:
            trajectory = json.loads(trajectories.pop(task))
            info = trajectory["info"]
            model = info["config"]["model"]["model_name"]
            version = info["mini_version"]
            messages = trajectory["messages"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{task}: malformed trajectory: {error}") from error
        if (model, version) != (MODEL, AGENT_VERSION):
            raise ValueError(
                f"{task}: expected {MODEL} / mini-SWE-agent {AGENT_VERSION}, "
                f"found {model!r} / {version!r}"
            )
        if not isinstance(messages, list):
            raise ValueError(f"{task}: expected a list of messages")
        yield task, messages


def _task_actions(task_id: str, messages: list) -> Iterator[AgentAction]:
    """Match assistant actions to calls within the same message."""
    repo, separator, issue = task_id.rpartition("-")
    if not repo or not separator or not issue.isdecimal():
        raise ValueError(f"Invalid task ID: {task_id}")

    for index, message in enumerate(messages):
        location = f"{task_id}, message {index}"
        try:
            if message["role"] != "assistant":
                continue
            actions = message.get("extra", {}).get("actions", [])
            calls = message.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(actions, list) or not isinstance(calls, list):
                raise ValueError("expected lists of actions and tool calls")

            remaining = {}
            for call in calls:
                call_id = call["id"]
                if not isinstance(call_id, str) or not call_id or call_id in remaining:
                    raise ValueError(f"invalid or duplicate call ID {call_id!r}")
                remaining[call_id] = call["function"]

            for action_index, action in enumerate(actions):
                location = f"{task_id}, message {index}, action {action_index}"
                call_id = action["tool_call_id"]
                if call_id not in remaining:
                    raise ValueError(f"unknown or reused call ID {call_id!r}")
                function = remaining.pop(call_id)
                if function["name"] != "bash":
                    raise ValueError(f"expected bash, found {function['name']!r}")
                command = action["command"]
                arguments = json.loads(function["arguments"])
                if not isinstance(command, str) or arguments["command"] != command:
                    raise ValueError(f"invalid or mismatched command for {call_id}")
                yield AgentAction(repo, task_id, index, action_index, command)

            if remaining:
                raise ValueError(f"calls without actions: {list(remaining)}")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"{location}: {error}") from error


def iter_agent_actions(task_limit: int | None = None) -> Iterator[AgentAction]:
    """Yield validated Bash actions in task, message, and action order."""
    for task_id, messages in _iter_tasks(task_limit):
        yield from _task_actions(task_id, messages)


def main() -> None:
    """Summarize selected tasks, including tasks with no actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Process the first N tasks")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")

    task_count = action_count = 0
    repositories = set()
    examples = []
    for task_id, messages in _iter_tasks(args.limit):
        task_count += 1
        repositories.add(task_id.rsplit("-", 1)[0])
        for action in _task_actions(task_id, messages):
            action_count += 1
            if len(examples) < 3:
                examples.append(action)

    print(f"Tasks processed: {task_count}")
    print(f"Distinct repositories: {len(repositories)}")
    print(f"Bash actions: {action_count}")
    print(f"Model: {MODEL}")
    print(f"mini-SWE-agent version: {AGENT_VERSION}")
    for example in examples:
        print(example)


if __name__ == "__main__":
    main()
