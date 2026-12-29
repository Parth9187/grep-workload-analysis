"""Static Bash syntax and GNU grep option analysis. Never evaluate shell text."""

import argparse
from collections import Counter
from dataclasses import dataclass

import tree_sitter_bash
from tree_sitter import Language, Node, Parser

_PARSER = Parser(Language(tree_sitter_bash.language()))
Options = tuple[str, ...]


@dataclass(frozen=True)
class GrepInvocation:
    command: str
    line: int
    column: int
    strict: Options | None
    visible: Options | None
    exclusion_reason: str | None
    source_warning: bool


# Full GNU names only. No abbreviated long names, legacy or BSD-only flags.
_LONG = {
    "--extended-regexp": "-E", "--fixed-strings": "-F", "--basic-regexp": "-G",
    "--perl-regexp": "-P", "--regexp": "-e", "--file": "-f",
    "--ignore-case": "-i", "--invert-match": "-v", "--word-regexp": "-w",
    "--line-regexp": "-x", "--count": "-c", "--files-without-match": "-L",
    "--files-with-matches": "-l", "--max-count": "-m", "--only-matching": "-o",
    "--quiet": "-q", "--silent": "-q", "--no-messages": "-s",
    "--byte-offset": "-b", "--with-filename": "-H", "--no-filename": "-h",
    "--line-number": "-n", "--initial-tab": "-T", "--null": "-Z",
    "--after-context": "-A", "--before-context": "-B", "--context": "-C",
    "--text": "-a", "--devices": "-D", "--directories": "-d",
    "--recursive": "-r", "--dereference-recursive": "-R", "--binary": "-U",
    "--null-data": "-z", "--version": "-V", "--colour": "--color",
}
_SHORT = {option for option in _LONG.values() if len(option) == 2} | {"-I"}
_LONG_ONLY = {
    "--help", "--color", "--no-ignore-case", "--label", "--group-separator",
    "--no-group-separator", "--binary-files", "--exclude", "--exclude-from",
    "--exclude-dir", "--include", "--line-buffered",
}
_REQUIRED = {
    "-A", "-B", "-C", "-D", "-d", "-e", "-f", "-m", "--label",
    "--group-separator", "--binary-files", "--exclude", "--exclude-from",
    "--exclude-dir", "--include",
}


@dataclass(frozen=True)
class _Word:
    """Literal prefix up to the first expansion, plus shell cardinality uncertainty."""

    prefix: str
    dynamic: bool = False
    multiple: bool = False
    literal_after_expansion: bool = False


def _has_brace_list(node: Node) -> bool:
    """Look for unescaped { ... , ... } in unquoted word fragments only."""
    depth = 0
    comma = False
    for child in node.named_children:
        if child.type != "word":
            continue
        chars = iter(child.text.decode())
        for char in chars:
            if char == "\\":
                next(chars, None)
            elif char == "{":
                depth += 1
            elif depth and char == ",":
                comma = True
            elif depth and char == "}":
                if comma:
                    return True
                depth -= 1
    return False


def _word(node: Node, quoted: bool = False) -> _Word:
    """Remove static shell quoting without evaluating expansions."""
    text = node.text.decode()
    if node.type == "raw_string":
        return _Word(text[1:-1])
    if node.type in {"string", "concatenation", "command_name"}:
        prefix = ""
        dynamic = multiple = literal_after_expansion = False
        for child in node.named_children:
            part = _word(child, quoted or node.type == "string")
            if not dynamic:
                prefix += part.prefix
            elif part.prefix:
                literal_after_expansion = True
            literal_after_expansion |= part.literal_after_expansion
            dynamic |= part.dynamic
            multiple |= part.multiple
        if node.type == "concatenation" and not quoted and _has_brace_list(node):
            return _Word(prefix.partition("{")[0], True, True)
        return _Word(prefix, dynamic, multiple, literal_after_expansion)
    if node.type not in {"word", "number", "string_content"}:
        # Even double quotes cannot force "$@" or "${array[@]}" to one word.
        many = not quoted or text in {"$@", "${@}"} or "[@]" in text
        return _Word("", True, many)

    literal = ""
    chars = iter(text)
    for char in chars:
        if char == "\\":
            escaped = next(chars, "")
            if escaped == "\n":
                continue
            if quoted and escaped not in '\\"$`':
                literal += "\\"
            char = escaped
        elif not quoted and char in "*?[":
            # Treat attached file-selection globs as one explicit option.
            if not literal.startswith(("--include=", "--exclude=", "--exclude-dir=")):
                return _Word(literal, True, True)
        literal += char
    return _Word(literal)


def _check_value(option: str, word: _Word) -> None:
    """Reject visibly malformed numeric arguments without evaluating expansions."""
    if option in {"-A", "-B", "-C", "-m"} and not word.dynamic:
        if option == "-m" and word.prefix == "-1":
            return
        if not (word.prefix.isascii() and word.prefix.isdecimal()):
            raise ValueError(f"invalid numeric value for {option}")


def normalize_options(arguments: list[str | _Word], *, strict: bool = True) -> Options:
    """Normalize arguments excluding argv[0]. Raise ValueError on uncertainty.

    Strings represent literal argv elements. Visible mode assumes an unresolved
    operand occupies one slot. A partially dynamic option name is ambiguous.
    Check structure and numeric syntax, not regexes, modes or file existence.
    """
    options = []
    pending = None
    operands = False
    for index, argument in enumerate(arguments):
        word = _Word(argument) if isinstance(argument, str) else argument
        token = word.prefix
        if pending:
            if strict and word.multiple:
                raise ValueError("dynamic option value may split")
            _check_value(pending, word)
            pending = None
            continue
        if token == "--" and not word.dynamic:
            operands |= index + 1 < len(arguments)
            break
        if word.dynamic and strict and word.multiple:
            raise ValueError("dynamic argument may split or expand")
        if not token.startswith("-") or token == "-":
            if word.dynamic and token in {"", "-"}:
                if token == "-":
                    raise ValueError("dynamic option name")
                if strict:
                    raise ValueError("dynamic operand may introduce options")
            operands = True
            continue

        if token.startswith("--"):
            name, equals, value = token.partition("=")
            if word.dynamic and not equals:
                raise ValueError("dynamic option name")
            if name not in _LONG and name not in _LONG_ONLY:
                raise ValueError(f"unknown option {name}")
            option = _LONG.get(name, name)
            if option in _REQUIRED and not equals:
                pending = option
            if equals and option not in _REQUIRED and option != "--color":
                raise ValueError(f"unexpected value for {name}")
            if equals:
                _check_value(option, _Word(value, word.dynamic))
            options.append(option)
            continue

        if token[1:].isascii() and token[1:].isdigit() and not word.dynamic:
            options.append("-C")
            continue
        for position, letter in enumerate(token[1:], 1):
            option = "-" + letter
            if option == "-y":
                option = "-i"
            if option not in _SHORT:
                raise ValueError(f"unknown option {option}")
            options.append(option)
            if option in _REQUIRED:
                if position == len(token) - 1:
                    if not word.dynamic:
                        pending = option
                    elif strict and not word.literal_after_expansion:
                        # An empty expansion leaves the next argument as the value.
                        raise ValueError(f"attached value for {option} may be empty")
                else:
                    _check_value(option, _Word(token[position + 1:], word.dynamic))
                break
        else:
            if word.dynamic:
                raise ValueError("dynamic option name")

    if pending:
        raise ValueError(f"missing value for {pending}")
    if not operands and not {"-e", "-f", "-V", "--help"}.intersection(options):
        raise ValueError("missing search pattern")
    return tuple(sorted(options))


def _classify(arguments: list[_Word]) -> tuple[Options | None, Options | None, str | None]:
    try:
        visible = normalize_options(arguments, strict=False)
    except ValueError as error:
        return None, None, str(error)
    try:
        return normalize_options(arguments), visible, None
    except ValueError as error:
        return None, visible, str(error)


def _invocation(node: Node, warning: bool, data: bytes) -> GrepInvocation | None:
    name = node.child_by_field_name("name")
    if name is None:
        return None
    executable = _word(name)
    if executable.dynamic or executable.prefix.rsplit("/", 1)[-1] != "grep":
        return None

    args = list(node.children_by_field_name("argument"))
    # A trailing redirect may wrap the whole pipeline or list. Only its
    # rightmost command owns the trailing arguments and redirect text.
    body = node
    while body.parent.type in {"pipeline", "list"} and body.next_named_sibling is None:
        body = body.parent
    end = node.end_byte
    unreliable = node.has_error
    if body.parent.type == "redirected_statement":
        body = body.parent
        end = body.end_byte
        for redirect in body.children_by_field_name("redirect"):
            unreliable |= redirect.has_error
            # This grammar groups trailing arguments with the redirect target.
            if redirect.type == "file_redirect":
                args.extend(redirect.children_by_field_name("destination")[1:])

    following = body.next_sibling
    if following is not None and following.is_error:
        unreliable |= b"\n" not in data[end:following.start_byte]
    if unreliable:
        strict = visible = None
        reason = "unreliable Bash syntax"
    else:
        strict, visible, reason = _classify([_word(arg) for arg in args])
    row, byte_column = node.start_point
    prefix = data[node.start_byte - byte_column:node.start_byte]
    command = data[node.start_byte:end].decode()
    return GrepInvocation(command, row + 1, len(prefix.decode()) + 1,
                          strict, visible, reason, warning)


def _parse(source: str) -> tuple[list[GrepInvocation], bool]:
    data = source.encode()
    root = _PARSER.parse(data).root_node
    results = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "command":
            invocation = _invocation(node, root.has_error, data)
            if invocation is not None:
                results.append(invocation)
        stack.extend(reversed(node.named_children))
    return results, root.has_error


def parse_bash(source: str) -> list[GrepInvocation]:
    """Return direct grep commands in source order, including nested calls."""
    return _parse(source)[0]


def main() -> None:
    """Summarize a selected trajectory sample using strict counts."""
    from .extract import iter_agent_actions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", required=True, type=int)
    args = parser.parse_args()
    actions = warnings = recognized = 0
    counts = Counter()
    reasons = Counter()
    for action in iter_agent_actions(args.limit):
        actions += 1
        calls, warning = _parse(action.command)
        warnings += warning
        for call in calls:
            recognized += 1
            if call.strict is None:
                reasons[call.exclusion_reason] += 1
            else:
                counts[len(call.strict)] += 1
                if len(call.strict) >= 3:
                    print(f"{call.command!r} -> {call.strict}")
    print("Bash actions:", actions)
    print("Direct grep invocations:", recognized)
    print("Strict retained:", sum(counts.values()))
    print("Strict excluded:", sum(reasons.values()))
    print("Strict option counts:", dict(sorted(counts.items())))
    print("Exclusion reasons:", dict(reasons))
    print("Sources with parse warnings:", warnings)


if __name__ == "__main__":
    main()
