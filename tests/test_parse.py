"""Static Bash snippets only. No shell is invoked."""

import unittest

from src.parse import normalize_options, parse_bash


class OptionTests(unittest.TestCase):
    def test_bundle_order_and_aliases(self):
        for args in (["-irn"], ["-nr", "-i"],
                     ["--recursive", "--line-number", "--ignore-case"]):
            self.assertEqual(normalize_options([*args, "x"]), ("-i", "-n", "-r"))

    def test_values(self):
        for option in ("-A", "-B", "-C", "-m", "-e", "-f"):
            with self.subTest(option=option):
                for args in ([option, "3"], [option + "3"]):
                    self.assertEqual(normalize_options([*args, "x"]), (option,))
        for name in ("--include", "--exclude", "--exclude-dir"):
            for args in ([name, "*.py"], [name + "=*.py"]):
                self.assertEqual(normalize_options([*args, "x"]), (name,))

    def test_bundle_ends_at_value(self):
        self.assertEqual(normalize_options(["-inA3", "x"]), ("-A", "-i", "-n"))
        self.assertEqual(normalize_options(["-ienr"]), ("-e", "-i"))

    def test_repeated_and_option_like_values(self):
        self.assertEqual(normalize_options(["-e", "-n", "--regexp=bar"]), ("-e", "-e"))

    def test_permutation_and_delimiter(self):
        self.assertEqual(normalize_options(["x", "file", "-n", "--", "-v"]), ("-n",))
        self.assertEqual(normalize_options(["--", "-n"]), ())
        self.assertEqual(normalize_options(["-e", "--", "-i"]), ("-e", "-i"))

    def test_numeric_context(self):
        self.assertEqual(normalize_options(["-12", "x"]), ("-C",))

    def test_malformed_numeric_values(self):
        for args in (["-A", "-n"], ["-inBbad"], ["--context="]):
            with self.assertRaises(ValueError):
                normalize_options(["x", *args])

    def test_optional_color(self):
        self.assertEqual(normalize_options(["--colour=auto", "--color", "x"]),
                         ("--color", "--color"))


class BashTests(unittest.TestCase):
    def one(self, source):
        calls = parse_bash(source)
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_flask(self):
        source = 'cd /testbed && grep -rn "class Blueprint" --include=*.py | head -20'
        call = self.one(source)
        self.assertEqual(call.strict, ("--include", "-n", "-r"))
        self.assertEqual(call.command, 'grep -rn "class Blueprint" --include=*.py')

    def test_pipeline_chain_and_subshell(self):
        calls = parse_bash("cat x | grep -n foo | grep -iv bar && (grep -c baz)")
        self.assertEqual([c.strict for c in calls], [("-n",), ("-i", "-v"), ("-c",)])

    def test_nested_substitution(self):
        calls = parse_bash('grep -e "$(grep -i inner)"')
        self.assertEqual([c.strict for c in calls], [("-e",), ("-i",)])

    def test_text_and_heredoc(self):
        source = """echo "grep -v x" # grep y
cat <<'END'
grep -v x
$(grep -i foo)
END
grep ok"""
        self.assertEqual(self.one(source).command, "grep ok")

    def test_executables(self):
        calls = parse_bash(r'/bin/grep x; /usr/bin/grep y; \grep z; "grep" x')
        self.assertEqual(len(calls), 4)
        self.assertEqual(parse_bash(
            'egrep x; zgrep x; ripgrep x; rg x; xargs grep x; $cmd x; g${part}rep x'
        ), [])

    def test_redirect_and_location(self):
        call = self.one("true\né; grep >out -n foo")
        self.assertEqual((call.line, call.column), (2, 4))
        self.assertEqual(call.strict, ("-n",))
        self.assertEqual(call.command, "grep >out -n foo")

    def test_redirect_after_pipeline_or_chain(self):
        for operator in ("|", "&&"):
            first, last = parse_bash(f"grep x {operator} grep y >out -i")
            self.assertEqual(first.strict, ())
            self.assertEqual(last.command, "grep y >out -i")
            self.assertEqual(last.strict, ("-i",))

    def test_multiline(self):
        source = "grep -n " + chr(92) + "\n  -i foo < input"
        call = self.one(source)
        self.assertEqual(call.command, source)
        self.assertEqual(call.strict, ("-i", "-n"))

    def test_dynamic_operands(self):
        for operand in ('$opts', '"$pattern"', '$(getopts)', '*.txt', '"$@"'):
            with self.subTest(operand=operand):
                call = self.one("grep -n foo " + operand)
                self.assertIsNone(call.strict)
                self.assertTrue(call.exclusion_reason)
                self.assertEqual(call.visible, ("-n",))

    def test_required_dynamic_values(self):
        self.assertEqual(self.one('grep -e "$pat"').strict, ("-e",))
        self.assertEqual(self.one('grep --include="$glob" x').strict, ("--include",))
        self.assertEqual(self.one("grep --include '*.py' x").strict, ("--include",))
        for source in ('grep -e "$@"', 'grep -e $pat', 'grep -e "${arr[@]}"'):
            call = self.one(source)
            self.assertIsNone(call.strict)
            self.assertEqual(call.visible, ("-e",))
        call = self.one("grep --include=$glob x")
        self.assertIsNone(call.strict)
        self.assertEqual(call.visible, ("--include",))

    def test_possibly_empty_attached_value(self):
        for flag in ("-e", "-if", "-A"):
            with self.subTest(flag=flag):
                call = self.one(f'grep {flag}"$value" -in file')
                self.assertIsNone(call.strict)
                self.assertIn("empty", call.exclusion_reason)
                self.assertEqual(call.visible, normalize_options([flag + "3", "-in", "file"]))

    def test_unambiguous_dynamic_value_boundaries(self):
        for value in ('-e "$p"', '--regexp="$p"', '-eprefix"$p"', '-e"$p"suffix'):
            with self.subTest(value=value):
                self.assertEqual(self.one(f"grep {value} -in file").strict, ("-e", "-i", "-n"))

    def test_quoted_braces(self):
        for pattern in ("'a{1,3}'", '"a{1,3}"', r'a\{1,3\}', 'a{1","3}'):
            with self.subTest(pattern=pattern):
                self.assertEqual(self.one(f"grep --regexp={pattern} file").strict, ("-e",))

    def test_active_braces(self):
        for pattern in ('a{1,3}', 'a{1..3}', 'a{1,"3"}'):
            with self.subTest(pattern=pattern):
                call = self.one(f"grep --regexp={pattern} file")
                self.assertIsNone(call.strict)
                self.assertEqual(call.visible, ("-e",))

    def test_dynamic_after_delimiter(self):
        self.assertEqual(self.one('grep -n -- "$pat" $files').strict, ("-n",))

    def test_invalid(self):
        for source in ("grep -Q x", "grep --unknown x", "grep -A", "grep x --include",
                       "grep --recursive=yes x", "grep -n", "grep --", "grep -$opt x"):
            with self.subTest(source=source):
                call = self.one(source)
                self.assertIsNone(call.strict)
                self.assertIsNone(call.visible)
                self.assertTrue(call.exclusion_reason)

    def test_zero_options(self):
        call = self.one("grep 'two words' file")
        self.assertEqual(call.strict, ())
        self.assertEqual(call.visible, ())
        self.assertIsNone(call.exclusion_reason)

    def test_error_locality(self):
        good, bad = parse_bash('grep ok; grep foo "broken')
        self.assertTrue(good.source_warning)
        self.assertEqual(good.strict, ())
        self.assertTrue(bad.source_warning)
        self.assertIsNone(bad.visible)
        self.assertIsNone(bad.strict)


if __name__ == "__main__":
    unittest.main()
