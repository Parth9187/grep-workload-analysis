"""Synthetic fixtures for shell script collection and attribution."""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.baseline import MAX_BYTES, iter_scripts, parse_script
from src.download import download_archive


class BaselineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixture.tar.gz"

    def scripts(self, files):
        with tarfile.open(self.path, "w:gz", pax_headers={"comment": "abc"}) as archive:
            for path, data in files.items():
                member = tarfile.TarInfo("demo-abc/" + path)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
            link = tarfile.TarInfo("demo-abc/link.sh")
            link.type = tarfile.SYMTYPE
            link.linkname = "source.sh"
            archive.addfile(link)
        return list(iter_scripts("org/demo", self.path))

    def test_eligibility(self):
        scripts = self.scripts({
            "source.sh": b"x=1", "lib/a.bash": b"# comment", "plain": b"grep x",
            "empty.sh": b"", "binary.sh": b"#!/bin/sh\n\0",
            "max.sh": b"x" * MAX_BYTES, "big.sh": b"x" * (MAX_BYTES + 1),
        })
        self.assertEqual([s.path for s in scripts], ["source.sh", "lib/a.bash", "max.sh"])

    def test_shebangs(self):
        for interpreter in ("/bin/bash", "/bin/sh", "/usr/bin/bash", "/usr/bin/env bash",
                            "/usr/bin/env sh", "/bin/bash -e", "/usr/bin/env -S bash -e"):
            with self.subTest(interpreter=interpreter):
                scripts = self.scripts({"bin/run": f"#!{interpreter}\necho x".encode()})
                self.assertEqual([s.path for s in scripts], ["bin/run"])
        self.assertEqual(self.scripts({"x": b"#!/bin/bashful", "y": b"#!/bin/zsh",
                                       "z": b"\n#!/bin/bash", "a": b"#!/usr/bin/env python"}), [])

    def test_decoding(self):
        bad, valid = self.scripts({"bad.sh": b"#\xff", "valid.sh": "#\ufffd".encode()})
        self.assertEqual(bad.source, valid.source)
        self.assertTrue(bad.decoding_issue)
        self.assertFalse(valid.decoding_issue)

    def test_metadata(self):
        script, = self.scripts({"bin/run": b"#!/bin/bash\ngrep -n x\n"})
        records, warning = parse_script(script)
        self.assertFalse(warning)
        record, = records
        self.assertEqual((record.repo, record.path), ("org/demo", "bin/run"))
        self.assertEqual((record.call.line, record.call.strict), (2, ("-n",)))

    def test_warning_without_grep(self):
        script, = self.scripts({"broken.sh": b'echo "unfinished'})
        self.assertEqual(parse_script(script), ([], True))

    def test_cache_and_revision(self):
        self.scripts({"source.sh": b"x=1"})
        original = self.path.read_bytes()
        with patch("urllib.request.urlopen", return_value=io.BytesIO(original)) as request:
            self.assertEqual(download_archive("org/demo", "abc", self.path), self.path)
            request.assert_not_called()
            with self.assertRaises(ValueError):
                download_archive("org/demo", "other", self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(list(self.path.parent.glob("*.part")))
