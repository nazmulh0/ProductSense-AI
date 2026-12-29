import tempfile
import unittest
from pathlib import Path

from scripts.assemble_archive import split_archive, assemble_archive


class TestArchiveParts(unittest.TestCase):
    def test_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "run.zip"
            source.write_bytes(b"private artifact" * 20)
            manifest = split_archive(source, root / "parts", chunk_size=48)
            output = root / "assembled.zip"
            self.assertEqual(assemble_archive(manifest, output).read_bytes(), source.read_bytes())
            part = root / "parts/run.part001"
            part.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                assemble_archive(manifest, root / "corrupt.zip")
            self.assertFalse((root / "corrupt.zip").exists())
