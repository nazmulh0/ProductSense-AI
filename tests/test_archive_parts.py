import tempfile
import unittest
from pathlib import Path
import zipfile

from scripts.assemble_archive import split_archive, assemble_archive
from scripts.import_colab_parts import collect, import_archive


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

    def test_colab_import_and_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "run.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("artifacts/report.json", b"test artifact")
                z.writestr("data/processed/bilingual.csv", b"synthetic fixture")
            manifest = split_archive(archive, root / "parts", chunk_size=48)
            self.assertEqual(collect(manifest, root), (len(list((root / "parts").glob("*.part*"))),) * 2)
            dest = root / "project"
            import_archive(archive, dest)
            self.assertEqual((dest / "artifacts/report.json").read_bytes(), b"test artifact")
            (dest / "artifacts/report.json").write_text("changed")
            with self.assertRaises(FileExistsError):
                import_archive(archive, dest)
