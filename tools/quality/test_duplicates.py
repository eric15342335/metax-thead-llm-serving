"""Offline checks of duplicates.py; data goes under .cache/quality/duplicate-tests/."""

import unittest
import uuid

import duplicates as dup

FUNCTION = '''

def total(rows: list[dict[str, int]]) -> int:
    """Sum the sizes."""
    result = 0
    for row in rows:
        if row["size"] > 0:
            result += row["size"]
        else:
            result -= 1
    return result
'''


class DuplicateTests(unittest.TestCase):
    """select, identical, clones and known on small local files."""

    def setUp(self) -> None:
        self.root = dup.ROOT / ".cache/quality/duplicate-tests" / uuid.uuid4().hex
        self.root.mkdir(parents=True)

    def write(self, name: str, text: str) -> None:
        """Create ROOT/name with TEXT."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_select_skips_records_history_and_other_types(self) -> None:
        """Only code files outside record and history folders are checked."""
        names = [
            "projects/a/run.sh",
            "projects/a/results/run.sh",
            "projects/b/remote-results/x.py",
            "results/20261027-c550-deepseek-v4-flash-comprehensive/tools/old.py",
            "projects/a/notes.md",
            "projects/a/models/m.env",
            "tools/quality/check.ps1",
        ]
        self.assertEqual(
            dup.select(names),
            ["projects/a/models/m.env", "projects/a/run.sh", "tools/quality/check.ps1"],
        )

    def test_identical_pairs_ignore_empty_files(self) -> None:
        """Three equal files give three pairs; empty files are not duplicates."""
        for name in ("a.sh", "b/a.sh", "c.sh"):
            self.write(name, "echo same\n")
        self.write("d.sh", "echo other\n")
        self.write("e.py", "")
        self.write("f.py", "")
        found = dup.identical(
            self.root, ["a.sh", "b/a.sh", "c.sh", "d.sh", "e.py", "f.py"]
        )
        self.assertEqual(
            set(found), {("a.sh", "b/a.sh"), ("a.sh", "c.sh"), ("b/a.sh", "c.sh")}
        )

    def test_clones_finds_a_renamed_copy_in_another_file(self) -> None:
        """A function copied with new names is found through real pyscn."""
        self.write("one.py", '"""One."""' + FUNCTION)
        copy = FUNCTION.replace("total", "count").replace("result", "acc")
        self.write("two.py", '"""Two."""\nimport os' + copy + "\nprint(os.sep)\n")
        found = dup.clones(self.root, ["one.py", "two.py"])
        self.assertEqual(list(found), [("one.py", "two.py")])

    def test_known_reads_sorted_pairs_and_rejects_bad_lines(self) -> None:
        """Pairs are order-free; a line without exactly two paths is an error."""
        self.write("known.txt", "# header\nb.py a.py  # reason\n\n")
        self.assertEqual(dup.known(self.root / "known.txt"), {("a.py", "b.py")})
        self.write("bad.txt", "a.py\n")
        with self.assertRaises(ValueError):
            dup.known(self.root / "bad.txt")


if __name__ == "__main__":
    unittest.main()
