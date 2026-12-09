import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).parent.parent


def load():
    spec = importlib.util.spec_from_file_location("boogiefv_mutate", ROOT / "tools" / "mutate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(name):
    return (ROOT / "examples" / "triton" / f"{name}.py").read_text(encoding="utf-8")


class TestMutation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mutate = load()

    def test_docstring_is_untouched(self):
        ensures = "ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)"
        for _line, _description, text in self.mutate.mutations(source("vector_add")):
            self.assertIn(ensures, text)

    def test_vector_add_mutants_are_all_rejected(self):
        verdicts = [self.mutate.classify(text)[0]
                    for _line, _description, text in self.mutate.mutations(source("vector_add"))]
        self.assertGreaterEqual(len(verdicts), 15)
        self.assertNotIn("漏过", verdicts)

    def test_only_equivalent_mutant_survives_in_relu(self):
        survivors = [(description, self.mutate.classify(text)[0])
                     for _line, description, text in self.mutate.mutations(source("relu"))]
        survived = [description for description, verdict in survivors if verdict == "漏过"]
        self.assertEqual(len(survived), 1)
        self.assertIn(">=", survived[0])
