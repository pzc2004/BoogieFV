import pathlib
import unittest

from boogiefv.triton_frontend import TritonError, verify_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "triton"


def source(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


def kernel(body, doc="    const: BLOCK = 8\n"):
    return ("import triton\nimport triton.language as tl\n\n\n"
            "@triton.jit\n"
            "def k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
            f'    """triton-fv\n{doc}"""\n' + body)


class TestTritonExamples(unittest.TestCase):
    def test_vector_add(self):
        report, program = verify_triton(source("vector_add.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([name for name, _ in program.procedures],
                         ["add_kernel_lane", "add_kernel_disjoint_1", "add_kernel_cover_1"])

    def test_scale(self):
        report, _ = verify_triton(source("scale.py"))
        self.assertEqual(report.status, "PASS")

    def test_relu(self):
        report, _ = verify_triton(source("relu.py"))
        self.assertEqual(report.status, "PASS")

    def test_inplace_add_has_independence_obligation(self):
        report, program = verify_triton(source("inplace_add.py"))
        self.assertEqual(report.status, "PASS")
        self.assertIn("inplace_add_kernel_indep_1_1",
                      [name for name, _ in program.procedures])

    def test_wrong_operator_fails_on_lane_procedure(self):
        report, _ = verify_triton(source("vector_add_bug.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[add_kernel_lane]", failed[0].vc.description)
        self.assertTrue(failed[0].precondition_satisfied)

    def test_out_of_bounds_fails(self):
        report, _ = verify_triton(source("oob.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[oob_kernel_lane]", failed[0].vc.description)

    def test_notes_list_trust_boundaries(self):
        _, program = verify_triton(source("vector_add.py"))
        self.assertTrue(any("互不重叠" in note for note in program.notes))
        self.assertTrue(any("PTX" in note for note in program.notes))


class TestTritonRejects(unittest.TestCase):
    def test_loop_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    for i in range(4):\n"
                "        x_ptr = x_ptr + 1\n"
                "    tl.store(out_ptr + offs, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_division_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    v = n / 2\n"
                "    tl.store(out_ptr + offs, v)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_missing_const_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    tl.store(out_ptr + offs, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, doc=""))

    def test_two_stores_to_same_pointer_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    x = tl.load(x_ptr + offs)\n"
                "    tl.store(out_ptr + offs, x)\n"
                "    tl.store(out_ptr + offs, x)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_branch_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    x = tl.load(x_ptr + offs)\n"
                "    if n > 0:\n"
                "        x = x + 1\n"
                "    tl.store(out_ptr + offs, x)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_missing_arange_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    tl.store(out_ptr + pid, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_unknown_function_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    v = tl.exp(n)\n"
                "    tl.store(out_ptr + offs, v)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))


if __name__ == "__main__":
    unittest.main()
