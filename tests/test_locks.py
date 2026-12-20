"""互斥锁（locks:）：用原子操作做的自旋锁，临界区里的访存互斥。"""
import unittest

from boogiefv.triton import TritonError, translate_triton, verify_triton

HEAD = ("import triton\nimport triton.language as tl\n\n\n"
        "@triton.jit\n"
        "def counter_kernel(lock_ptr, counter_ptr, n, BLOCK: tl.constexpr):\n"
        '    """triton-fv\n'
        "    const: BLOCK = 4\n"
        "    size: lock_ptr = 1\n"
        "    size: counter_ptr = 1\n"
        "    disjoint: lock_ptr counter_ptr\n"
        "    assumes: n >= 1\n"
        "    assumes: n <= n_programs0 * 4\n"
        "    locks: lock_ptr\n"
        '    """\n'
        "    pid = tl.program_id(axis=0)\n"
        "    lane = tl.arange(0, BLOCK)\n"
        "    if pid * BLOCK + lane < n:\n")
LOCKED = ('        while tl.atomic_cas(lock_ptr, 0, 1, sem="acquire") != 0:\n'
          "            pass\n"
          "        c = tl.load(counter_ptr)\n"
          "        tl.store(counter_ptr, c + 1)\n"
          '        tl.atomic_xchg(lock_ptr, 0, sem="release")\n')
UNLOCKED = ("        c = tl.load(counter_ptr)\n"
            "        tl.store(counter_ptr, c + 1)\n")


def kernel(body=LOCKED, doc=None):
    text = HEAD + body
    return text if doc is None else text.replace("    locks: lock_ptr\n", doc)


def failed(report):
    return [r.vc.description for r in report.results if r.status != "valid"]


class TestLocks(unittest.TestCase):
    def test_critical_sections_are_mutually_exclusive(self):
        """临界区里的读和写（不同 lane 命中同一个地址）不要求地址不同：锁保证它们有先后。"""
        report, program = verify_triton(kernel())
        self.assertEqual(report.status, "PASS", failed(report))
        names = [name for name, _ in program.procedures]
        self.assertFalse([n for n in names if "indep" in n or "disjoint" in n])

    def test_without_the_lock_the_same_code_is_a_race(self):
        report, _ = verify_triton(kernel(UNLOCKED, doc=""))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争" in text for text in failed(report)))

    def test_release_in_another_branch(self):
        body = LOCKED.replace('        tl.atomic_xchg(lock_ptr, 0, sem="release")\n', "")
        body = body.replace("        c = tl.load(counter_ptr)\n",
                            "        if lane == 0:\n            c = tl.load(counter_ptr)\n")
        body += '        if lane == 0:\n            tl.atomic_xchg(lock_ptr, 0, sem="release")\n'
        with self.assertRaises(TritonError) as caught:
            translate_triton(kernel(body))
        self.assertIn("同一块", str(caught.exception))

    def test_missing_release(self):
        with self.assertRaises(TritonError) as caught:
            translate_triton(kernel(LOCKED.replace('        tl.atomic_xchg(lock_ptr, 0, sem="release")\n', "")))
        self.assertIn("同一块", str(caught.exception))

    def test_release_without_acquire(self):
        with self.assertRaises(TritonError) as caught:
            translate_triton(kernel('        tl.atomic_xchg(lock_ptr, 0, sem="release")\n' + UNLOCKED))
        self.assertIn("同一块", str(caught.exception))

    def test_no_waiting_inside_the_critical_section(self):
        body = ('        while tl.atomic_cas(lock_ptr, 0, 1, sem="acquire") != 0:\n'
                "            pass\n"
                '        while tl.atomic_add(counter_ptr, 0, sem="acquire") == 0:\n'
                "            pass\n"
                '        tl.atomic_xchg(lock_ptr, 0, sem="release")\n')
        with self.assertRaises(TritonError) as caught:
            translate_triton(kernel(body))
        self.assertIn("临界区", str(caught.exception))

    def test_lock_address_must_be_uniform(self):
        body = LOCKED.replace("lock_ptr, 0, 1", "lock_ptr + lane, 0, 1").replace("lock_ptr, 0, sem", "lock_ptr + lane, 0, sem")
        with self.assertRaises(TritonError) as caught:
            translate_triton(kernel(body))
        self.assertIn("偏移", str(caught.exception))

    def test_plain_access_to_the_lock(self):
        with self.assertRaises(TritonError):
            translate_triton(kernel(LOCKED.replace("        c = tl.load(counter_ptr)\n",
                                                   "        c = tl.load(lock_ptr)\n")))
        with self.assertRaises(TritonError):
            translate_triton(kernel(LOCKED.replace("        c = tl.load(counter_ptr)\n",
                                                   "        tl.store(lock_ptr, 0)\n")))

    def test_ordering_arguments(self):
        for old, new in (('sem="acquire"', 'sem="relaxed"'), ('sem="release"', 'sem="relaxed"'),
                         ('sem="acquire"', 'sem="acquire", scope="cta"')):
            with self.assertRaises(TritonError):
                translate_triton(kernel(LOCKED.replace(old, new)))

    def test_locks_must_name_a_pointer_and_at_most_one(self):
        with self.assertRaises(TritonError):
            translate_triton(kernel(doc="    locks: n\n"))
        with self.assertRaises(TritonError):
            translate_triton(kernel(doc="    locks: lock_ptr counter_ptr\n"))
