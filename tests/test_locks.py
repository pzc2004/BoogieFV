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


TRANSFER_HEAD = ("import triton\nimport triton.language as tl\n\n\n"
                 "@triton.jit\n"
                 "def transfer_kernel(lock_ptr, a_ptr, b_ptr, n, BLOCK: tl.constexpr):\n"
                 '    """triton-fv\n'
                 "    const: BLOCK = 4\n"
                 "    size: lock_ptr = 1\n"
                 "    size: a_ptr = 1\n"
                 "    size: b_ptr = 1\n"
                 "    disjoint: lock_ptr a_ptr\n"
                 "    disjoint: lock_ptr b_ptr\n"
                 "    disjoint: a_ptr b_ptr\n"
                 "    assumes: n >= 1\n"
                 "    assumes: n <= n_programs0 * 4\n"
                 "    locks: lock_ptr\n")
TRANSFER_BODY = ("    pid = tl.program_id(axis=0)\n"
                 "    lane = tl.arange(0, BLOCK)\n"
                 "    if pid * BLOCK + lane < n:\n"
                 '        while tl.atomic_cas(lock_ptr, 0, 1, sem="acquire") != 0:\n'
                 "            pass\n"
                 "        a = tl.load(a_ptr)\n"
                 "        b = tl.load(b_ptr)\n"
                 "        tl.store(a_ptr, a - 1)\n"
                 "        tl.store(b_ptr, b + 1)\n"
                 '        tl.atomic_xchg(lock_ptr, 0, sem="release")\n')
INVARIANT = "    lock_invariant: read(a_ptr, 0) + read(b_ptr, 0) == 100\n"


def transfer(doc=INVARIANT, body=TRANSFER_BODY, head=TRANSFER_HEAD):
    return head + doc + '    """\n' + body


class TestLockInvariant(unittest.TestCase):
    """lock_invariant:：锁保护的数据的不变式——入口时成立（前提），每次获取时换成任意满足它的
    状态，释放之前断言；受保护的指针只能在临界区里访问。"""

    def test_invariant_preserved_by_the_critical_section(self):
        report, program = verify_triton(transfer())
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("lock_invariant" in note for note in program.notes))

    def test_invariant_broken_by_the_critical_section(self):
        body = TRANSFER_BODY.replace("tl.store(b_ptr, b + 1)", "tl.store(b_ptr, b + 2)")
        report, _ = verify_triton(transfer(body=body))
        self.assertEqual(report.status, "FAIL")
        bad = [r for r in report.results if r.status == "invalid"]
        self.assertIn("锁不变式不成立", bad[0].vc.description)
        self.assertIn("释放锁之前", bad[0].vc.description)
        self.assertEqual(bad[0].vc.line, 29)     # tl.atomic_xchg 那一行

    def test_critical_section_starts_from_any_state_satisfying_the_invariant(self):
        # 两个 lane 各自把计数加一，不变式是"计数 <= 1"。入口时计数为 0：第一个 lane 加完是 1，
        # 第二个 lane 拿到锁时看到的是 1，再加一就不成立。逐 lane 验证不能只看入口时的内存
        doc = ("    locks: lock_ptr\n"
               "    lock_invariant: read(counter_ptr, 0) <= 1\n"
               "    assumes: read(counter_ptr, 0) == 0\n")
        report, _ = verify_triton(kernel(doc=doc))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("释放锁之前" in text for text in failed(report)))

    def test_counter_bound_is_not_inductive(self):
        # 计数器的上界要靠"本 lane 还没加过"这种逐 lane 的辅助变量，单个临界区证不出来
        doc = ("    locks: lock_ptr\n"
               "    lock_invariant: read(counter_ptr, 0) <= 8\n"
               "    assumes: read(counter_ptr, 0) == 0\n")
        report, _ = verify_triton(kernel(doc=doc))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("释放锁之前" in text for text in failed(report)))

    def test_protected_pointer_accessed_outside_the_critical_section(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    lane = tl.arange(0, BLOCK)\n"
                "    c = tl.load(a_ptr)\n"
                "    if pid * BLOCK + lane < n:\n"
                + TRANSFER_BODY.split("    if pid * BLOCK + lane < n:\n", 1)[1])
        with self.assertRaises(TritonError) as caught:
            translate_triton(transfer(body=body))
        self.assertIn("只能在临界区里", str(caught.exception))

    def test_protected_pointer_in_ensures(self):
        head = TRANSFER_HEAD.replace("    locks: lock_ptr\n",
                                     "    locks: lock_ptr\n    ensures: read(a_ptr, 0) == 0\n")
        with self.assertRaises(TritonError) as caught:
            translate_triton(transfer(head=head))
        self.assertIn("不能出现在 ensures 里", str(caught.exception))

    def test_rejected(self):
        cases = {
            "没有 locks:": transfer(head=TRANSFER_HEAD.replace("    locks: lock_ptr\n", "")),
            "读锁指针": transfer(doc="    lock_invariant: read(lock_ptr, 0) == 0\n"),
            "没有 read": transfer(doc="    lock_invariant: n >= 1\n"),
            "不是指针参数": transfer(doc="    lock_invariant: read(n, 0) == 1\n"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                translate_triton(text)

    def test_two_lines(self):
        with self.assertRaises(TritonError) as caught:
            translate_triton(transfer(doc=INVARIANT + INVARIANT))
        self.assertIn("只能写一行", str(caught.exception))
