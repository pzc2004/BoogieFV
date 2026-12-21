"""P2P：对称内存上的 put / get 与 signal / wait（symmetric: / triton_dist.*）。

用了 triton_dist.rank() / num_ranks() / symm_at() 的内核按 rank 各翻译一份（ranks: 是确切的
rank 数）。跨 rank 的先后只来自标志上的 release/acquire：等待 → 置位 → 置位之前的等待不成环；
release: 行说的是置位之前写到目标 rank 的数据满足什么，等待之后对等待方成立；没有隔着标志的
跨 rank 读写要证地址不同。
"""
import unittest

from boogiefv.triton import TritonError, translate_triton, verify_triton

HEAD = "import triton\nimport triton.language as tl\nimport triton_dist\n\n\n"

SIGNAL = ('    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r, 1, sem="release", scope="sys")\n')
WAIT = '    while tl.atomic_add(flag_ptr + src, 0, sem="acquire", scope="sys") == 0:\n        pass\n'

RING = '''@triton.jit
def ring(buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: buf_ptr = 8
    size: flag_ptr = 4
    size: out_ptr = 4
    disjoint: buf_ptr flag_ptr
    disjoint: buf_ptr out_ptr
    disjoint: flag_ptr out_ptr
    assumes: n_programs0 == 1
    requires: read(flag_ptr, src) == 0
    release: read(buf_ptr, offs + 4) == offs + 1
    ensures: read(out_ptr, offs) == offs + 1
    """
    pid = tl.program_id(axis=0)
    r = triton_dist.rank()
    nranks = triton_dist.num_ranks()
    dst = (r + 1) % nranks
    src = (r + nranks - 1) % nranks
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mine = offs + 1
    tl.store(triton_dist.symm_at(buf_ptr, dst) + 4 + offs, mine)
''' + SIGNAL + WAIT + '''    got = tl.load(buf_ptr + 4 + offs)
    tl.store(out_ptr + offs, got)
'''

# get：每个 rank 读右边那个 rank 的 buf_ptr，自己也写自己的 buf_ptr
GET = '''@triton.jit
def get(buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: buf_ptr = 4
    size: flag_ptr = 4
    size: out_ptr = 4
    disjoint: buf_ptr flag_ptr
    disjoint: buf_ptr out_ptr
    disjoint: flag_ptr out_ptr
    assumes: n_programs0 == 1
{extra}    """
    pid = tl.program_id(axis=0)
    r = triton_dist.rank()
    nranks = triton_dist.num_ranks()
    dst = (r + 1) % nranks
    src = (r + nranks - 1) % nranks
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(buf_ptr + offs, offs)
''' + "{signal}{wait}" + '''    got = tl.load(triton_dist.symm_at(buf_ptr, src) + offs)   # 读左边那个 rank 的（它的置位刚被等到）
    tl.store(out_ptr + offs, got)
'''


def module(ranks=4, symmetric=("buf_ptr", "flag_ptr"), kernel="ring", **extra):
    lines = [f"ranks: {ranks}", f"symmetric: {' '.join(symmetric)}", f"launch: {kernel}"]
    return ('"""triton-fv\n' + "".join(line + "\n" for line in lines + list(extra.values())) + '"""\n'
            + HEAD)


def run(mod, kernel=RING):
    return verify_triton(mod + kernel)


def failed(report):
    return [(r.status, r.vc.description) for r in report.results if r.status != "valid"]


class TestRing(unittest.TestCase):
    """环形交换：每个 rank 把自己的数据写到右边那个 rank，等左边的 rank 写过来。"""

    def test_ring_passes(self):
        report, program = run(module())
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("按 rank 各翻译一份" in note for note in program.notes))

    def test_one_instance_per_rank(self):
        program = translate_triton(module() + RING)
        names = [name for name, _ in program.procedures]
        for r in range(4):
            self.assertIn(f"ring_r{r}_lane", names)
            self.assertIn(f"ring_r{r}_wait_1", names)
            self.assertIn(f"ring_r{r}_flaginit_1", names)
        self.assertNotIn("ring_lane", names)

    def test_two_ranks(self):
        report, _ = run(module(ranks=2))
        self.assertEqual(report.status, "PASS", failed(report))

    def test_wrong_data_fails(self):
        # 写出去的数据与 release: 行说的不一样：置位处的断言不成立
        report, _ = run(module(), RING.replace("mine = offs + 1", "mine = offs + 2"))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("ring_r0_lane" in desc for _, desc in failed(report)), failed(report))

    def test_data_depends_on_the_sending_rank(self):
        # 每个 rank 写出去的数据带着自己的 rank 号：等待方读到的就是发送方的 rank 号
        kernel = RING.replace("mine = offs + 1", "mine = offs + 1 + r")
        kernel = kernel.replace("release: read(buf_ptr, offs + 4) == offs + 1",
                                "release: read(buf_ptr, offs + 4) == offs + 1 + r")
        kernel = kernel.replace("ensures: read(out_ptr, offs) == offs + 1",
                                "ensures: read(out_ptr, offs) == offs + 1 + src")
        report, _ = run(module(), kernel)
        self.assertEqual(report.status, "PASS", failed(report))
        report, _ = run(module(), kernel.replace("ensures: read(out_ptr, offs) == offs + 1 + src",
                                                 "ensures: read(out_ptr, offs) == offs + 1 + r"))
        self.assertEqual(report.status, "FAIL")

    def test_without_the_wait_the_peer_read_is_a_race(self):
        # 不等标志就读：左边那个 rank 的写入可能还没发生，跨 rank 的读写之间没有先后
        kernel = RING.replace(WAIT, "")
        kernel = kernel.replace("    release: read(buf_ptr, offs + 4) == offs + 1\n", "")
        kernel = kernel.replace("    ensures: read(out_ptr, offs) == offs + 1\n", "")
        report, _ = run(module(), kernel)
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查（跨 rank）" in desc for _, desc in failed(report)), failed(report))

    def test_wrong_peer_index_fails_the_deadlock_check(self):
        # 等的是右边那个 rank 的标志（它写的是再右边那个 rank 的）：没有人置这个标志
        report, _ = run(module(), RING.replace("src = (r + nranks - 1) % nranks", "src = (r + 1) % nranks"))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in desc for _, desc in failed(report)), failed(report))

    def test_signal_after_wait_is_rejected_as_a_cycle(self):
        # 先等后置位：每个 rank 都在等一个自己也在等的 rank
        kernel = RING.replace(SIGNAL, "").replace(WAIT, WAIT + SIGNAL)
        with self.assertRaises(TritonError) as cm:
            run(module(), kernel)
        self.assertIn("跨 rank 等待成环", str(cm.exception))

    def test_flag_must_be_unset_at_entry(self):
        # 入口时标志可能已经是 1：等待立即退出，数据不来自别的 rank 的置位
        report, _ = run(module(), RING.replace("    requires: read(flag_ptr, src) == 0\n", ""))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("入口检查" in desc for _, desc in failed(report)), failed(report))

    def test_wait_reads_the_local_flag_only(self):
        with self.assertRaises(TritonError) as cm:
            run(module(), RING.replace("tl.atomic_add(flag_ptr + src, 0,",
                                       "tl.atomic_add(triton_dist.symm_at(flag_ptr, src) + 0, 0,"))
        self.assertIn("自旋等待只能读本 rank 的标志", str(cm.exception))

    def test_release_without_a_wait_is_rejected(self):
        # 没有等待读 flag_ptr，它就不算标志指针：release: 行没有对象
        kernel = RING.replace(WAIT, "").replace("    ensures: read(out_ptr, offs) == offs + 1\n", "")
        with self.assertRaises(TritonError) as cm:
            run(module(), kernel)
        self.assertIn("没有等待读这个指针", str(cm.exception))

    def test_local_flag_set_is_rejected(self):
        with self.assertRaises(TritonError) as cm:
            run(module(), RING.replace("triton_dist.symm_at(flag_ptr, dst) + r", "flag_ptr + r"))
        self.assertIn("置的是本 rank 自己在等的标志", str(cm.exception))


GET_DOC = ("    requires: read(flag_ptr, src) == 0\n"
           "    release: read(buf_ptr, offs) == offs\n"
           "    ensures: read(out_ptr, offs) == offs\n")


class TestGet(unittest.TestCase):
    """get：读别的 rank 的对称缓冲区。"""

    def test_get_racing_with_the_peers_local_write_fails(self):
        report, _ = run(module(kernel="get"), GET.format(extra="", signal="", wait=""))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查（跨 rank）" in desc for _, desc in failed(report)), failed(report))

    def test_get_after_the_peer_signals_passes(self):
        # 对方写完自己的 buf_ptr 之后置位，这边等到标志再读：两个访存之间隔着标志，
        # release: 行说的对方本地内存里的内容在等待之后对这边成立
        report, _ = run(module(kernel="get"), GET.format(extra=GET_DOC, signal=SIGNAL, wait=WAIT))
        self.assertEqual(report.status, "PASS", failed(report))

    def test_get_with_wrong_data_fails(self):
        report, _ = run(module(kernel="get"),
                        GET.format(extra=GET_DOC.replace("== offs\n", "== offs + 1\n"),
                                   signal=SIGNAL, wait=WAIT))
        self.assertEqual(report.status, "FAIL")

    def test_without_release_line_the_get_is_unordered(self):
        # 没有 release: 行时等待可能在入口时就退出：读对方的内存与对方的写入之间没有先后
        report, _ = run(module(kernel="get"), GET.format(extra="", signal=SIGNAL, wait=WAIT))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查（跨 rank）" in desc for _, desc in failed(report)), failed(report))


class TestRejected(unittest.TestCase):
    def test_remote_set_needs_release_and_sys_scope(self):
        kernel = RING.replace('sem="release", scope="sys"', 'sem="release", scope="gpu"')
        with self.assertRaises(TritonError) as cm:
            run(module(), kernel)
        self.assertIn('release 语义且 scope="sys"', str(cm.exception))

    def test_wait_needs_acquire_and_sys_scope(self):
        kernel = RING.replace('sem="acquire", scope="sys"', 'sem="acquire", scope="gpu"')
        with self.assertRaises(TritonError) as cm:
            run(module(), kernel)
        self.assertIn('acquire 语义且 scope="sys"', str(cm.exception))

    def test_symm_at_needs_a_declared_symmetric_buffer(self):
        with self.assertRaises(TritonError) as cm:
            run(module(symmetric=("flag_ptr",)))
        self.assertIn("不是对称缓冲区", str(cm.exception))

    def test_symm_at_to_self_is_rejected(self):
        with self.assertRaises(TritonError) as cm:
            run(module(), RING.replace("symm_at(buf_ptr, dst)", "symm_at(buf_ptr, r)"))
        self.assertIn("指向本 rank 自己", str(cm.exception))

    def test_symm_at_rank_must_be_a_constant(self):
        with self.assertRaises(TritonError) as cm:
            run(module(), RING.replace("symm_at(buf_ptr, dst)", "symm_at(buf_ptr, n)"))
        self.assertIn("rank 必须是 0 到 rank 数之间的整数常量", str(cm.exception))

    def test_rank_calls_need_a_symmetric_module(self):
        mod = '"""triton-fv\nranks: 4\nlaunch: ring\n"""\n' + HEAD
        with self.assertRaises(TritonError) as cm:
            run(mod)
        self.assertIn("symmetric:", str(cm.exception))

    def test_ranks_line_is_required(self):
        mod = '"""triton-fv\nsymmetric: buf_ptr flag_ptr\nlaunch: ring\n"""\n' + HEAD
        with self.assertRaises(TritonError) as cm:
            run(mod)
        self.assertIn("ranks:", str(cm.exception))

    def test_p2p_with_a_collective_is_rejected(self):
        mod = module(collective="collective: ar all_reduce(out_ptr, add)").replace("launch: ring",
                                                                                  "launch: ring; ar")
        with self.assertRaises(TritonError) as cm:
            run(mod)
        self.assertIn("集合通信算子暂不支持", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
