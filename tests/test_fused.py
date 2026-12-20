"""融合算子：一个内核里的多轮环形 all-reduce（reduce-scatter 轮 + all-gather 轮）。

put → signal → wait → 读 → 归约在一个内核里重复多轮，每一轮的 `release:` 行说明这一轮发出去的
块满足什么；规约里用 `old_read(triton_dist.symm_at(p, j), off)` 引用别的 rank 入口时的内存。
后条件是 all-reduce 的契约：每个 rank 的输出等于所有 rank 的输入之和。
"""
import unittest

from boogiefv.triton import TritonError, verify_triton

HEAD = "import triton\nimport triton.language as tl\nimport triton_dist\n\n\n"


def ring_allreduce(n, rounds=None, add_in_gather=False, init_all=False, skip_set=(), skip_wait=(),
                   ensures_terms=None, release_terms=None):
    """n 个 rank 的环形 all-reduce 内核的源码。

    第 t 轮（t = 0 … 2n-3）：把第 (r - t) mod n 块发给右边的 rank，等左边那个 rank 把第
    (r - t - 1) mod n 块发过来。头 n-1 轮是 reduce-scatter（收到的块加上自己的输入），后 n-1 轮是
    all-gather（收到的已经是完整的和）。其余参数用来注入错误。
    """
    R = 2 * n - 2 if rounds is None else rounds
    names = ["r"] + [f"src{j}" for j in range(1, n)]

    def terms(c, k):
        return f"read(in_ptr, {c} * BLOCK + offs)" + "".join(
            f" + old_read(triton_dist.symm_at(in_ptr, {names[j]}), {c} * BLOCK + offs)"
            for j in range(1, k + 1))

    doc = ["    const: BLOCK = 4"]
    doc += [f"    size: {p} = {4 * n if p != 'flag_ptr' else max(R, 1) * n}"
            for p in ("in_ptr", "buf_ptr", "flag_ptr", "out_ptr")]
    for a in ("in_ptr", "buf_ptr", "flag_ptr", "out_ptr"):
        for b in ("in_ptr", "buf_ptr", "flag_ptr", "out_ptr"):
            if a < b:
                doc.append(f"    disjoint: {a} {b}")
    doc.append("    assumes: n_programs0 == 1")
    doc.append("    requires: " + " and ".join(
        f"read(flag_ptr, src1 * {max(R, 1)} + {t}) == 0" for t in range(R)))
    for t in range(R):
        if t in skip_set:
            continue
        k = min(t, n - 1) if release_terms is None else release_terms.get(t, min(t, n - 1))
        doc.append(f"    release: read(buf_ptr, {names[t % n]} * BLOCK + offs) == {terms(names[t % n], k)}")
    for c in names:
        doc.append(f"    ensures: read(out_ptr, {c} * BLOCK + offs) == "
                   f"{terms(c, n - 1 if ensures_terms is None else ensures_terms)}")
    body = ["    pid = tl.program_id(axis=0)", "    r = triton_dist.rank()", "    nranks = triton_dist.num_ranks()"]
    body += [f"    src{j} = (r + nranks - {j}) % nranks" for j in range(1, n)]
    body += ["    dst = (r + 1) % nranks", "    offs = pid * BLOCK + tl.arange(0, BLOCK)"]
    body += [f"    tl.store(buf_ptr + {c} * BLOCK + offs, tl.load(in_ptr + {c} * BLOCK + offs))"
             for c in (names if init_all else ["r"])]
    for t in range(R):
        send, recv = names[t % n], names[(t + 1) % n]
        if t not in skip_set:
            body.append(f"    tl.store(triton_dist.symm_at(buf_ptr, dst) + {send} * BLOCK + offs,"
                        f" tl.load(buf_ptr + {send} * BLOCK + offs))")
            body.append(f'    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * {max(R, 1)} + {t}, 1,'
                        f' sem="release", scope="sys")')
        if t not in skip_wait:
            body.append(f'    while tl.atomic_add(flag_ptr + src1 * {max(R, 1)} + {t}, 0, sem="acquire",'
                        f' scope="sys") == 0:')
            body.append("        pass")
        body.append(f"    got{t} = tl.load(buf_ptr + {recv} * BLOCK + offs)")
        add = f" + tl.load(in_ptr + {recv} * BLOCK + offs)" if t < n - 1 or add_in_gather else ""
        body.append(f"    tl.store(buf_ptr + {recv} * BLOCK + offs, got{t}{add})")
    body += [f"    tl.store(out_ptr + {c} * BLOCK + offs, tl.load(buf_ptr + {c} * BLOCK + offs))"
             for c in names]
    mod = f'"""triton-fv\nranks: {n}\nsymmetric: in_ptr buf_ptr flag_ptr\nlaunch: ring_ar\n"""\n'
    return (mod + HEAD + "@triton.jit\n"
            "def ring_ar(in_ptr, buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
            '    """triton-fv\n' + "\n".join(doc) + '\n    """\n' + "\n".join(body) + "\n")


def failed(report):
    return [(r.status, r.vc.description) for r in report.results if r.status != "valid"]


class TestRingAllReduce(unittest.TestCase):
    def test_two_ranks(self):
        report, program = verify_triton(ring_allreduce(2))
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("传递" in note for note in program.notes))

    def test_three_ranks(self):
        report, _ = verify_triton(ring_allreduce(3), timeout_ms=30000)
        self.assertEqual(report.status, "PASS", failed(report))

    def test_all_gather_round_must_not_add_the_input_again(self):
        # all-gather 轮收到的已经是完整的和，再加一次自己的输入就多算了
        report, _ = verify_triton(ring_allreduce(2, add_in_gather=True))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("lane" in desc for _, desc in failed(report)), failed(report))

    def test_initializing_the_chunk_to_receive_races_with_the_sender(self):
        # 自己也初始化将要收到的那一块：与左边那个 rank 的 put 之间没有隔着标志
        report, _ = verify_triton(ring_allreduce(2, init_all=True))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查（跨 rank）" in desc for _, desc in failed(report)), failed(report))

    def test_one_round_short(self):
        # 少一轮 all-gather：第 0 块只有一部分 rank 的和
        report, _ = verify_triton(ring_allreduce(2, rounds=1))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("lane" in desc for _, desc in failed(report)), failed(report))

    def test_without_the_wait_the_received_block_is_unknown(self):
        report, _ = verify_triton(ring_allreduce(2, skip_wait={1}))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("lane" in desc for _, desc in failed(report)), failed(report))

    def test_without_the_set_nobody_satisfies_the_wait(self):
        report, _ = verify_triton(ring_allreduce(2, skip_set={1}))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in desc for _, desc in failed(report)), failed(report))

    def test_postcondition_missing_one_rank(self):
        report, _ = verify_triton(ring_allreduce(2, ensures_terms=0))
        self.assertEqual(report.status, "FAIL")

    def test_release_fact_too_weak(self):
        # 第 1 轮发出去的块已经带着左边那个 rank 的输入，release: 行里漏了它
        report, _ = verify_triton(ring_allreduce(2, release_terms={1: 0}))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("lane" in desc for _, desc in failed(report)), failed(report))


class TestSpecReads(unittest.TestCase):
    def test_reading_another_rank_needs_a_symmetric_buffer(self):
        source = ring_allreduce(2).replace("triton_dist.symm_at(in_ptr, src1)", "triton_dist.symm_at(out_ptr, src1)")
        with self.assertRaises(TritonError) as cm:
            verify_triton(source)
        self.assertIn("不是对称缓冲区", str(cm.exception))

    def test_rank_in_a_spec_must_be_a_constant(self):
        source = ring_allreduce(2).replace("triton_dist.symm_at(in_ptr, src1)", "triton_dist.symm_at(in_ptr, n)")
        with self.assertRaises(TritonError) as cm:
            verify_triton(source)
        self.assertIn("rank 必须是 0 到 rank 数之间的整数常量", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
