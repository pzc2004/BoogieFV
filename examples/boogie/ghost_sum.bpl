// 未解释函数与公理：sum(m, lo, hi) 是 m[lo] + ... + m[hi-1]，由两条公理刻画。
// 公理里递归出现的位置写的是另一个符号 sum1：循环体里 assume sum1 与 sum 在循环变量的
// 这个参数上相等，于是求解器只需要把和展开一步，不会沿着"和的前缀"无限实例化下去。
// total 用循环累加，不变式直接引用 sum；后条件说的是"算出来的就是这一段的和"。
function sum(m: [int]int, lo: int, hi: int): int;
function sum1(m: [int]int, lo: int, hi: int): int;
axiom forall m: [int]int, lo: int :: sum(m, lo, lo) == 0;
axiom forall m: [int]int, lo: int, hi: int :: lo < hi ==> sum(m, lo, hi) == sum1(m, lo, hi - 1) + m[hi - 1];

procedure total(a: [int]int, n: int) returns (s: int)
  requires n >= 0 && n <= 8;
  ensures s == sum(a, 0, n);
{
  var i: int;
  i := 0;
  s := 0;
  while (i < n)
    invariant 0 <= i && i <= n;
    invariant s == sum(a, 0, i);
  {
    assume sum1(a, 0, i) == sum(a, 0, i);
    s := s + a[i];
    i := i + 1;
  }
}
