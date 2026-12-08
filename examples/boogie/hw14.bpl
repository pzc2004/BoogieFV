// 第14次作业里的循环：符号执行有限展开只能 unknown，
// 配上不变式 x >= 0，wp + SMT 可以直接证明部分正确性。
procedure hw14(x: int)
  requires x >= 0;
  ensures x == 0;
{
  while (x > 0)
    invariant x >= 0;
  {
    x := x - 1;
  }
}
