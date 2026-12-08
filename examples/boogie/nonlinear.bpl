// 非线性算术：y = x*x 恒非负（数学整数语义，不考虑机器溢出）。
// 用于观察 Z3 在非线性整数片段上的表现。
procedure square(x: int) returns (y: int)
  requires true;
  ensures y >= 0;
{
  y := x * x;
}
