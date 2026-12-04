// 最小的 Boogie 过程验证：requires/ensures + 赋值
procedure scale(x: int) returns (y: int)
  requires x >= 0;
  ensures y == 2 * x;
{
  y := x + x;
}
