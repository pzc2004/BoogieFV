// 绝对值：无循环的最小例子
procedure abs(x: int) returns (y: int)
  requires true;
  ensures y >= 0;
{
  if (x >= 0) {
    y := x;
  } else {
    y := 0 - x;
  }
}
