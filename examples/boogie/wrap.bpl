// bv32 是 32 位补码整数：算术回绕，比较按有符号数。
// 这里的 x + 1 在数学整数上等于 2147483648，在 int32 上回绕成 -2147483648。
procedure wrap(x: bv32) returns (y: bv32)
  requires x == 2147483647;
  ensures y == -2147483648;
  ensures y < x;
{
  y := x + 1;
}
