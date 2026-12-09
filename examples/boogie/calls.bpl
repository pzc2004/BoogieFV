// 过程调用按契约验证：main 只用 abs 和 clamp 的前后条件，不看它们的实现。
procedure abs(n: int) returns (r: int)
  requires true;
  ensures r >= 0;
  ensures r == n || r == -n;
{ if (n < 0) { r := -n; } else { r := n; } }

procedure clamp(x: int, lo: int, hi: int) returns (r: int)
  requires lo <= hi;
  ensures lo <= r && r <= hi;
{ if (x < lo) { r := lo; } else { if (x > hi) { r := hi; } else { r := x; } } }

procedure main(n: int) returns (y: int)
  requires n > -100 && n < 100;
  ensures y >= 1 && y <= 100;
{
  var a: int; var c: int;
  call a := abs(n);
  call c := clamp(a + 1, 1, 100);
  y := c;
}
