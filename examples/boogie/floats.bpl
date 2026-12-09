// f32：IEEE 754 单精度。clamp 把 x 限制在 [lo, hi]；scale2 乘 2 不溢出时结果不小于输入；
// 浮点加法不满足结合律，所以 sum3 的后条件只说结果有限。
procedure clamp(x: f32, lo: f32, hi: f32) returns (r: f32)
  requires lo <= hi && !isnan(x);
  ensures r >= lo && r <= hi;
  ensures r == x || r == lo || r == hi;
{ if (x < lo) { r := lo; } else { if (x > hi) { r := hi; } else { r := x; } } }

procedure scale2(x: f32) returns (r: f32)
  requires x >= 0.0 && x <= 1e30;
  ensures r >= x && r == x * 2.0 && isfinite(r);
{ r := x * 2.0; }

procedure main(x: f32, y: f32, z: f32) returns (s: f32)
  requires x >= 0.0 && x <= 1.0 && y >= 0.0 && y <= 1.0 && z >= 0.0 && z <= 1.0;
  ensures s >= 0.0 && s <= 3.0 && isfinite(s);
{ s := x + y + z; }
