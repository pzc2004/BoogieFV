// 量词规约：非负数组写入一个非负值后仍然非负
procedure keepNonneg(a: [int]int, i: int, v: int)
  requires v >= 0;
  requires forall j: int :: a[j] >= 0;
  ensures forall j: int :: a[j] >= 0;
{
  a[i] := v;
}
