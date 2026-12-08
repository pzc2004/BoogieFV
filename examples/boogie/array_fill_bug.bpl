// 故意写错：填进去的是 1 而不是 0，保持性 VC 不成立
procedure arrayFillBug(a: [int]int, n: int)
  requires n >= 0;
  ensures forall j: int :: 0 <= j && j < n ==> a[j] == 0;
{
  var i: int;
  i := 0;
  while (i < n)
    invariant 0 <= i && i <= n;
    invariant forall j: int :: 0 <= j && j < i ==> a[j] == 0;
  {
    a[i] := 1;
    i := i + 1;
  }
}
