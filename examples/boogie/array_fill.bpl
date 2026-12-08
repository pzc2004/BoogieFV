// 循环把 a[0..n) 填成 0；不变式用量词描述已经填好的前缀
procedure arrayFill(a: [int]int, n: int)
  requires n >= 0;
  ensures forall j: int :: 0 <= j && j < n ==> a[j] == 0;
{
  var i: int;
  i := 0;
  while (i < n)
    invariant 0 <= i && i <= n;
    invariant forall j: int :: 0 <= j && j < i ==> a[j] == 0;
  {
    a[i] := 0;
    i := i + 1;
  }
}
