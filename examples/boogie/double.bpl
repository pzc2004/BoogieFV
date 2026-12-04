// Boogie 风格循环与多条 invariant
procedure double(n: int) returns (y: int)
  requires n >= 0;
  ensures y == 2 * n;
  modifies i, y;
{
  var i: int;
  i := 0;
  y := 0;
  while (i < n)
    invariant y == 2 * i;
    invariant i <= n;
  {
    y := y + 2;
    i := i + 1;
  }
}
