// off-by-one：退出循环时 i = n+1，因此 y = 2*(n+1) != 2*n
procedure offbyone(n: int) returns (y: int)
  requires n >= 0;
  ensures y == 2 * n;
  modifies i, y;
{
  var i: int;
  i := 0;
  y := 0;
  while (i <= n)
    invariant y == 2 * i;
    invariant i <= n + 1;
  {
    y := y + 2;
    i := i + 1;
  }
}
