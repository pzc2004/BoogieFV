// map 读写与 frame 性质：改 a[0] 不影响 a[1]
procedure arrayStore(a: [int]int, n: int)
  requires n >= 2;
  requires a[1] == 5;
  ensures a[0] == 1;
  ensures a[1] == 5;
{
  a[0] := 1;
}
