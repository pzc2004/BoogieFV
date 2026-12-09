// 全局变量与 modifies：bump 只能修改 counter，契约里用 old(...) 说明它加了一；
// put 只能修改 table，并保证其他下标的值不变。最后一个过程 main 是入口。
var counter: int;
var table: [int]int;

procedure bump() returns ()
  modifies counter;
  requires true;
  ensures counter == old(counter) + 1;
{ counter := counter + 1; }

procedure put(i: int, v: int) returns ()
  modifies table;
  requires 0 <= i && i < 8;
  ensures table[i] == v;
  ensures forall j: int :: 0 <= j && j < 8 && j != i ==> table[j] == old(table)[j];
{ table[i] := v; }

procedure main() returns (y: int)
  requires counter == 0 && table[0] == 0;
  ensures counter == 2 && table[0] == 5 && y == 2;
{
  call bump();
  call bump();
  call put(0, 5);
  y := counter;
}
