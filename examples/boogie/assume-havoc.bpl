// assume/havoc 的语义演示：assume 是信任入口，真实项目中必须由人审查
procedure choose(x: int) returns (y: int)
  requires x >= 0;
  ensures y >= 0;
{
  y := x + 1;
  havoc y;
  assume y >= 0;
}
