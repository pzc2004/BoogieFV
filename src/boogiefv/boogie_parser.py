"""Boogie 核心语法的递归下降解析器。

当前支持单个 procedure 的形式：

procedure f(x: int, y: int) returns (r: int)
  requires P;
  ensures Q;
  modifies x;
{
  var i: int;
  i := 0;
  while (i < y)
    invariant I;
  {
    ...
  }
}

语句支持 :=、var、if/else、while/invariant、assert、assume、havoc、skip。
modifies 目前只解析并记录语法，不参与验证；多过程和函数调用后续加入。
"""
import re

from .imp_ast import (And, Assert, Assign, Assume, BoolLit, Havoc, If, Imp,
                      Program, Skip, VarDecl, While)
from .parser import KEYWORDS, ParseError, Parser
from .semantic import check_boogie_program


def _conj(formulas):
    if not formulas:
        return BoolLit(True)
    result = formulas[0]
    for formula in formulas[1:]:
        result = And(result, formula)
    return result


class BoogieParser(Parser):
    def parse_bexpr(self):
        """在 IMP 的 ||/&& 之外，增加右结合的 Boogie 蕴含 ==>。"""
        left = self.parse_or()
        if self.accept("==>"):
            return Imp(left, self.parse_bexpr())
        return left

    def parse_type(self):
        if self.peek()[1] == "[":
            raise ParseError("map 类型尚未实现，当前只支持 int/bool")
        kind, value = self.next()
        if value not in ("int", "bool"):
            raise ParseError(f"目前只支持 int/bool 类型，遇到 {value!r}")
        return value

    def parse_typed_vars(self):
        if self.peek()[1] == ")":
            return []
        params = []
        while True:
            kind, name = self.next()
            if kind != "id" or name in KEYWORDS:
                raise ParseError(f"参数列表中期望变量名，遇到 {name!r}")
            self.expect(":")
            type_name = self.parse_type()
            params.append((name, type_name))
            if not self.accept(","):
                break
        return params

    def parse_procedure(self) -> Program:
        self.expect("procedure")
        kind, _ = self.next()  # 过程名，当前单过程模型不使用
        if kind != "id":
            raise ParseError("procedure 后缺少过程名")
        self.expect("(")
        params = self.parse_typed_vars()
        self.expect(")")
        returns = []
        if self.accept("returns"):
            self.expect("(")
            returns = self.parse_typed_vars()
            self.expect(")")

        requires = []
        ensures = []
        modifies = []
        while True:
            if self.accept("requires"):
                requires.append(self.parse_bexpr())
                self.expect(";")
            elif self.accept("ensures"):
                ensures.append(self.parse_bexpr())
                self.expect(";")
            elif self.accept("modifies"):
                while True:
                    kind, name = self.next()
                    if kind != "id":
                        raise ParseError("modifies 后应为变量名列表")
                    modifies.append(name)
                    if not self.accept(","):
                        break
                self.expect(";")
            else:
                break
        body = self.parse_block()
        if self.peek()[0] != "eof":
            raise ParseError("当前只支持单个 procedure，过程体之后还有多余内容")
        program = Program(_conj(requires), body, _conj(ensures))
        check_boogie_program(program, dict(params + returns), modifies)
        return program

    def parse_stmt(self):
        kind, val = self.peek()
        if val == "var":
            self.next()
            kind, name = self.next()
            if kind != "id" or name in KEYWORDS:
                raise ParseError(f"var 后应为变量名，遇到 {name!r}")
            self.expect(":")
            type_name = self.parse_type()
            self.expect(";")
            return VarDecl(name, type_name)
        if val == "assert":
            self.next()
            cond = self.parse_bexpr()
            self.expect(";")
            return Assert(cond)
        if val == "assume":
            self.next()
            cond = self.parse_bexpr()
            self.expect(";")
            return Assume(cond)
        if val == "havoc":
            self.next()
            kind, name = self.next()
            if kind != "id" or name in KEYWORDS:
                raise ParseError(f"havoc 后应为变量名，遇到 {name!r}")
            self.expect(";")
            return Havoc(name)
        if val == "skip":
            self.next()
            self.expect(";")
            return Skip()
        if val == "if":
            self.next()
            self.expect("(")
            cond = self.parse_bexpr()
            self.expect(")")
            then_body = self.parse_block()
            else_body = []
            if self.accept("else"):
                else_body = self.parse_block()
            return If(cond, then_body, else_body)
        if val == "while":
            self.next()
            self.expect("(")
            cond = self.parse_bexpr()
            self.expect(")")
            invariants = []
            while self.accept("invariant"):
                invariants.append(self.parse_bexpr())
                self.expect(";")
            if not invariants:
                raise ParseError("while 必须提供 invariant 循环不变式")
            body = self.parse_block()
            return While(cond, _conj(invariants), body)
        if kind == "id" and val not in KEYWORDS:
            name = self.next()[1]
            self.expect(":=")
            expr = self.parse_aexpr()
            self.expect(";")
            return Assign(name, expr)
        raise ParseError(f"无法识别的 Boogie 语句开头: {val!r}")


def parse_boogie(text: str) -> Program:
    return BoogieParser(text).parse_procedure()


def looks_like_boogie(text: str) -> bool:
    without_comments = re.sub(r"//[^\n]*", "", text)
    return without_comments.lstrip().startswith("procedure")
