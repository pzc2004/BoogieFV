"""Boogie 核心语法的递归下降解析器。

当前支持单个 procedure 的形式：

procedure f(x: int, y: int) returns (r: int)
  requires P;
  ensures Q;
{
  var i: int;
  var a: [int]int;
  i := 0;
  a[i] := 1;
  while (i < y)
    invariant I;
  {
    ...
  }
}

表达式支持 map 读取 a[i] 与更新 a[i := v]；布尔表达式支持 forall/exists。
单过程模型没有全局变量，modifies 子句没有意义，直接报错而不是悄悄忽略。
"""
from .ast_nodes import (And, Assert, Assign, Assume, Axiom, Barrier, BExpr, BoolAssign, BoolLit,
                        Call, FuncDecl, Havoc, If, Imp, Procedure, Program, Quantifier, Select,
                        Skip, Store, Var, VarDecl, While, free_vars)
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
        """在 ||/&& 之外，增加右结合的 Boogie 蕴含 ==>。"""
        left = self.parse_or()
        if self.accept("==>"):
            right = self.parse_bexpr()
            if not self._is_bool(left) or not self._is_bool(right):
                raise ParseError("==> 的两侧必须是布尔表达式")
            return Imp(left, right)
        return left

    def parse_type(self):
        if self.accept("["):
            key = self.parse_type()
            self.expect("]")
            value = self.parse_type()
            return f"[{key}]{value}"
        kind, value = self.next()
        if value not in ("int", "bool", "bv8", "bv16", "bv32", "bv64", "f32"):
            raise ParseError(f"目前只支持 int/bool/bv8/bv16/bv32/bv64/f32 及其 map 类型，遇到 {value!r}")
        return value

    def parse_primary(self):
        """在基础操作数之后接上 map 的下标：a[i] 读取，a[i := v] 更新。"""
        expr = super().parse_primary()
        while self.peek()[1] == "[":
            self.next()
            index = self.parse_aexpr()
            if self.accept(":="):
                value = self.parse_aexpr()
                self.expect("]")
                expr = Store(expr, index, value)
            else:
                self.expect("]")
                expr = Select(expr, index)
        return expr

    def parse_batom(self):
        kind, val = self.peek()
        if val in ("forall", "exists"):
            self.next()
            bound = []
            while True:
                kind, name = self.next()
                if kind != "id" or name in KEYWORDS:
                    raise ParseError(f"量词绑定变量处期望变量名，遇到 {name!r}")
                self.expect(":")
                bound.append((name, self.parse_type()))
                if not self.accept(","):
                    break
            self.expect("::")
            body = self.parse_bexpr()
            if not isinstance(body, BExpr):
                raise ParseError("量词体必须是布尔表达式")
            return Quantifier(val, bound, body)
        return super().parse_batom()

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
            self.declared[name] = type_name
            if not self.accept(","):
                break
        return params

    def parse_procedure(self, globals_: dict) -> Procedure:
        self.expect("procedure")
        kind, name = self.next()
        if kind != "id" or name in KEYWORDS:
            raise ParseError("procedure 后缺少过程名")
        line = self.token_lines[self.pos - 1]
        self.declared = dict(globals_)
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
        decreases = None
        while True:
            if self.accept("requires"):
                requires.append(self.parse_bexpr())
                self.expect(";")
            elif self.accept("ensures"):
                ensures.append(self.parse_bexpr())
                self.expect(";")
            elif self.accept("decreases"):
                if decreases is not None:
                    raise ParseError(f"过程 {name} 的 decreases 只能写一次")
                decreases = self.parse_aexpr()
                self.expect(";")
            elif self.accept("modifies"):
                while True:
                    kind, var = self.next()
                    if kind != "id" or var in KEYWORDS:
                        raise ParseError(f"modifies 后应为变量名，遇到 {var!r}")
                    modifies.append(var)
                    if not self.accept(","):
                        break
                self.expect(";")
            else:
                break
        body = self.parse_block()
        return Procedure(name, params, returns, _conj(requires), _conj(ensures), modifies, body, line,
                         decreases)

    def parse_program(self) -> Program:
        """一个源文件：全局变量声明 + 未解释函数与公理 + 若干过程。最后一个过程是入口。

        函数要声明在使用它的过程和公理之前。公理里的自由变量必须显式用 forall 绑定。
        """
        program = Program()
        while self.peek()[0] != "eof":
            if self.peek()[1] == "function":
                self.next()
                kind, name = self.next()
                if kind != "id" or name in KEYWORDS:
                    raise ParseError(f"function 后应为函数名，遇到 {name!r}")
                self.expect("(")
                saved, self.declared = self.declared, {}
                params = self.parse_typed_vars()
                self.declared = saved
                self.expect(")")
                self.expect(":")
                ret = self.parse_type()
                if name in program.functions or name in program.globals:
                    raise ParseError(f"函数名重复或与全局变量重名: {name}")
                decl = FuncDecl(name, params, ret)
                program.functions[name] = decl
                self.functions[name] = decl      # 函数体里可以出现自己（递归定义由类型检查拒绝）
                body = None
                if self.accept("{"):
                    saved, self.declared = self.declared, dict(program.globals)
                    self.declared.update(params)
                    try:
                        body = self.parse_any()
                    finally:
                        self.declared = saved
                    self.expect("}")
                else:
                    self.expect(";")
                decl.body = body
            elif self.peek()[1] == "axiom":
                self.next()
                self.declared = dict(program.globals)
                formula = self.parse_bexpr()
                self.expect(";")
                unbound = free_vars(formula) - set(program.globals)
                if unbound:
                    raise ParseError(f"axiom 里的自由变量 {', '.join(sorted(unbound))} 要用 forall 显式声明")
                program.axioms.append(Axiom(formula))
            elif self.peek()[1] == "var":
                self.next()
                kind, name = self.next()
                if kind != "id" or name in KEYWORDS:
                    raise ParseError(f"var 后应为变量名，遇到 {name!r}")
                self.expect(":")
                program.globals[name] = self.parse_type()
                self.expect(";")
            elif self.peek()[1] == "procedure":
                program.procedures.append(self.parse_procedure(program.globals))
            else:
                raise ParseError(f"顶层只支持 var、function、axiom 和 procedure，遇到 {self.peek()[1]!r}")
        if not program.procedures:
            raise ParseError("至少需要一个 procedure")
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
            self.declared[name] = type_name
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
        if val == "call":
            self.next()
            kind, first = self.next()
            if kind != "id" or first in KEYWORDS:
                raise ParseError(f"call 后应为过程名或返回值变量名，遇到 {first!r}")
            returns = []
            if self.peek()[1] == "(":
                name = first   # call f(a)
            else:
                returns.append(first)   # call r := f(a) 或 call r1, r2 := f(a)
                while self.accept(","):
                    kind, var = self.next()
                    if kind != "id" or var in KEYWORDS:
                        raise ParseError(f"call 的返回值处应为变量名，遇到 {var!r}")
                    returns.append(var)
                self.expect(":=")
                kind, name = self.next()
                if kind != "id" or name in KEYWORDS:
                    raise ParseError(f"call 后应为过程名，遇到 {name!r}")
            self.expect("(")
            args = []
            if self.peek()[1] != ")":
                args.append(self.parse_any())
                while self.accept(","):
                    args.append(self.parse_any())
            self.expect(")")
            self.expect(";")
            return Call(name, args, returns)
        if val == "skip":
            self.next()
            self.expect(";")
            return Skip()
        if val == "barrier":
            self.next()
            self.expect(";")
            return Barrier()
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
            variant = None
            if self.accept("decreases"):
                variant = self.parse_aexpr()
                self.expect(";")
            body = self.parse_block()
            return While(cond, _conj(invariants), body, variant=variant)
        if kind == "id" and val not in KEYWORDS:
            name = self.next()[1]
            indices = []
            while self.accept("["):
                indices.append(self.parse_aexpr())
                self.expect("]")
            self.expect(":=")
            if not indices and self.declared.get(name) == "bool":
                cond = self.parse_bexpr()
                self.expect(";")
                return BoolAssign(name, cond)
            expr = self.parse_aexpr()
            self.expect(";")
            if not indices:
                return Assign(name, expr)
            # a[i][j] := v  翻译成整图赋值  a := a[i := a[i][j := v]]
            value = expr
            for level in range(len(indices) - 1, -1, -1):
                base = Var(name)
                for outer in indices[:level]:
                    base = Select(base, outer)
                value = Store(base, indices[level], value)
            return Assign(name, value)
        raise ParseError(f"无法识别的 Boogie 语句开头: {val!r}")


def parse_boogie(text: str) -> Program:
    program = BoogieParser(text).parse_program()
    check_boogie_program(program)
    return program
