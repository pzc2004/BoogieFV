"""Boogie++ 的词法分析与表达式解析（递归下降）。

这一层只负责把 token 流解析成表达式；过程头、规约子句和语句由
boogie_parser.BoogieParser 继承本类后补全。
"""
import re

from .ast_nodes import (And, BExpr, BinOp, BitsEq, BoolLit, BoolVar, Cmp, Expr, FloatLit,
                      FloatPred, FuncApp, Imp, Ite, Not, Num, Old, Or, Var)

KEYWORDS = {"while", "if", "else", "skip", "barrier", "assert", "true", "false",
            "procedure", "requires", "ensures", "modifies", "returns", "var",
            "assume", "havoc", "invariant", "int", "bool", "forall", "exists",
            "div", "mod", "bv8", "bv16", "bv32", "bv64", "f32", "call", "function", "axiom"}
# old 是上下文关键字：后面紧跟 ( 才是 old(...)；isnan / isinf / isfinite / samebits 同理
FLOAT_PREDS = {"isnan", "isinf", "isfinite"}

TOKEN_RE = re.compile(r"""
    (?P<ws>\s+|//[^\n]*)                       # 空白与注释
  | (?P<flt>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)
  | (?P<num>\d+)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>:=|::|==>|&&|\|\||==|!=|<=|>=|[-+*/=<>!();,:\[\]{}])
""", re.VERBOSE)


class ParseError(Exception):
    pass


def neg_float(lit: FloatLit) -> FloatLit:
    """浮点字面量取负：有位模式时翻转符号位，否则在十进制文本前加负号。"""
    text = lit.text[1:] if lit.text.startswith("-") else "-" + lit.text
    bits = None if lit.bits is None else lit.bits ^ 0x80000000
    return FloatLit(text, bits)


def tokenize(text: str):
    tokens = []
    lines = []
    pos = 0
    line = 1
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise ParseError(f"位置 {pos} 附近无法识别字符: {text[pos:pos+20]!r}")
        pos = m.end()
        if m.lastgroup != "ws":
            tokens.append((m.lastgroup, m.group()))
            lines.append(line)
        line += m.group().count("\n")
    tokens.append(("eof", ""))
    lines.append(line)
    return tokens, lines


CMP_OPS = ("<", "<=", ">", ">=", "==", "!=")


class Parser:
    def __init__(self, text: str):
        self.tokens, self.token_lines = tokenize(text)
        self.pos = 0
        self.declared = {}     # 变量名 -> 类型，解析时用来区分 int 变量和 bool 变量
        self.functions = {}    # 已声明的未解释函数：函数名 -> FuncDecl
        self.bare_arith = 0    # > 0 表示在括号里：允许出现不带比较的算术表达式

    def peek(self):
        return self.tokens[self.pos]

    def next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def accept(self, value: str):
        if self.peek()[1] == value:
            self.next()
            return True
        return False

    def expect(self, value: str):
        kind, val = self.next()
        if val != value:
            raise ParseError(f"期望 {value!r}，实际遇到 {val!r}（第 {self.pos} 个 token）")

    def parse_block(self):
        self.expect("{")
        stmts = []
        while not self.accept("}"):
            if self.peek()[0] == "eof":
                raise ParseError("语句块缺少 }")
            line = self.token_lines[self.pos]
            stmt = self.parse_stmt()
            stmt.line = line
            stmts.append(stmt)
        return stmts

    # ---- 表达式：算术与布尔共用一套语法 ----
    #
    #   bexpr   := or ['==>' bexpr]                 （==> 由 BoogieParser 追加）
    #   or      := and ('||' and)*
    #   and     := not ('&&' not)*
    #   not     := '!' not | atom
    #   atom    := operand [比较运算符 operand] | 布尔操作数
    #   operand := term (('+' | '-') term)*
    #   term    := unary (('*' | '/' | 'div' | 'mod') unary)*
    #   unary   := '-' unary | primary
    #   primary := 数字 | 变量 | '(' 任意表达式 ')'
    #
    # 括号里的内容可以是算术也可以是布尔：解析完由外层决定怎么用，不再靠异常回退。
    # 标识符的类型看 self.declared（过程参数和已见到的 var 声明），声明为 bool 的解析成布尔变量。

    def variable(self, name):
        return BoolVar(name) if self.declared.get(name) == "bool" else Var(name)

    def parse_any(self):
        """括号里的内容：算术表达式或布尔表达式都行。"""
        self.bare_arith += 1
        try:
            return self.parse_bexpr()
        finally:
            self.bare_arith -= 1

    def parse_bexpr(self):
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.accept("||"):
            left = self._connect(Or, left, self.parse_and())
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.accept("&&"):
            left = self._connect(And, left, self.parse_not())
        return left

    def _is_bool(self, node) -> bool:
        """布尔上下文里的节点：布尔表达式，或者返回 bool 的未解释函数应用。"""
        return isinstance(node, BExpr) or (isinstance(node, FuncApp)
                                           and self.functions[node.name].ret == "bool")

    def parse_not(self):
        if self.accept("!"):
            operand = self.parse_not()
            if not self._is_bool(operand):
                raise ParseError("! 的操作数必须是布尔表达式")
            return Not(operand)
        return self.parse_batom()

    def _connect(self, cls, left, right):
        if not self._is_bool(left) or not self._is_bool(right):
            raise ParseError("算术表达式不能直接参与 && / || / ==>")
        return cls(left, right)

    def _compare(self, op, left, right):
        left_bool, right_bool = self._is_bool(left), self._is_bool(right)
        if left_bool and right_bool:
            same = And(Imp(left, right), Imp(right, left))
            if op == "==":
                return same
            if op == "!=":
                return Not(same)
            raise ParseError(f"布尔值之间只支持 == 和 !=，不支持 {op}")
        if left_bool or right_bool:
            raise ParseError("比较运算两侧类型不一致：一边是布尔值，一边是整数")
        return Cmp(op, left, right)

    def parse_batom(self):
        if self.accept("true"):
            return BoolLit(True)
        if self.accept("false"):
            return BoolLit(False)
        left = self.parse_operand()
        op = self.peek()[1]
        if op in CMP_OPS:
            self.next()
            return self._compare(op, left, self.parse_operand())
        if isinstance(left, FuncApp) and self.functions[left.name].ret == "bool":
            return left
        if isinstance(left, Expr):
            if self.bare_arith:
                return left
            raise ParseError("这里需要一个布尔表达式（比较、true/false 或布尔变量）")
        return left

    # ---- 算术 ----

    def parse_aexpr(self):
        node = self.parse_operand()
        if not isinstance(node, Expr):
            raise ParseError("这里需要一个算术表达式")
        return node

    def parse_operand(self):
        """比较运算的操作数：算术表达式；括号括起来的布尔表达式也在这里返回。"""
        node = self.parse_term()
        while self.peek()[1] in ("+", "-"):
            node = self._arith(self.next()[1], node, self.parse_term())
        return node

    def parse_term(self):
        node = self.parse_unary()
        while self.peek()[1] in ("*", "/", "div", "mod"):
            node = self._arith(self.next()[1], node, self.parse_unary())
        return node

    def _arith(self, op, left, right):
        if not isinstance(left, Expr) or not isinstance(right, Expr):
            raise ParseError("布尔表达式不能参与算术运算")
        return BinOp(op, left, right)

    def parse_unary(self):
        if self.accept("-"):
            operand = self.parse_unary()
            if not isinstance(operand, Expr):
                raise ParseError("布尔表达式不能取负")
            if isinstance(operand, Num):
                return Num(-operand.value)
            if isinstance(operand, FloatLit):
                return neg_float(operand)
            if isinstance(operand, Var) and self.declared.get(operand.name) == "f32":
                return BinOp("-", FloatLit("0.0"), operand)
            return BinOp("-", Num(0), operand)
        return self.parse_primary()

    def parse_primary(self):
        kind, val = self.next()
        if kind == "num":
            return Num(int(val))
        if kind == "flt":
            return FloatLit(val)
        if kind == "id" and val in FLOAT_PREDS and self.peek()[1] == "(":
            self.next()
            inner = self.parse_aexpr()
            self.expect(")")
            return FloatPred(val, inner)
        if kind == "id" and val == "ite" and self.peek()[1] == "(":
            self.next()
            cond = self.parse_bexpr()
            self.expect(",")
            then = self.parse_aexpr()
            self.expect(",")
            other = self.parse_aexpr()
            self.expect(")")
            return Ite(cond, then, other)
        if kind == "id" and val == "samebits" and self.peek()[1] == "(":
            self.next()
            left = self.parse_aexpr()
            self.expect(",")
            right = self.parse_aexpr()
            self.expect(")")
            return BitsEq(left, right)
        if val == "old" and self.peek()[1] == "(":
            self.next()
            inner = self.parse_any()
            self.expect(")")
            return Old(inner)
        if kind == "id" and val not in KEYWORDS and val in self.functions and self.peek()[1] == "(":
            self.next()
            args = [self.parse_aexpr()]
            while self.accept(","):
                args.append(self.parse_aexpr())
            self.expect(")")
            return FuncApp(val, args)
        if kind == "id" and val not in KEYWORDS:
            return self.variable(val)
        if val == "(":
            inner = self.parse_any()
            self.expect(")")
            return inner
        raise ParseError(f"表达式中无法识别的 token: {val!r}")
