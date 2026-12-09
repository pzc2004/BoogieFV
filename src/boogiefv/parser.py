"""Boogie++ 的词法分析与表达式解析（递归下降）。

这一层只负责把 token 流解析成表达式；过程头、规约子句和语句由
boogie_parser.BoogieParser 继承本类后补全。
"""
import re

from .ast_nodes import And, BinOp, BoolLit, Cmp, Not, Num, Or, Var

KEYWORDS = {"while", "if", "else", "skip", "assert", "true", "false",
            "procedure", "requires", "ensures", "modifies", "returns", "var",
            "assume", "havoc", "invariant", "int", "bool", "forall", "exists",
            "div", "mod"}

TOKEN_RE = re.compile(r"""
    (?P<ws>\s+|//[^\n]*)                       # 空白与注释
  | (?P<num>\d+)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>:=|::|==>|&&|\|\||==|!=|<=|>=|[-+*/=<>!();,:\[\]{}])
""", re.VERBOSE)


class ParseError(Exception):
    pass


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


class Parser:
    def __init__(self, text: str):
        self.tokens, self.token_lines = tokenize(text)
        self.pos = 0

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

    # ---- 布尔表达式：|| > && > ! > 比较/括号/量词 ----

    def parse_bexpr(self):
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.accept("||"):
            left = Or(left, self.parse_and())
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.accept("&&"):
            left = And(left, self.parse_not())
        return left

    def parse_not(self):
        if self.accept("!"):
            return Not(self.parse_not())
        return self.parse_batom()

    def parse_batom(self):
        if self.accept("true"):
            return BoolLit(True)
        if self.accept("false"):
            return BoolLit(False)
        if self.peek()[1] == "(":
            saved = self.pos
            try:
                self.next()
                inner = self.parse_bexpr()
                self.expect(")")
                return inner
            except ParseError:
                self.pos = saved  # 括号里其实是算术表达式，回退后按比较处理
        left = self.parse_aexpr()
        op = self.next()[1]
        if op not in ("<", "<=", ">", ">=", "==", "!="):
            raise ParseError(f"布尔表达式中期望比较运算符，实际遇到 {op!r}")
        right = self.parse_aexpr()
        return Cmp(op, left, right)

    # ---- 算术表达式：+ - > * div mod > 一元负号/括号 ----

    def parse_aexpr(self):
        left = self.parse_term()
        while self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            left = BinOp(op, left, self.parse_term())
        return left

    def parse_term(self):
        left = self.parse_factor()
        while self.peek()[1] in ("*", "div", "mod"):
            op = self.next()[1]
            left = BinOp(op, left, self.parse_factor())
        return left

    def parse_factor(self):
        kind, val = self.next()
        if kind == "num":
            return Num(int(val))
        if kind == "id" and val not in KEYWORDS:
            return Var(val)
        if val == "-":
            operand = self.parse_factor()
            if isinstance(operand, Num):
                return Num(-operand.value)
            return BinOp("-", Num(0), operand)
        if val == "(":
            inner = self.parse_aexpr()
            self.expect(")")
            return inner
        raise ParseError(f"算术表达式中无法识别的 token: {val!r}")
