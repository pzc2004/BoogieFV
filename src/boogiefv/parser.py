"""带规约标注的 IMP 递归下降解析器。

程序形式：
    pre <布尔表达式>;
    <语句>*
    post <布尔表达式>;

语句：
    skip;
    x = <算术表达式>;
    assert <布尔表达式>;
    if (<布尔>) { ... } else { ... }        （else 可省）
    while (<布尔>) inv <布尔> { ... }       （必须给循环不变式）

算术表达式支持整数常量、变量、+ - *、一元负号与括号；
布尔表达式支持比较（< <= > >= == !=）、&& || !、true/false 与括号。
支持 // 行注释。
"""
import re

from .imp_ast import (And, Assert, Assign, BinOp, BoolLit, Cmp, If, Imp, Not,
                      Num, Or, Program, Skip, Var, While)

KEYWORDS = {"pre", "post", "inv", "while", "if", "else", "skip", "assert",
            "true", "false", "procedure", "requires", "ensures", "modifies",
            "returns", "var", "assume", "havoc", "invariant", "int", "bool",
            "forall", "exists"}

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

    def parse_program(self) -> Program:
        self.expect("pre")
        pre = self.parse_bexpr()
        self.expect(";")
        body = []
        while self.peek()[1] != "post":
            if self.peek()[0] == "eof":
                raise ParseError("缺少 post 后条件")
            body.append(self.parse_stmt())
        self.expect("post")
        post = self.parse_bexpr()
        self.expect(";")
        if self.peek()[0] != "eof":
            raise ParseError("post 之后还有多余内容")
        return Program(pre, body, post)

    def parse_stmt(self):
        kind, val = self.peek()
        if val == "skip":
            self.next()
            self.expect(";")
            return Skip()
        if val == "assert":
            self.next()
            cond = self.parse_bexpr()
            self.expect(";")
            return Assert(cond)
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
            if not self.accept("inv"):
                raise ParseError("while 语句必须标注循环不变式：while (条件) inv 不变式 { ... }")
            inv = self.parse_bexpr()
            body = self.parse_block()
            return While(cond, inv, body)
        if kind == "id" and val not in KEYWORDS:
            name = self.next()[1]
            self.expect("=")
            expr = self.parse_aexpr()
            self.expect(";")
            return Assign(name, expr)
        raise ParseError(f"无法识别的语句开头: {val!r}")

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

    # ---- 布尔表达式：|| > && > ! > 比较/括号 ----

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

    # ---- 算术表达式：+ - > * > 一元负号/括号 ----

    def parse_aexpr(self):
        left = self.parse_term()
        while self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            left = BinOp(op, left, self.parse_term())
        return left

    def parse_term(self):
        left = self.parse_factor()
        while self.peek()[1] == "*":
            self.next()
            left = BinOp("*", left, self.parse_factor())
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


def parse(text: str) -> Program:
    return Parser(text).parse_program()
