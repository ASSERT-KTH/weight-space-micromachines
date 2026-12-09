"""minic: compile a restricted Python module to a CPU v2 program (loopcpu/cpu2.py): ROM + initial RAM.

The same source file is ordinary Python: imported natively it is the program's reference semantics; compiled, it runs
on the CPU (reference interpreter cpu2.Machine, or the compiled circuit). Tests run both and compare.

Source subset (no recursion, no floats, no negative values: SUB saturates at 0 on the CPU, so a program must never
let a value go negative -- the native-vs-compiled tests catch it):
  module level   UPPER = <int expression>          compile-time constant (inlined)
                 name = <int>                      global scalar (a RAM word, persists across tokens)
                 name = arr(n) | arr(n, [v, ...])  global array (RAM)
                 def f(p, ...): ...                function; the entry is on_token(c) -> output word (0 = silent)
  statements     x = e   A[i] = e   x op= e   if / elif / else   while   for i in range(a, b[, step])
                 break   continue   return [e]   f(...)   pass   global ...   assert (ignored when compiled)
  expressions    int literals, names, A[i], + - * // %, f(...), min(a, b), max(a, b), a if c else b
                 x * y needs y < 1024 (a constant operand is moved right); x // y, x % y need 1 <= y < 8192, x // y < 1024
  conditions     < <= > >= == != (chains too), and, or, not, bare expressions (!= 0), True, False
Registers: R0 = 0, R1 = on_token's argument, R2 = its result; every function gets a static block of registers
(params, locals, result, link, temporaries) disjoint from the blocks of every function that can be active below it.

    python3 loopcpu/minic.py PROG.py      -> program size and register / RAM use
"""
import ast, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu2 as C


class CompileError(Exception):
    pass


class Program:
    def __init__(self, rom, mem, gaddr, layout, nreg, src):
        self.rom, self.mem, self.gaddr, self.layout, self.nreg, self.src = rom, mem, gaddr, layout, nreg, src

    def machine(self, sp=None):
        sp = sp or C.Spec2()
        assert len(self.mem) <= sp.NM, f"program needs {len(self.mem)} RAM words, spec has {sp.NM}"
        assert self.nreg <= sp.NR, f"program needs {self.nreg} registers, spec has {sp.NR}"
        return C.Machine(sp, self.rom, self.mem)

    def stats(self):
        return dict(rom=len(self.rom), ram=len(self.mem), regs=self.nreg)


def _is_upper(n): return n.isupper() or (n[0] == "_" and n[1:].isupper())


class Func:
    def __init__(self, node):
        self.node, self.name = node, node.name
        self.params = [a.arg for a in node.args.args]
        self.globals_decl = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Global): self.globals_decl |= set(n.names)
        self.calls = set()
        self.code = []                     # list of instructions / labels with symbolic registers
        self.ntemp = 0
        self.locals = list(self.params)


class Compiler:
    def __init__(self, src, entry="on_token"):
        self.src = src
        self.tree = ast.parse(src)
        self.entry = entry
        self.consts, self.gscal, self.garr, self.ginit, self.funcs = {}, {}, {}, [], {}
        self.nlab = 0
        self._module()

    # ---------------------------------------------------------------- module level
    def _const_eval(self, e):
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, bool)): return int(e.value)
        if isinstance(e, ast.Name) and e.id in self.consts: return self.consts[e.id]
        if isinstance(e, ast.Name) and e.id in self.garr and not (hasattr(self, "f") and e.id in self.f.locals):
            return self.garr[e.id][0]                                        # an array name is its base address
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub): return -self._const_eval(e.operand)
        if isinstance(e, ast.BinOp):
            a, b = self._const_eval(e.left), self._const_eval(e.right)
            return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.FloorDiv: lambda: a // b,
                    ast.Mod: lambda: a % b, ast.Pow: lambda: a ** b, ast.LShift: lambda: a << b}[type(e.op)]()
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ("len",) and isinstance(e.args[0], ast.Name):
            return len(self.ginit_of(e.args[0].id))
        raise CompileError(f"line {getattr(e, 'lineno', '?')}: not a compile-time constant: {ast.dump(e)[:80]}")

    def ginit_of(self, name):
        a, n = self.garr[name]; return self.ginit[a:a + n]

    def _module(self):
        for st in self.tree.body:
            if isinstance(st, (ast.Import, ast.ImportFrom)): continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant): continue     # docstring
            if isinstance(st, ast.FunctionDef): self.funcs[st.name] = Func(st); continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                name, v = st.targets[0].id, st.value
                if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "arr":
                    n = self._const_eval(v.args[0])
                    init = [0] * n
                    if len(v.args) > 1:
                        a1 = v.args[1]
                        if isinstance(a1, (ast.List, ast.Tuple)):
                            vals = [self._const_eval(x) for x in a1.elts]
                            assert len(vals) <= n, f"{name}: {len(vals)} initial values for {n} words"
                            init[:len(vals)] = vals
                        else:
                            init = [self._const_eval(a1)] * n
                    self.garr[name] = (len(self.ginit), n); self.ginit += init
                elif _is_upper(name):
                    self.consts[name] = self._const_eval(v)
                else:
                    self.gscal[name] = len(self.ginit); self.ginit.append(self._const_eval(v))
                continue
            raise CompileError(f"line {st.lineno}: unsupported module-level statement")
        for v in self.ginit:
            if not 0 <= v < C.WMAX: raise CompileError(f"initial RAM value {v} out of range")
        if self.entry not in self.funcs: raise CompileError(f"no entry function {self.entry}")

    # ---------------------------------------------------------------- helpers
    def label(self):
        self.nlab += 1; return ("LABEL", self.nlab)

    def emit(self, *ins): self.f.code.append(tuple(ins))

    def place(self, lab): self.f.code.append(lab)

    def temp(self):
        r = ("T", self.f.name, self.tdepth); self.tdepth += 1
        self.f.ntemp = max(self.f.ntemp, self.tdepth); return r

    def free(self, r):
        if isinstance(r, tuple) and r[0] == "T":
            assert r[2] == self.tdepth - 1, "temporaries freed out of order"
            self.tdepth -= 1

    def is_local(self, name):
        f = self.f
        return name not in f.globals_decl and name not in self.consts and (name in f.locals or name not in self.gscal)

    def local(self, name):
        if name not in self.f.locals: self.f.locals.append(name)
        if self.f.name == self.entry and name == self.f.params[0]: return ("R", 1)
        return ("P", self.f.name, name)

    def err(self, node, msg): raise CompileError(f"{self.f.name}, line {getattr(node, 'lineno', '?')}: {msg}")

    # ---------------------------------------------------------------- operands
    def const_of(self, e):
        try: return self._const_eval(e)
        except (CompileError, KeyError, ZeroDivisionError, TypeError): return None

    def as_reg(self, e):
        """-> (register, is_temp): e's value in a register (no code if e is a local name)."""
        if isinstance(e, ast.Name) and self.is_local(e.id) and e.id not in self.consts:
            if e.id not in self.f.locals: self.err(e, f"'{e.id}' read before assignment")
            return self.local(e.id), False
        c = self.const_of(e)
        if c == 0: return ("R", 0), False
        t = self.temp(); self.expr(e, t); return t, True

    def as_Y(self, e):
        """-> (register, imm, temp-or-None) with value = R[register] + imm."""
        c = self.const_of(e)
        if c is not None: return ("R", 0), c, None
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
            c = self.const_of(e.right)
            if c is not None:
                r, t = self.as_reg(e.left); return r, (c if isinstance(e.op, ast.Add) else -c), (r if t else None)
            if isinstance(e.op, ast.Add):
                c = self.const_of(e.left)
                if c is not None:
                    r, t = self.as_reg(e.right); return r, c, (r if t else None)
        r, t = self.as_reg(e); return r, 0, (r if t else None)

    def index_terms(self, idx):
        """index expression -> (registers [<= 2], imm, temps) with value = sum(R[r]) + imm."""
        c = self.const_of(idx)
        if c is not None: return [], c, []
        if isinstance(idx, ast.BinOp) and isinstance(idx.op, (ast.Add, ast.Sub)):
            cr = self.const_of(idx.right)
            if cr is not None:
                regs, imm, ts = self.index_terms(idx.left)
                return regs, imm + (cr if isinstance(idx.op, ast.Add) else -cr), ts
            if isinstance(idx.op, ast.Add):
                cl = self.const_of(idx.left)
                if cl is not None:
                    regs, imm, ts = self.index_terms(idx.right); return regs, imm + cl, ts
                ra, ta = self.as_reg(idx.left); rb, tb = self.as_reg(idx.right)
                return [ra, rb], 0, [x for x, t in ((rb, tb), (ra, ta)) if t]
        r, t = self.as_reg(idx)
        return [r], 0, [r] if t else []

    def addr(self, e):
        """Subscript address -> (a, b, imm, temps) with address = R[a] + R[b] + imm. The array is a global (fixed base)
        or a parameter holding a base address."""
        if not isinstance(e.value, ast.Name): self.err(e, "subscript of a non-name")
        idx = e.slice.value if isinstance(e.slice, ast.Index) else e.slice
        name = e.value.id
        if name in self.garr and not (name in self.f.locals and name in self.f.params):
            regs, imm, ts = self.index_terms(idx); base_reg, imm = None, imm + self.garr[name][0]
        elif self.is_local(name) and name in self.f.locals:
            regs, imm, ts = self.index_terms(idx); base_reg = self.local(name)
        else:
            self.err(e, f"subscript of '{name}', not an array or an array parameter")
        if base_reg is not None:
            if len(regs) == 2:                               # fold the two index registers into one temporary
                t = self.temp(); self.emit("ADD", t, regs[0], regs[1], 0)
                regs = [t]; ts = [t] + ts                     # freed first (LIFO): t was allocated last
            regs = [base_reg] + regs
        regs = regs + [("R", 0)] * (2 - len(regs))
        return regs[0], regs[1], imm, ts

    # ---------------------------------------------------------------- expressions
    BIN = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.FloorDiv: "DIV", ast.Mod: "MOD"}

    def expr(self, e, dst):
        c = self.const_of(e)
        if c is not None:
            if not 0 <= c < C.WMAX: self.err(e, f"constant {c} out of range")
            self.emit("ADD", dst, ("R", 0), ("R", 0), c); return
        if isinstance(e, ast.Name):
            if self.is_local(e.id):
                r, _ = self.as_reg(e)
                if r != dst: self.emit("ADD", dst, r, ("R", 0), 0)
            else:
                self.emit("LD", dst, ("R", 0), ("R", 0), self.gscal[e.id])
            return
        if isinstance(e, ast.Subscript):
            a, b, imm, ts = self.addr(e); self.emit("LD", dst, a, b, imm)
            for t in ts: self.free(t)
            return
        if isinstance(e, ast.BinOp) and type(e.op) in self.BIN:
            op = self.BIN[type(e.op)]
            L, R_ = e.left, e.right
            if op in ("ADD", "MUL") and self.const_of(L) is not None: L, R_ = R_, L      # a constant goes to Y
            ra, ta = self.as_reg(L)
            rb, imm, tb = self.as_Y(R_)
            self.emit(op, dst, ra, rb, imm)
            if tb is not None: self.free(tb)
            if ta: self.free(ra)
            return
        if isinstance(e, ast.Call):
            fn = e.func.id if isinstance(e.func, ast.Name) else None
            if fn in ("min", "max"):
                if len(e.args) != 2: self.err(e, "min / max take two arguments")
                ra, ta = self.as_reg(e.args[0]); rb, imm, tb = self.as_Y(e.args[1])
                left, done = self.label(), self.label()                             # compare first: dst may be an operand
                self.emit("JLT" if fn == "min" else "JGE", ra, rb, imm, left)       # X < Y (min) / X >= Y (max): take X
                self.emit("ADD", dst, rb, ("R", 0), imm); self.emit("JMP", done)
                self.place(left); self.emit("ADD", dst, ra, ("R", 0), 0)
                self.place(done)
                if tb is not None: self.free(tb)
                if ta: self.free(ra)
                return
            self.call(e)
            self.emit("ADD", dst, ("V", fn), ("R", 0), 0)
            return
        if isinstance(e, ast.IfExp):
            other, done = self.label(), self.label()
            self.cond(e.test, other, False); self.expr(e.body, dst); self.emit("JMP", done)
            self.place(other); self.expr(e.orelse, dst); self.place(done)
            return
        if isinstance(e, (ast.Compare, ast.BoolOp)) or (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not)):
            no, done = self.label(), self.label()
            self.cond(e, no, False); self.emit("ADD", dst, ("R", 0), ("R", 0), 1); self.emit("JMP", done)
            self.place(no); self.emit("ADD", dst, ("R", 0), ("R", 0), 0); self.place(done)
            return
        self.err(e, f"unsupported expression {type(e).__name__}")

    def call(self, e):
        fn = e.func.id
        if fn not in self.funcs: self.err(e, f"unknown function {fn}")
        g = self.funcs[fn]
        if fn == self.entry: self.err(e, "the entry function cannot be called")
        if len(e.args) != len(g.params): self.err(e, f"{fn} takes {len(g.params)} arguments")
        self.f.calls.add(fn)
        has_call = any(isinstance(n, ast.Call) and getattr(n.func, "id", None) not in ("min", "max")
                       for a in e.args for n in ast.walk(a))
        if has_call:                                         # evaluate into temporaries first (a call may clobber params)
            ts = [self.temp() for _ in e.args]
            for a, t in zip(e.args, ts): self.expr(a, t)
            for p, t in zip(g.params, ts): self.emit("ADD", ("P", fn, p), t, ("R", 0), 0)
            for t in reversed(ts): self.free(t)
        else:
            for a, p in zip(e.args, g.params): self.expr(a, ("P", fn, p))
        ret = self.label()
        self.emit("ADD", ("L", fn), ("R", 0), ("R", 0), ret)    # link = return address (resolved at assembly)
        self.emit("JMP", ("ENTRY", fn))
        self.place(ret)

    # ---------------------------------------------------------------- conditions
    CMP = {ast.Lt: "JLT", ast.GtE: "JGE", ast.Eq: "JEQ", ast.NotEq: "JNE"}
    NEG = {"JLT": "JGE", "JGE": "JLT", "JEQ": "JNE", "JNE": "JEQ"}
    MIRROR = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE, ast.Eq: ast.Eq, ast.NotEq: ast.NotEq}

    def cond(self, e, lab, jump_if):
        """Jump to lab iff bool(e) == jump_if; otherwise fall through."""
        if isinstance(e, ast.Constant):
            if bool(e.value) == jump_if: self.emit("JMP", lab)
            return
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not): return self.cond(e.operand, lab, not jump_if)
        if isinstance(e, ast.BoolOp):
            is_and = isinstance(e.op, ast.And)
            if is_and != jump_if:                            # and->False / or->True: any operand decides
                for v in e.values: self.cond(v, lab, jump_if)
            else:                                            # and->True / or->False: all operands needed
                skip = self.label()
                for v in e.values[:-1]: self.cond(v, skip, not jump_if)
                self.cond(e.values[-1], lab, jump_if)
                self.place(skip)
            return
        if isinstance(e, ast.Compare):
            if len(e.ops) > 1:                               # a < b < c  ->  a < b and b < c
                parts = [ast.Compare(left=l, ops=[o], comparators=[r]) for l, o, r in
                         zip([e.left] + e.comparators[:-1], e.ops, e.comparators)]
                for p in parts: ast.copy_location(p, e)
                return self.cond(ast.copy_location(ast.BoolOp(op=ast.And(), values=parts), e), lab, jump_if)
            L, op, R_ = e.left, type(e.ops[0]), e.comparators[0]
            if op not in self.MIRROR: self.err(e, "unsupported comparison")
            if self.const_of(L) is not None and self.const_of(R_) is None: L, R_, op = R_, L, self.MIRROR[op]
            ra, ta = self.as_reg(L)
            rb, imm, tb = self.as_Y(R_)
            if op == ast.LtE: j, imm = "JLT", imm + 1         # X <= Y  <=>  X < Y + 1
            elif op == ast.Gt: j, imm = "JGE", imm + 1        # X > Y   <=>  X >= Y + 1
            else: j = self.CMP[op]
            if not jump_if: j = self.NEG[j]
            self.emit(j, ra, rb, imm, lab)
            if tb is not None: self.free(tb)
            if ta: self.free(ra)
            return
        ra, ta = self.as_reg(e)
        self.emit("JNE" if jump_if else "JEQ", ra, ("R", 0), 0, lab)
        if ta: self.free(ra)

    # ---------------------------------------------------------------- statements
    def store(self, target, value_node=None, value_reg=None):
        if value_reg is None:
            if isinstance(target, ast.Name) and self.is_local(target.id):
                self.expr(value_node, self.local(target.id)); return
            value_reg, vt = self.as_reg(value_node)
        else:
            vt = False
        if isinstance(target, ast.Name):
            if self.is_local(target.id): self.emit("ADD", self.local(target.id), value_reg, ("R", 0), 0)
            else: self.emit("ST", value_reg, ("R", 0), ("R", 0), self.gscal[target.id])
        elif isinstance(target, ast.Subscript):
            a, b, imm, ts = self.addr(target)
            self.emit("ST", value_reg, a, b, imm)
            for t in ts: self.free(t)
        else:
            self.err(target, "unsupported assignment target")
        if vt: self.free(value_reg)

    def stmts(self, body):
        for s in body: self.stmt(s)

    def stmt(self, s):
        if isinstance(s, (ast.Pass, ast.Global, ast.Assert)): return
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant): return                                    # docstring
            if isinstance(s.value, ast.Call): self.call(s.value); return
            self.err(s, "expression statement")
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1: self.err(s, "one target per assignment")
            t = s.targets[0]
            if isinstance(t, ast.Name) and self.is_local(t.id) and t.id not in self.f.locals: self.f.locals.append(t.id)
            self.store(t, s.value); return
        if isinstance(s, ast.AugAssign):
            t = s.target
            load = ast.Name(id=t.id, ctx=ast.Load()) if isinstance(t, ast.Name) else ast.Subscript(value=t.value, slice=t.slice, ctx=ast.Load())
            v = ast.BinOp(left=ast.copy_location(load, s), op=s.op, right=s.value)
            self.store(t, ast.copy_location(v, s)); return
        if isinstance(s, ast.If):
            other, done = self.label(), self.label()
            self.cond(s.test, other, False); self.stmts(s.body)
            if s.orelse:
                self.emit("JMP", done); self.place(other); self.stmts(s.orelse); self.place(done)
            else:
                self.place(other)
            return
        if isinstance(s, ast.While):
            top, end = self.label(), self.label()
            self.place(top); self.cond(s.test, end, False)
            self.loops.append((top, end)); self.stmts(s.body); self.loops.pop()
            self.emit("JMP", top); self.place(end); return
        if isinstance(s, ast.For):
            it = s.iter
            if not (isinstance(it, ast.Call) and getattr(it.func, "id", None) == "range" and isinstance(s.target, ast.Name)):
                self.err(s, "only 'for name in range(...)'")
            a = it.args[0] if len(it.args) > 1 else ast.Constant(value=0)
            b = it.args[1] if len(it.args) > 1 else it.args[0]
            step = self.const_of(it.args[2]) if len(it.args) > 2 else 1
            if not step: self.err(s, "range step must be a non-zero constant")
            i = s.target.id
            if i not in self.f.locals: self.f.locals.append(i)
            ri = self.local(i)
            bc = self.const_of(b)
            if bc is not None and bc < 0: self.err(s, "range bound must be >= 0 (words are unsigned)")
            if bc is None and not (isinstance(b, ast.Name) and self.is_local(b.id)):
                hid = f"_end{self.nlab}"; self.f.locals.append(hid); self.expr(b, self.local(hid)); b = ast.Name(id=hid, ctx=ast.Load())
            self.expr(a, ri)
            top, cont, end = self.label(), self.label(), self.label()
            self.place(top)
            test = ast.Compare(left=ast.Name(id=i, ctx=ast.Load()), ops=[ast.Lt() if step > 0 else ast.Gt()], comparators=[b])
            self.cond(ast.copy_location(test, s), end, False)
            self.loops.append((cont, end)); self.stmts(s.body); self.loops.pop()
            self.place(cont)
            if step > 0: self.emit("ADD", ri, ri, ("R", 0), step)
            else: self.emit("SUB", ri, ri, ("R", 0), -step)
            self.emit("JMP", top); self.place(end); return
        if isinstance(s, ast.Break): self.emit("JMP", self.loops[-1][1]); return
        if isinstance(s, ast.Continue): self.emit("JMP", self.loops[-1][0]); return
        if isinstance(s, ast.Return):
            if self.f.name == self.entry:
                if s.value is not None: self.expr(s.value, ("R", 2))
                self.emit("HALT")
            else:
                if s.value is not None: self.expr(s.value, ("V", self.f.name))
                self.emit("JR", ("L", self.f.name), ("R", 0), 0)
            return
        self.err(s, f"unsupported statement {type(s).__name__}")

    # ---------------------------------------------------------------- whole program
    def compile(self):
        for name, f in self.funcs.items():
            self.f, self.tdepth, self.loops = f, 0, []
            self.place(("ENTRY", name))
            self.stmts(f.node.body)
            if name == self.entry: self.emit("HALT")
            else: self.emit("JR", ("L", name), ("R", 0), 0)
            assert self.tdepth == 0
        # reachable functions and their call graph (no recursion)
        order, seen, onstack = [], set(), set()

        def visit(n):
            if n in onstack: raise CompileError(f"recursion through {n}")
            if n in seen: return
            onstack.add(n)
            for m in sorted(self.funcs[n].calls): visit(m)
            onstack.discard(n); seen.add(n); order.append(n)
        visit(self.entry)
        order.reverse()                                      # callers before callees
        # registers: block(f) = [params, locals, V, L, temps]; base(f) = max over callers of their end
        blocks, base = {}, {}
        for n in order:
            f = self.funcs[n]
            regs = [("P", n, v) for v in f.locals if not (n == self.entry and v == f.params[0])]
            if n != self.entry: regs += [("V", n), ("L", n)]
            regs += [("T", n, i) for i in range(f.ntemp)]
            blocks[n] = regs
            callers = [m for m in order if n in self.funcs[m].calls]
            base[n] = max([base[m] + len(blocks[m]) for m in callers] or [3])
        phys = {("R", 0): 0, ("R", 1): 1, ("R", 2): 2}
        for n in order:
            for i, r in enumerate(blocks[n]): phys[r] = base[n] + i
        nreg = max([base[n] + len(blocks[n]) for n in order] + [3])
        # layout: entry first, then the others; resolve labels
        code = []
        for n in order: code += self.funcs[n].code
        addr, rom = {}, []
        for x in code:
            if x[0] in ("LABEL", "ENTRY"): addr[x] = len(rom)
            else: rom.append(x)

        def R(r):
            if r not in phys: raise CompileError(f"unallocated register {r}")
            return phys[r]

        def V(v): return addr[v] if isinstance(v, tuple) else v
        out = []
        for x in rom:
            o = x[0]
            if o == "HALT": out.append(("HALT", 0, 0, 0, 0, 0))
            elif o == "JMP": out.append(("JMP", 0, 0, 0, 0, V(x[1])))
            elif o == "JR": out.append(("JR", 0, R(x[1]), R(x[2]), x[3], 0))
            elif o in ("JLT", "JGE", "JEQ", "JNE"): out.append((o, 0, R(x[1]), R(x[2]), x[3], V(x[4])))
            else: out.append((o, R(x[1]), R(x[2]), R(x[3]), V(x[4]), 0))
        for ins in out:
            if not -(1 << 20) < ins[4] < (1 << 20): raise CompileError(f"immediate {ins[4]} out of range")
        layout = {"scalars": dict(self.gscal), "arrays": dict(self.garr), "base": base, "blocks": {n: len(b) for n, b in blocks.items()},
                  "funcs": {n: addr[("ENTRY", n)] for n in order}}
        return Program(out, list(self.ginit), dict(self.gscal), layout, nreg, self.src)


def compile_file(path, entry="on_token"):
    return Compiler(open(path).read(), entry).compile()


def load_native(path):
    """Import the program source as a plain Python module (its reference semantics)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("prog_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    p = compile_file(sys.argv[1])
    print(p.stats(), p.layout["blocks"])
