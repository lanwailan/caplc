"""Adversarial & invariant-level tests verifying general CAPL compiler rules (not just hand-picked pitfalls)."""

import unittest

from caplc import CAPLCompiler


class TestAdversarialInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = CAPLCompiler()

    def assertRejected(self, code: str, expected_code: str):
        res = self.compiler.compile_source(code)
        codes = [d.code for d in res.diagnostics]
        self.assertFalse(res.ok, f"Expected error {expected_code}, but compilation succeeded!")
        self.assertIn(expected_code, codes, f"Expected {expected_code}, got {codes}: {[d.message for d in res.diagnostics]}")

    def test_duplicate_event_handlers(self):
        self.assertRejected("on start {} on start {}", "E5005")
        self.assertRejected("on message 0x100 {} on message 256 {}", "E5005")
        self.assertRejected("variables { msTimer t; }\non timer t {} on timer t {}", "E5005")

    def test_can_id_and_range_validation(self):
        self.assertRejected("variables { message 0x800 m; }", "E5006")
        self.assertRejected("variables { message 0x20000000x m; }", "E5006")
        self.assertRejected("on message 0x200-0x100 {}", "E5006")
        self.assertRejected("on message 0x100-0x200x {}", "E5006")

    def test_transitive_wait_in_event_handler(self):
        code = """
        void leaf() { testWaitForTimeout(10); }
        void mid() { leaf(); }
        on message 0x100 { mid(); }
        """
        self.assertRejected(code, "E5020")

    def test_testcase_call_context(self):
        self.assertRejected("testcase A() {}\ntestcase B() { A(); }", "E5021")
        self.assertRejected("testcase A() {}\ntestfunction F() { A(); }", "E5021")

    def test_non_const_global_and_event_local_init(self):
        self.assertRejected("variables { int a = 5; int b = a + 1; }", "E4014")
        self.assertRejected("variables { int g = 1; }\non start { int x = g + 1; }", "E4014")

    def test_return_struct_and_array_disallowed(self):
        self.assertRejected("variables { struct S { int a; }; }\nstruct S f() { struct S s; return s; }", "E4021")
        self.assertRejected("int[] f() { int a[2]; return a; }", "E4021")

    def test_ambiguous_ref_overload(self):
        self.assertRejected("void f(int x) {}\nvoid f(int& x) {}", "E4010")

    def test_strict_operator_type_checking(self):
        self.assertRejected("variables { struct S { int a; }; struct S a, b; }\non start { if (a == b) {} }", "E4062")
        self.assertRejected("variables { struct S { int a; }; struct S a, b; }\non start { a + b; }", "E4061")
        self.assertRejected("variables { message 0x100 m; }\non start { -m; }", "E4061")
        self.assertRejected('on start { int x; x = write("hi"); }', "E4092")
        self.assertRejected("on start { int x; x = 10 / 0; }", "E4066")

    def test_lexer_and_decl_invariants(self):
        self.assertRejected("variables { int x = 089; }", "E1012")
        self.assertRejected("variables { long m[long] = {1, 2}; }", "E4017")
        self.assertRejected("void foo(int a[][]) {}", "E4015")
        self.assertRejected("variables { struct Empty {}; }", "E3033")
        self.assertRejected("variables { enum Empty {}; }", "E3033")
        self.assertRejected('on key "a" {}', "E3053")

    def test_message_payload_bounds(self):
        self.assertRejected("variables { message 0x100 m; }\non start { m.byte(-1) = 1; }", "E4063")
        self.assertRejected("variables { message 0x100 m; }\non start { m.byte(64) = 1; }", "E4063")
        self.assertRejected("variables { message 0x100 m; }\non start { m.qword(60) = 1; }", "E4063")


if __name__ == "__main__":
    unittest.main()
