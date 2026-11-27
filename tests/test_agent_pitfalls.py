"""Tests covering 35+ classic LLM / AI-agent C-vs-CAPL mistakes that fail in Vector CANoe."""

import unittest

from caplc import CAPLCompiler, CompilationOptions


def compile_code(code: str, **kwargs):
    compiler = CAPLCompiler(CompilationOptions(**kwargs))
    return compiler.compile_source(code, filename="agent_test.can")


class TestAgentPitfalls(unittest.TestCase):
    def assertHasCode(self, code: str, expected_code: str, expect_fail: bool = True, **kwargs):
        res = compile_code(code, **kwargs)
        codes = [d.code for d in res.diagnostics]
        if expect_fail:
            self.assertFalse(res.ok, f"Expected failure with {expected_code}, but succeeded! diags={codes}")
        self.assertIn(expected_code, codes, f"Expected {expected_code} in {codes}. Full:\n" + "\n".join(f"{d.code}: {d.message}" for d in res.diagnostics))
        return res

    # ---- Preprocessor mistakes ----
    def test_01_hash_define_rejected(self):
        self.assertHasCode('#define MAX_LEN 64\nvariables { int x; }', "E1001")

    def test_02_hash_ifdef_rejected(self):
        self.assertHasCode('#ifdef DEBUG\nvariables { int x; }\n#endif', "E1002")

    def test_03_include_outside_includes_block(self):
        self.assertHasCode('#include "common.cin"\nvariables { int x; }', "E1003")

    def test_04_pragma_once_rejected(self):
        self.assertHasCode('includes {\n  #pragma once\n}\nvariables {}', "E1002")

    def test_05_multiple_includes_blocks(self):
        self.assertHasCode('includes {}\nincludes {}\nvariables {}', "E1004")

    # ---- Global / Block declaration order mistakes ----
    def test_06_global_var_outside_variables_block(self):
        self.assertHasCode('int gCounter = 0;\non start { gCounter++; }', "E3001")

    def test_07_c99_declaration_after_statement(self):
        self.assertHasCode(
            'on start {\n  write("hi");\n  int x = 1;\n  write("%d", x);\n}',
            "E3010",
        )

    def test_08_c99_for_loop_inline_declaration(self):
        self.assertHasCode(
            'on start {\n  for (int i = 0; i < 10; i++) {\n    write("%d", i);\n  }\n}',
            "E3011",
        )

    def test_09_multiple_variables_blocks(self):
        self.assertHasCode('variables { int a; }\nvariables { int b; }', "E3003")

    # ---- Pointer mistakes ----
    def test_10_pointer_variable_rejected(self):
        self.assertHasCode('variables { int *ptr; }', "E3020")

    def test_11_pointer_parameter_rejected(self):
        self.assertHasCode('void foo(char *buf) { }', "E3020")

    def test_12_pointer_arrow_operator_rejected(self):
        self.assertHasCode(
            'variables { struct S { int a; }; struct S s; }\non start { s->a = 1; }',
            "E2002",
        )

    def test_13_unary_address_of_at_call_site_rejected(self):
        self.assertHasCode(
            'void inc(int& x) { x++; }\non start { int v; v = 1; inc(&v); }',
            "E3021",
        )

    def test_14_pointer_dereference_rejected(self):
        self.assertHasCode('on start { int x; x = 1; *x = 2; }', "E3020")

    # ---- Forbidden C/C++ keywords & types ----
    def test_15_static_keyword_rejected(self):
        self.assertHasCode('on start { static int cnt = 0; cnt++; }', "E2001")

    def test_16_typedef_rejected(self):
        self.assertHasCode('variables { typedef int MyInt; }', "E2003")

    def test_17_union_rejected(self):
        self.assertHasCode('variables { union U { int a; float b; }; }', "E2004")

    def test_18_sizeof_rejected(self):
        self.assertHasCode('on start { byte b[8]; long n; n = sizeof(b); }', "E2007")

    def test_19_goto_rejected(self):
        self.assertHasCode('on start { goto done; done: write("x"); }', "E2005")

    def test_20_unsigned_short_rejected(self):
        self.assertHasCode('variables { unsigned int x = 1; }', "E2008")

    def test_21_c_stdint_types_rejected(self):
        self.assertHasCode('variables { uint32_t id = 0x100; }', "E2009")

    def test_22_bool_true_false_without_enum_rejected(self):
        self.assertHasCode('on start { int ok; ok = true; }', "E2006")

    def test_23_null_rejected(self):
        self.assertHasCode('on start { long x; x = NULL; }', "E2006")

    def test_24_missing_struct_keyword_on_var(self):
        self.assertHasCode(
            'variables {\n  struct Point { int x; int y; };\n  Point p;\n}',
            "E4008",
        )

    # ---- Forbidden C stdlib functions ----
    def test_25_printf_rejected(self):
        self.assertHasCode('on start { printf("hello %d", 1); }', "E2010")

    def test_26_memset_rejected(self):
        self.assertHasCode('on start { byte buf[8]; memset(buf, 0, 8); }', "E2010")

    def test_27_strcpy_strcmp_sprintf_rejected(self):
        self.assertHasCode('on start { char a[16]; strcpy(a, "hi"); }', "E2010")
        self.assertHasCode('on start { char a[16]; sprintf(a, "%d", 1); }', "E2010")
        self.assertHasCode('on start { char a[16]; if (strcmp(a, "hi") == 0) {} }', "E2010")

    # ---- CAPL structural & semantic mistakes ----
    def test_28_forward_declaration_prototype_rejected(self):
        self.assertHasCode('void helper(int x);\nvoid helper(int x) { write("%d", x); }', "E3040")

    def test_29_testcase_cannot_have_return_type_or_return_value(self):
        self.assertHasCode('testcase int TC_Bad() { }', "E3060")
        self.assertHasCode('testcase TC_RetVal() { return 1; }', "E4070")

    def test_30_testfunction_cannot_return_value(self):
        self.assertHasCode('testfunction TF_Bad() { return 0; }', "E4070")

    def test_31_wait_function_inside_event_handler_rejected(self):
        self.assertHasCode(
            'on message 0x100 {\n  testWaitForTimeout(100);\n}',
            "E5020",
        )

    def test_32_this_outside_event_handler_rejected(self):
        self.assertHasCode('void helper() { write("%d", this.id); }', "E5010")
        self.assertHasCode('on start { write("%d", this.id); }', "E5010")

    def test_33_vla_non_const_array_size_rejected(self):
        self.assertHasCode('void foo(int n) { byte buf[n]; }', "E4015")

    def test_34_int_16bit_overflow_warning(self):
        res = self.assertHasCode(
            'variables { int timeoutMs = 60000; }',
            "W4001",
            expect_fail=False,
        )
        self.assertTrue(any("16-bit" in d.message for d in res.diagnostics))

    def test_35_string_direct_assignment_and_equality_rejected(self):
        self.assertHasCode('on start { char s[16]; s = "hello"; }', "E4093")
        self.assertHasCode('on start { char a[16] = "x"; char b[16] = "x"; if (a == b) {} }', "E4062")

    def test_36_invalid_align_value_rejected(self):
        self.assertHasCode('variables { _align(3) struct Bad { byte a; }; }', "E3030")

    def test_37_const_mutation_rejected(self):
        self.assertHasCode('variables { const int K = 10; }\non start { K = 20; }', "E4091")

    def test_38_output_non_message_rejected(self):
        self.assertHasCode('on start { int x; x = 1; output(x); }', "E4053")

    def test_39_settimer_non_timer_rejected(self):
        self.assertHasCode('on start { int t; setTimer(t, 100); }', "E4054")

    def test_40_undeclared_timer_in_on_timer(self):
        self.assertHasCode('on timer missingTimer { write("tick"); }', "E5001")

    def test_41_elcount_on_scalar_rejected(self):
        self.assertHasCode('on start { int x; long n; n = elcount(x); }', "E4055")

    def test_42_format_string_arg_mismatch_warning(self):
        self.assertHasCode(
            'on start { write("a=%d b=%s", 1); }',
            "W4060",
            expect_fail=False,
        )


if __name__ == "__main__":
    unittest.main()
