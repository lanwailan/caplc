"""Tests for multi-file .cin includes, .dbc / .vsysvar validation, DLL manifests, and CLI."""

import json
import os
import tempfile
import unittest

from caplc import CAPLCompiler, CompilationOptions
from caplc.cli import main as cli_main


SAMPLE_DBC = """
VERSION ""
NS_ :
BS_:
BU_: ECM ABS

BO_ 256 EngineData: 8 ECM
 SG_ EngineSpeed : 0|16@1+ (0.25,0) [0|16383.75] "rpm" ABS
 SG_ CoolantTemp : 16|8@1+ (1,-40) [-40|215] "degC" ABS

BO_ 512 BrakeStatus: 4 ABS
 SG_ BrakePressed : 0|1@1+ (1,0) [0|1] "" ECM
"""

SAMPLE_VSYSVAR = """<?xml version="1.0" encoding="utf-8"?>
<systemvariables version="4">
  <namespace name="" comment="">
    <namespace name="Test" comment="">
      <variable name="Enable" type="int" />
      <variable name="TargetSpeed" type="float" />
      <variable name="Label" type="string" />
    </namespace>
  </namespace>
</systemvariables>
"""


class TestDBAndIncludes(unittest.TestCase):
    def test_recursive_and_diamond_includes(self):
        with tempfile.TemporaryDirectory() as td:
            common = os.path.join(td, "common.cin")
            helper = os.path.join(td, "helper.cin")
            main_can = os.path.join(td, "main.can")

            with open(common, "w") as f:
                f.write("variables { const long kMagic = 42; }\n")
            with open(helper, "w") as f:
                f.write('includes { #include "common.cin" }\nlong getMagic() { return kMagic; }\n')
            with open(main_can, "w") as f:
                f.write(
                    'includes {\n  #include "common.cin"\n  #include "helper.cin"\n}\n'
                    'on start { write("magic=%ld", getMagic()); }\n'
                )

            res = CAPLCompiler().compile_file(main_can)
            self.assertTrue(res.ok, [d.message for d in res.diagnostics])

    def test_circular_include_detected(self):
        with tempfile.TemporaryDirectory() as td:
            a = os.path.join(td, "a.cin")
            b = os.path.join(td, "b.cin")
            with open(a, "w") as f:
                f.write('includes { #include "b.cin" }\n')
            with open(b, "w") as f:
                f.write('includes { #include "a.cin" }\n')

            res = CAPLCompiler().compile_file(a)
            self.assertFalse(res.ok)
            self.assertIn("E1005", [d.code for d in res.diagnostics])

    def test_dbc_and_vsysvar_validation(self):
        with tempfile.TemporaryDirectory() as td:
            dbc_path = os.path.join(td, "bus.dbc")
            sv_path = os.path.join(td, "vars.vsysvar")
            with open(dbc_path, "w") as f:
                f.write(SAMPLE_DBC)
            with open(sv_path, "w") as f:
                f.write(SAMPLE_VSYSVAR)

            opts = CompilationOptions(dbc_files=[dbc_path], sysvar_files=[sv_path])
            compiler = CAPLCompiler(opts)

            # Valid references
            ok_code = """
            variables { message EngineData m; }
            on message EngineData { write("rpm=%.1f", this.EngineSpeed); }
            on signal BrakePressed { @sysvar::Test::Enable = (long)$BrakePressed; }
            on sysvar sysvar::Test::TargetSpeed { write("v=%f", @this); }
            """
            res_ok = compiler.compile_source(ok_code)
            self.assertTrue(res_ok.ok, [d.message for d in res_ok.diagnostics])

            # Invalid message, invalid signal on message, invalid $signal, invalid @sysvar
            bad_code = """
            variables { message NonExistentMsg m; }
            on message EngineData { write("%f", this.WrongSigName); }
            on start {
              double x;
              x = $MissingSignal;
              @sysvar::Test::DoesNotExist = 1;
            }
            """
            res_bad = compiler.compile_source(bad_code)
            self.assertFalse(res_bad.ok)
            codes = {d.code for d in res_bad.diagnostics}
            self.assertIn("E4040", codes)
            self.assertIn("E4095", codes)
            self.assertIn("E4041", codes)
            self.assertIn("E4042", codes)

    def test_pragma_library_and_symbol_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = os.path.join(td, "dll_syms.json")
            with open(manifest, "w") as f:
                json.dump({"functions": {"SecAlgo_ComputeKey": 2}}, f)

            code = """
            includes { #pragma library("security.dll") }
            on start {
              long k;
              k = SecAlgo_ComputeKey(0x1234, 1);
            }
            """
            res = CAPLCompiler(CompilationOptions(symbol_manifests=[manifest])).compile_source(code)
            self.assertTrue(res.ok, [d.message for d in res.diagnostics])
            self.assertEqual(res.warning_count, 0)

            # Wrong arity against manifest
            bad = """
            includes { #pragma library("security.dll") }
            on start { SecAlgo_ComputeKey(1); }
            """
            res_bad = CAPLCompiler(CompilationOptions(symbol_manifests=[manifest])).compile_source(bad)
            self.assertFalse(res_bad.ok)
            self.assertIn("E4050", [d.code for d in res_bad.diagnostics])

    def test_cli_formats_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            ok_file = os.path.join(td, "ok.can")
            bad_file = os.path.join(td, "bad.can")
            with open(ok_file, "w") as f:
                f.write('on start { write("ok"); }\n')
            with open(bad_file, "w") as f:
                f.write('#define X 1\non start { printf("bad"); }\n')

            self.assertEqual(cli_main([ok_file, "--format", "json"]), 0)
            self.assertEqual(cli_main([bad_file, "--format", "vector"]), 1)
            self.assertEqual(cli_main([bad_file, "--format", "sarif"]), 1)


if __name__ == "__main__":
    unittest.main()
