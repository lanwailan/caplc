"""Tests validating full legal Vector CAPL syntax and semantics."""

import unittest

from caplc import CAPLCompiler, CompilationOptions


def compile_ok(code: str, **kwargs):
    compiler = CAPLCompiler(CompilationOptions(**kwargs))
    res = compiler.compile_source(code, filename="valid_test.can")
    if not res.ok:
        msg = "\n".join(f"{d.code} ({d.span.line}:{d.span.col}): {d.message}" for d in res.diagnostics)
        raise AssertionError(f"Expected valid CAPL to compile cleanly, got errors:\n{msg}")
    return res


class TestValidCAPL(unittest.TestCase):
    def test_complete_can_and_canfd_node(self):
        code = """
        /*@!Encoding:65001*/
        includes
        {
        }

        variables
        {
          const dword kCycleMs = 50;
          const int kMaxRetries = 3;
          msTimer tCyclic;
          message 0x100 txMsg = { dlc = 8, byte(0) = 0xAA, byte(1) = 0x55 };
          message 0x18DAF110x extMsg;
          canFDMessage 0x200 fdMsg = { dlc = 15, FDF = 1, BRS = 1 };
          long rxCount = 0;
        }

        on preStart
        {
          write("Node %s preStart", %NODE_NAME%);
        }

        on start
        {
          setTimer(tCyclic, kCycleMs);
        }

        on timer tCyclic
        {
          txMsg.byte(2) = (byte)(rxCount & 0xFF);
          output(txMsg);
          fdMsg.dword(0) = 0x11223344;
          fdMsg.qword(8) = 0x0102030405060708ULL;
          output(fdMsg);
          setTimer(tCyclic, kCycleMs);
        }

        on message 0x100-0x1FF
        {
          if (this.dir == RX && this.dlc >= 4)
          {
            rxCount++;
            write("ID=0x%X DLC=%d B0=0x%02X", this.id, this.dlc, this.byte(0));
          }
        }

        on message CAN1.*
        {
          if (this.FDF == 1)
          {
            write("FD frame len=%d", this.DataLength);
          }
        }

        on errorFrame
        {
          write("CAN error frame on ch=%d", this.can);
        }

        on busOff
        {
          resetCan();
        }
        """
        res = compile_ok(code)
        self.assertEqual(res.warning_count, 0)

    def test_structs_align_enums_and_layout(self):
        code = """
        variables
        {
          _align(1) struct PacketHeader
          {
            byte version;
            word length;
            dword seqNo;
          };

          struct DefaultAligned
          {
            byte tag;
            dword value;
          };

          enum State
          {
            STATE_INIT = 0,
            STATE_RUN = 1,
            STATE_ERR = 2
          }

          struct PacketHeader gHdr;
          enum State gState = STATE_INIT;
          byte gRaw[7];
        }

        on start
        {
          dword sz1, sz2, off;
          sz1 = __size_of(struct PacketHeader);
          sz2 = __size_of(struct DefaultAligned);
          off = __offset_of(struct PacketHeader, seqNo);
          gHdr.version = 1;
          gHdr.length = 256;
          gHdr.seqNo = 42;
          memcpy(gRaw, gHdr);
          gState = State::STATE_RUN;
          write("state=%s sz1=%lu sz2=%lu off=%lu", gState.name(), sz1, sz2, off);
        }
        """
        res = compile_ok(code)
        self.assertEqual(res.analyzer.structs["PacketHeader"].byte_size, 7)
        self.assertEqual(res.analyzer.structs["PacketHeader"].field_offsets["seqNo"], 3)
        self.assertEqual(res.analyzer.structs["DefaultAligned"].byte_size, 8)
        self.assertEqual(res.analyzer.structs["DefaultAligned"].field_offsets["value"], 4)

    def test_associative_arrays_and_range_for(self):
        code = """
        variables
        {
          long idToCount[long];
          char[32] dict[char[]];
          char dict2[char[]][32];
        }

        on start
        {
          idToCount[0x100] = 1;
          idToCount[0x200] = 2;
          strncpy(dict["ECU1"], "Engine", 32);
          strncpy(dict2["ECU2"], "ABS", 32);

          if (idToCount.containsKey(0x100))
          {
            write("size=%d", idToCount.size());
          }

          for (long k : idToCount)
          {
            write("0x%lX -> %ld", k, idToCount[k]);
          }

          for (char[] name : dict)
          {
            write("%s -> %s", name, dict[name]);
          }
        }
        """
        compile_ok(code)

    def test_overloading_references_and_implicit_void(self):
        code = """
        variables
        {
          enum bool { false = 0, true = 1 };
        }

        swapBytes(byte& a, byte& b)
        {
          byte tmp;
          tmp = a;
          a = b;
          b = tmp;
        }

        void logValue(int v)
        {
          write("int=%d", v);
        }

        void logValue(float v)
        {
          write("float=%.2f", v);
        }

        void logValue(char s[])
        {
          write("str=%s", s);
        }

        on start
        {
          byte x = 1, y = 2;
          enum bool flag = true;
          swapBytes(x, y);
          logValue((int)x);
          logValue(3.14f);
          logValue("ok");
          if (flag == true)
          {
            callLaterHelper();
          }
        }

        // Defined AFTER caller — valid in CAPL (two-pass function resolution)
        callLaterHelper()
        {
          write("called successfully");
        }
        """
        compile_ok(code)

    def test_tfs_test_module_and_diagnostics(self):
        code = """
        variables
        {
          diagRequest ECU.ExtendedSession_Start reqExt;
          diagResponse ECU.ExtendedSession_Start respExt;
        }

        export testfunction TF_EnterExtendedSession()
        {
          long rc;
          testStep("DIAG", "Sending ExtendedSession request");
          reqExt.SetParameter("SessionType", 3);
          diagSendRequest(reqExt);
          rc = testWaitForDiagResponse(reqExt, 2000);
          if (rc == 1)
          {
            diagGetLastResponse(reqExt, respExt);
            if (respExt.IsPositiveResponse())
            {
              testStepPass("DIAG", "Positive response received");
            }
            else
            {
              testStepFail("DIAG", "Negative response NRC=0x%02X", respExt.GetResponseCode());
            }
          }
          else
          {
            testStepFail("DIAG", "Timeout waiting for diag response");
          }
        }

        export testcase TC_UDS_SessionCheck()
        {
          testCaseTitle("TC_001", "Verify UDS Extended Session");
          TF_EnterExtendedSession();
          @sysvar::Test::Done = 1;
          testWaitForTimeout(100);
        }

        void MainTest()
        {
          testGroupBegin("UDS Gate", "CI gate UDS test suite");
          TC_UDS_SessionCheck();
          testGroupEnd();
        }
        """
        compile_ok(code)

    def test_sysvar_signal_lin_ethernet_handlers(self):
        code = """
        on sysvar sysvar::Ignition::State
        {
          long st;
          st = @this;
          write("Ignition=%ld", st);
        }

        on sysvar_update Test::Trigger
        {
          @sysvar::Test::Ack = @this;
        }

        on signal EngineSpeed
        {
          double rpm;
          rpm = $EngineSpeed;
          write("RPM=%.1f raw=%ld", rpm, $EngineSpeed.raw);
        }

        on linFrame 0x12
        {
          write("LIN byte0=0x%02X", this.byte(0));
        }

        on ethernetPacket *
        {
          if (this.L4Protocol == 17)
          {
            write("UDP pkt len=%lu", this.packetLength);
          }
        }

        on key 'r'
        {
          write("Key r pressed");
        }

        on key F5
        {
          write("F5 pressed");
        }
        """
        compile_ok(code)


if __name__ == "__main__":
    unittest.main()
