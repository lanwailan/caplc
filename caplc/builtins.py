"""Comprehensive Vector CAPL built-in function, constant, and object-member registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .types import (
    ArrayType,
    CAPLType,
    ObjectType,
    T_ANY,
    T_BYTE,
    T_CHAR,
    T_DOUBLE,
    T_DWORD,
    T_FLOAT,
    T_INT,
    T_INT64,
    T_LONG,
    T_QWORD,
    T_STRING,
    T_VOID,
    T_WORD,
)

T_MSG = ObjectType("message", "*")
T_FDMSG = ObjectType("canFDMessage", "*")
T_TIMER = ObjectType("timer", None)
T_MSTIMER = ObjectType("msTimer", None)
T_DIAGREQ = ObjectType("diagRequest", "*")
T_DIAGRESP = ObjectType("diagResponse", "*")
T_SIGNAL = ObjectType("signal", "*")
T_SYSVAR = ObjectType("sysvar", "*")
T_LINFRAME = ObjectType("linFrame", "*")
T_ETHPKT = ObjectType("ethernetPacket", None)
T_BYTE_ARR = ArrayType(T_BYTE, None)
T_LONG_ARR = ArrayType(T_LONG, None)
T_DWORD_ARR = ArrayType(T_DWORD, None)
T_FLOAT_ARR = ArrayType(T_FLOAT, None)
T_DOUBLE_ARR = ArrayType(T_DOUBLE, None)


@dataclass(frozen=True)
class BuiltinSig:
    """Signature for a single overload of a CAPL built-in function."""
    params: Tuple[CAPLType, ...]
    ret: CAPLType
    min_args: Optional[int] = None   # if None, equals len(params)
    variadic: bool = False
    format_arg_index: Optional[int] = None  # index of printf-style format string
    is_wait_func: bool = False       # TFS wait functions forbidden in `on ...` handlers!
    is_test_only: bool = False       # Test Feature Set functions


@dataclass
class BuiltinFunc:
    name: str
    overloads: List[BuiltinSig] = field(default_factory=list)
    category: str = "general"


class BuiltinRegistry:
    """Registry of ~450+ Vector CANoe/CANalyzer/vTESTstudio CAPL built-in functions."""

    def __init__(self) -> None:
        self._funcs: Dict[str, BuiltinFunc] = {}
        self._lower_index: Dict[str, str] = {}
        self._register_all()

    def add(
        self,
        name: str,
        params: Tuple[CAPLType, ...],
        ret: CAPLType,
        *,
        min_args: Optional[int] = None,
        variadic: bool = False,
        format_arg_index: Optional[int] = None,
        is_wait_func: bool = False,
        is_test_only: bool = False,
        category: str = "general",
        aliases: Tuple[str, ...] = (),
    ) -> None:
        sig = BuiltinSig(
            params=params,
            ret=ret,
            min_args=min_args,
            variadic=variadic,
            format_arg_index=format_arg_index,
            is_wait_func=is_wait_func,
            is_test_only=is_test_only,
        )
        for nm in (name, *aliases):
            if nm not in self._funcs:
                self._funcs[nm] = BuiltinFunc(name=nm, overloads=[], category=category)
                self._lower_index[nm.lower()] = nm
            self._funcs[nm].overloads.append(sig)

    def lookup(self, name: str) -> Optional[BuiltinFunc]:
        if name in self._funcs:
            return self._funcs[name]
        # Vector CANoe allows case-variant legacy names for many built-in APIs
        # (e.g. `elCount`/`elcount`, `TestStepPass`/`testStepPass`, `DiagSendRequest`/`diagSendRequest`)
        canon = self._lower_index.get(name.lower())
        if canon is not None:
            # Allow exact case-insensitive match for known dual-cased Vector families
            if name[0].lower() == canon[0].lower() or canon.lower().startswith(
                ("test", "diag", "sys", "elcount", "can", "lin", "eth", "fr", "j1939", "someip", "doip", "chk")
            ):
                return self._funcs[canon]
        return None

    def lookup_case_mismatch(self, name: str) -> Optional[str]:
        """Return canonical name if `name` differs only in casing."""
        if name in self._funcs:
            return None
        return self._lower_index.get(name.lower())

    def all_names(self) -> Set[str]:
        return set(self._funcs.keys())

    def _register_all(self) -> None:
        a = self.add

        # ==================== 1. General / Output / Logging ====================
        a("write", (T_STRING,), T_VOID, variadic=True, format_arg_index=0, category="general")
        a("writeEx", (T_LONG, T_LONG, T_STRING), T_VOID, variadic=True, format_arg_index=2, category="general")
        a("writeLineEx", (T_LONG, T_LONG, T_STRING), T_VOID, variadic=True, format_arg_index=2, category="general")
        a("writeClear", (T_LONG,), T_VOID, min_args=0, category="general")
        a("writeCreate", (T_STRING,), T_DWORD, category="general")
        a("writeDestroy", (T_DWORD,), T_VOID, category="general")
        a("writeConfigure", (T_LONG, T_LONG, T_LONG, T_STRING), T_VOID, min_args=2, category="general")
        a("writeTextColor", (T_LONG, T_LONG, T_LONG, T_LONG), T_VOID, category="general")
        a("writeTextBkgColor", (T_LONG, T_LONG, T_LONG, T_LONG), T_VOID, category="general")
        a("writeDbgLevel", (T_LONG, T_STRING), T_VOID, variadic=True, format_arg_index=1, category="general")
        a("setWriteDbgLevel", (T_LONG,), T_VOID, category="general")
        a("stop", (), T_VOID, category="general")
        a("stopMeasurement", (), T_VOID, category="general")
        a("deferStop", (T_DWORD,), T_VOID, category="general")
        a("completeStop", (), T_VOID, category="general")
        a("runError", (T_LONG, T_LONG), T_VOID, min_args=1, category="general")
        a("halt", (), T_VOID, category="general")
        a("keyPressed", (), T_LONG, category="general")
        a("beep", (T_LONG, T_LONG), T_VOID, min_args=0, category="general")
        a("setBusContext", (T_DWORD,), T_DWORD, category="general")
        a("getBusContext", (), T_DWORD, category="general")
        a("getBusNameContext", (T_STRING,), T_DWORD, category="general")
        a("getProfileInt", (T_STRING, T_STRING, T_LONG, T_STRING), T_LONG, category="general")
        a("getProfileFloat", (T_STRING, T_STRING, T_DOUBLE, T_STRING), T_DOUBLE, category="general")
        a("getProfileString", (T_STRING, T_STRING, T_STRING, T_STRING, T_LONG, T_STRING), T_LONG, category="general")
        a("writeProfileInt", (T_STRING, T_STRING, T_LONG, T_STRING), T_LONG, category="general")
        a("writeProfileFloat", (T_STRING, T_STRING, T_DOUBLE, T_STRING), T_LONG, category="general")
        a("writeProfileString", (T_STRING, T_STRING, T_STRING, T_STRING), T_LONG, category="general")
        a("sysExec", (T_STRING, T_STRING), T_LONG, min_args=1, category="general")
        a("sysExecCmd", (T_STRING, T_STRING), T_LONG, min_args=1, category="general")
        a("getAbsFilePath", (T_STRING, T_STRING, T_DWORD), T_LONG, category="general")
        a("registerUserFile", (T_STRING, T_LONG), T_LONG, min_args=1, category="general")
        a("startLogging", (T_STRING, T_LONG), T_VOID, min_args=0, category="general")
        a("stopLogging", (T_STRING, T_LONG), T_VOID, min_args=0, category="general")
        a("setLogFileName", (T_STRING, T_STRING), T_VOID, min_args=1, category="general")
        a("writeToLog", (T_STRING,), T_VOID, variadic=True, format_arg_index=0, category="general")
        a("writeToLogEx", (T_STRING,), T_VOID, variadic=True, format_arg_index=0, category="general")
        a("replayStart", (T_STRING,), T_VOID, category="general")
        a("replayStop", (T_STRING,), T_VOID, category="general")
        a("replaySuspend", (T_STRING,), T_VOID, category="general")
        a("replayResume", (T_STRING,), T_VOID, category="general")
        a("replayState", (T_STRING,), T_LONG, category="general")

        # ==================== 2. Intrinsics / Array / Memory / Struct ====================
        a("elcount", (T_ANY,), T_LONG, aliases=("elCount",), category="intrinsic")
        a("__size_of", (T_ANY,), T_DWORD, category="intrinsic")
        a("__alignment_of", (T_ANY,), T_DWORD, category="intrinsic")
        a("__offset_of", (T_ANY, T_ANY), T_DWORD, category="intrinsic")
        a("__is_signed", (T_ANY,), T_LONG, category="intrinsic")
        a("__max", (T_ANY,), T_DOUBLE, category="intrinsic")
        a("__min", (T_ANY,), T_DOUBLE, category="intrinsic")
        a("memcpy", (T_ANY, T_ANY), T_VOID, category="memory")
        a("memcpy", (T_ANY, T_ANY, T_DWORD), T_VOID, category="memory")
        a("memcpy_off", (T_ANY, T_DWORD, T_ANY, T_DWORD, T_DWORD), T_VOID, category="memory")
        a("memcpy_h2n", (T_ANY, T_ANY), T_VOID, category="memory")
        a("memcpy_n2h", (T_ANY, T_ANY), T_VOID, category="memory")
        a("memcmp", (T_ANY, T_ANY, T_DWORD), T_LONG, min_args=2, category="memory")
        a("swapWord", (T_WORD,), T_WORD, category="memory")
        a("swapInt", (T_INT,), T_INT, category="memory")
        a("swapDWord", (T_DWORD,), T_DWORD, category="memory")
        a("swapLong", (T_LONG,), T_LONG, category="memory")
        a("swapQWord", (T_QWORD,), T_QWORD, category="memory")
        a("swapInt64", (T_INT64,), T_INT64, category="memory")
        a("swapFloat", (T_FLOAT,), T_FLOAT, category="memory")
        a("swapDouble", (T_DOUBLE,), T_DOUBLE, category="memory")
        a("interpretAsFloat", (T_DWORD,), T_FLOAT, category="memory")
        a("interpretAsDouble", (T_QWORD,), T_DOUBLE, category="memory")
        a("interpretAsDword", (T_FLOAT,), T_DWORD, category="memory")
        a("interpretAsQword", (T_DOUBLE,), T_QWORD, category="memory")

        # ==================== 3. String & Regex Functions ====================
        a("strlen", (T_STRING,), T_LONG, category="string")
        a("strncpy", (T_STRING, T_STRING, T_LONG), T_VOID, category="string")
        a("strncpy_off", (T_STRING, T_LONG, T_STRING, T_LONG), T_VOID, category="string")
        a("strncat", (T_STRING, T_STRING, T_LONG), T_VOID, category="string")
        a("strncmp", (T_STRING, T_STRING, T_LONG), T_LONG, min_args=2, category="string")
        a("strncmp_off", (T_STRING, T_LONG, T_STRING, T_LONG, T_LONG), T_LONG, category="string")
        a("snprintf", (T_STRING, T_LONG, T_STRING), T_LONG, variadic=True, format_arg_index=2, category="string")
        a("strstr", (T_STRING, T_STRING), T_LONG, category="string")
        a("strstr_off", (T_STRING, T_LONG, T_STRING), T_LONG, category="string")
        a("strstr_regex", (T_STRING, T_STRING), T_LONG, category="string")
        a("strstr_regex_off", (T_STRING, T_LONG, T_STRING), T_LONG, category="string")
        a("str_match_regex", (T_STRING, T_STRING), T_LONG, category="string")
        a("str_replace", (T_STRING, T_STRING, T_STRING), T_LONG, category="string")
        a("str_replace_regex", (T_STRING, T_STRING, T_STRING), T_LONG, category="string")
        a("substr_cpy", (T_STRING, T_STRING, T_LONG, T_LONG, T_LONG), T_VOID, category="string")
        a("substr_cpy_off", (T_STRING, T_LONG, T_STRING, T_LONG, T_LONG, T_LONG), T_VOID, category="string")
        a("toUpper", (T_STRING, T_STRING, T_LONG), T_VOID, category="string")
        a("toUpper", (T_CHAR,), T_CHAR, category="string")
        a("toLower", (T_STRING, T_STRING, T_LONG), T_VOID, category="string")
        a("toLower", (T_CHAR,), T_CHAR, category="string")
        a("ltoa", (T_LONG, T_STRING, T_LONG), T_VOID, category="string")
        a("_gcvt", (T_DOUBLE, T_LONG, T_STRING), T_VOID, category="string")
        a("atol", (T_STRING,), T_LONG, category="string")
        a("_atoi64", (T_STRING,), T_INT64, category="string")
        a("atodbl", (T_STRING,), T_DOUBLE, category="string")
        a("strtol", (T_STRING, T_LONG, T_LONG), T_LONG, min_args=1, category="string")
        a("strtoul", (T_STRING, T_LONG, T_LONG), T_DWORD, min_args=1, category="string")
        a("strtod", (T_STRING, T_LONG), T_DOUBLE, min_args=1, category="string")
        a("strtoi64", (T_STRING, T_LONG, T_LONG), T_INT64, min_args=1, category="string")
        a("strtoui64", (T_STRING, T_LONG, T_LONG), T_QWORD, min_args=1, category="string")
        a("mbstrncpy", (T_STRING, T_STRING, T_LONG), T_VOID, category="string")
        a("encodeString", (T_BYTE_ARR, T_LONG, T_STRING, T_LONG), T_LONG, category="string")
        a("decodeString", (T_STRING, T_LONG, T_BYTE_ARR, T_LONG, T_LONG), T_LONG, min_args=4, category="string")

        # ==================== 4. Math Functions ====================
        a("abs", (T_DOUBLE,), T_DOUBLE, category="math")
        a("abs", (T_LONG,), T_LONG, category="math")
        a("abs", (T_INT64,), T_INT64, category="math")
        a("labs", (T_LONG,), T_LONG, category="math")
        a("_min", (T_DOUBLE, T_DOUBLE), T_DOUBLE, aliases=("min",), category="math")
        a("_max", (T_DOUBLE, T_DOUBLE), T_DOUBLE, aliases=("max",), category="math")
        a("sin", (T_DOUBLE,), T_DOUBLE, category="math")
        a("cos", (T_DOUBLE,), T_DOUBLE, category="math")
        a("tan", (T_DOUBLE,), T_DOUBLE, category="math")
        a("arcsin", (T_DOUBLE,), T_DOUBLE, aliases=("asin",), category="math")
        a("arccos", (T_DOUBLE,), T_DOUBLE, aliases=("acos",), category="math")
        a("arctan", (T_DOUBLE,), T_DOUBLE, aliases=("atan",), category="math")
        a("atan2", (T_DOUBLE, T_DOUBLE), T_DOUBLE, category="math")
        a("sinh", (T_DOUBLE,), T_DOUBLE, category="math")
        a("cosh", (T_DOUBLE,), T_DOUBLE, category="math")
        a("tanh", (T_DOUBLE,), T_DOUBLE, category="math")
        a("sqrt", (T_DOUBLE,), T_DOUBLE, category="math")
        a("exp", (T_DOUBLE,), T_DOUBLE, category="math")
        a("ln", (T_DOUBLE,), T_DOUBLE, aliases=("log",), category="math")
        a("log10", (T_DOUBLE,), T_DOUBLE, category="math")
        a("_pow", (T_DOUBLE, T_DOUBLE), T_DOUBLE, aliases=("pow",), category="math")
        a("_floor", (T_DOUBLE,), T_DOUBLE, aliases=("floor",), category="math")
        a("_ceil", (T_DOUBLE,), T_DOUBLE, aliases=("ceil",), category="math")
        a("_round", (T_DOUBLE,), T_DOUBLE, aliases=("round",), category="math")
        a("_round64", (T_DOUBLE,), T_INT64, category="math")
        a("fmod", (T_DOUBLE, T_DOUBLE), T_DOUBLE, category="math")
        a("random", (T_DWORD,), T_DWORD, category="math")
        a("isnan", (T_DOUBLE,), T_LONG, category="math")
        a("isinf", (T_DOUBLE,), T_LONG, category="math")

        # ==================== 5. Time & Timer Functions ====================
        a("timeNow", (), T_DWORD, category="time")
        a("timeNowInt64", (), T_INT64, category="time")
        a("timeNowNS", (), T_DOUBLE, category="time")
        a("timeNowFloat", (), T_FLOAT, category="time")
        a("timeDiff", (T_ANY, T_ANY), T_LONG, category="time")
        a("timeToElapse", (T_TIMER,), T_LONG, category="time")
        a("setTimer", (T_TIMER, T_LONG), T_VOID, category="time")
        a("setTimer", (T_TIMER, T_LONG, T_LONG), T_VOID, category="time")
        a("setTimerCyclic", (T_TIMER, T_LONG, T_LONG), T_VOID, min_args=2, category="time")
        a("cancelTimer", (T_TIMER,), T_VOID, category="time")
        a("isTimerActive", (T_TIMER,), T_LONG, category="time")
        a("getLocalTime", (T_LONG_ARR,), T_VOID, category="time")
        a("getLocalTimeString", (T_STRING,), T_VOID, category="time")
        a("getUtcTime", (T_LONG_ARR,), T_VOID, category="time")
        a("timeToLocalTime", (T_INT64, T_LONG_ARR), T_VOID, category="time")

        # ==================== 6. File I/O Functions ====================
        a("openFileRead", (T_STRING, T_DWORD), T_DWORD, category="file")
        a("openFileWrite", (T_STRING, T_DWORD), T_DWORD, category="file")
        a("fileClose", (T_DWORD,), T_LONG, category="file")
        a("fileGetString", (T_STRING, T_LONG, T_DWORD), T_LONG, category="file")
        a("fileGetStringSZ", (T_STRING, T_LONG, T_DWORD), T_LONG, category="file")
        a("fileGetBinaryBlock", (T_BYTE_ARR, T_LONG, T_DWORD), T_LONG, category="file")
        a("filePutString", (T_STRING, T_LONG, T_DWORD), T_LONG, category="file")
        a("fileWriteBinaryBlock", (T_BYTE_ARR, T_LONG, T_DWORD), T_LONG, category="file")
        a("fileRewind", (T_DWORD,), T_LONG, category="file")
        a("setFilePath", (T_STRING, T_DWORD), T_VOID, category="file")
        a("setWritePath", (T_STRING,), T_VOID, category="file")

        # ==================== 7. CAN / CAN FD Bus Functions ====================
        a("output", (T_ANY,), T_VOID, category="can")
        a("canOnline", (T_LONG,), T_VOID, min_args=0, category="can")
        a("canOffline", (T_LONG,), T_VOID, min_args=0, category="can")
        a("canReset", (T_LONG,), T_VOID, min_args=0, category="can")
        a("canSetChannelMode", (T_LONG, T_LONG, T_LONG), T_LONG, category="can")
        a("canSetChannelOutput", (T_LONG, T_LONG), T_LONG, category="can")
        a("canSetChannelBitrate", (T_LONG, T_LONG), T_LONG, category="can")
        a("canGetChipState", (T_LONG,), T_LONG, category="can")
        a("canGetErrorCount", (T_LONG,), T_LONG, category="can")
        a("canGetBusLoad", (T_LONG,), T_LONG, category="can")
        a("canGetBitrate", (T_LONG,), T_LONG, category="can")
        a("canGetDataLength", (T_MSG,), T_LONG, category="can")
        a("canGetDlc", (T_MSG,), T_LONG, category="can")
        a("canFdGetConfiguration", (T_LONG, T_ANY, T_ANY), T_LONG, category="can")
        a("canFdSetConfiguration", (T_LONG, T_ANY, T_ANY), T_LONG, category="can")
        a("canOutputErrorFrame", (T_ANY,), T_VOID, category="can")
        a("isExtId", (T_DWORD,), T_LONG, category="can")
        a("isStdId", (T_DWORD,), T_LONG, category="can")
        a("mkExtId", (T_DWORD,), T_DWORD, category="can")
        a("valOfId", (T_DWORD,), T_DWORD, category="can")
        a("getMessageName", (T_DWORD, T_DWORD, T_STRING, T_DWORD), T_LONG, category="can")
        a("getMessageID", (T_STRING,), T_DWORD, category="can")
        a("getMessageAttrInt", (T_ANY, T_STRING), T_LONG, category="can")
        a("getMessageAttrFloat", (T_ANY, T_STRING), T_DOUBLE, category="can")
        a("getMessageAttrString", (T_ANY, T_STRING, T_STRING, T_DWORD), T_LONG, category="can")
        a("getSignal", (T_ANY,), T_DOUBLE, category="signal")
        a("getRawSignal", (T_ANY,), T_LONG, category="signal")
        a("getRawSignal64", (T_ANY,), T_INT64, category="signal")
        a("setSignal", (T_ANY, T_DOUBLE), T_VOID, category="signal")
        a("setRawSignal", (T_ANY, T_INT64), T_VOID, category="signal")
        a("getSignalTime", (T_ANY,), T_INT64, category="signal")
        a("getSignalDescriptionForValue", (T_ANY, T_INT64, T_STRING, T_DWORD), T_LONG, category="signal")
        a("lookupSignal", (T_STRING,), T_SIGNAL, category="signal")
        a("resetCan", (), T_VOID, category="can")
        a("resetCanEx", (T_LONG,), T_VOID, category="can")
        a("setCanCabsMode", (T_LONG, T_LONG, T_LONG, T_LONG), T_LONG, category="can")
        a("ILControlInit", (), T_LONG, category="can")
        a("ILControlStart", (), T_LONG, category="can")
        a("ILControlStop", (), T_LONG, category="can")
        a("ILControlSimulationOn", (), T_LONG, category="can")
        a("ILControlSimulationOff", (), T_LONG, category="can")
        a("ILControlWait", (), T_LONG, category="can")
        a("ILControlResume", (), T_LONG, category="can")
        a("ILNodeSetOperationMode", (T_LONG, T_LONG), T_LONG, category="can")
        a("ILSetSignal", (T_ANY, T_DOUBLE), T_LONG, category="can")
        a("ILFaultInjectionDisableMsg", (T_ANY,), T_LONG, category="can")
        a("ILFaultInjectionEnableMsg", (T_ANY,), T_LONG, category="can")
        a("ILFaultInjectionResetAllFaultInjections", (), T_LONG, category="can")
        a("canTpCreateConnection", (T_LONG,), T_LONG, category="can")
        a("canTpSendData", (T_LONG, T_BYTE_ARR, T_DWORD), T_LONG, category="can")
        a("canTpSetTxIdentifier", (T_LONG, T_DWORD), T_VOID, category="can")
        a("canTpSetRxIdentifier", (T_LONG, T_DWORD), T_VOID, category="can")

        # ==================== 8. System Variables & Environment Variables ====================
        a("sysGetVariableInt", (T_STRING, T_STRING), T_LONG, category="sysvar")
        a("sysGetVariableInt", (T_SYSVAR,), T_LONG, category="sysvar")
        a("sysSetVariableInt", (T_STRING, T_STRING, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableInt", (T_SYSVAR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableFloat", (T_STRING, T_STRING), T_DOUBLE, category="sysvar")
        a("sysGetVariableFloat", (T_SYSVAR,), T_DOUBLE, category="sysvar")
        a("sysSetVariableFloat", (T_STRING, T_STRING, T_DOUBLE), T_LONG, category="sysvar")
        a("sysSetVariableFloat", (T_SYSVAR, T_DOUBLE), T_LONG, category="sysvar")
        a("sysGetVariableString", (T_STRING, T_STRING, T_STRING, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableString", (T_SYSVAR, T_STRING, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableString", (T_STRING, T_STRING, T_STRING), T_LONG, category="sysvar")
        a("sysSetVariableString", (T_SYSVAR, T_STRING), T_LONG, category="sysvar")
        a("sysGetVariableData", (T_STRING, T_STRING, T_BYTE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableData", (T_SYSVAR, T_BYTE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableData", (T_STRING, T_STRING, T_BYTE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableData", (T_SYSVAR, T_BYTE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableIntArray", (T_STRING, T_STRING, T_LONG_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableIntArray", (T_SYSVAR, T_LONG_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableIntArray", (T_STRING, T_STRING, T_LONG_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableIntArray", (T_SYSVAR, T_LONG_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableFloatArray", (T_STRING, T_STRING, T_DOUBLE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableFloatArray", (T_SYSVAR, T_DOUBLE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableFloatArray", (T_STRING, T_STRING, T_DOUBLE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysSetVariableFloatArray", (T_SYSVAR, T_DOUBLE_ARR, T_LONG), T_LONG, category="sysvar")
        a("sysGetVariableLongLong", (T_STRING, T_STRING), T_INT64, category="sysvar")
        a("sysSetVariableLongLong", (T_STRING, T_STRING, T_INT64), T_LONG, category="sysvar")
        a("sysGetVariableArrayLength", (T_STRING, T_STRING), T_LONG, category="sysvar")
        a("sysGetVariableArrayLength", (T_SYSVAR,), T_LONG, category="sysvar")
        a("sysGetVariableDescriptionForValue", (T_SYSVAR, T_LONG, T_STRING, T_LONG), T_LONG, category="sysvar")
        a("sysDefineNamespace", (T_STRING,), T_LONG, category="sysvar")
        a("sysDefineVariableInt", (T_STRING, T_STRING, T_LONG), T_LONG, min_args=2, category="sysvar")
        a("sysDefineVariableFloat", (T_STRING, T_STRING, T_DOUBLE), T_LONG, min_args=2, category="sysvar")
        a("sysDefineVariableString", (T_STRING, T_STRING, T_STRING), T_LONG, min_args=2, category="sysvar")
        a("sysVariableDefined", (T_STRING, T_STRING), T_LONG, category="sysvar")
        a("getValue", (T_ANY,), T_DOUBLE, category="envvar")
        a("getValue", (T_ANY, T_STRING), T_LONG, category="envvar")
        a("getValue", (T_ANY, T_BYTE_ARR), T_LONG, category="envvar")
        a("putValue", (T_ANY, T_ANY), T_VOID, category="envvar")
        a("putValue", (T_ANY, T_BYTE_ARR, T_LONG), T_VOID, category="envvar")
        a("getValueSize", (T_ANY,), T_LONG, category="envvar")
        a("enableControl", (T_STRING, T_STRING, T_LONG), T_VOID, category="panel")
        a("setControlVisibility", (T_STRING, T_STRING, T_LONG), T_VOID, category="panel")
        a("setControlBackColor", (T_STRING, T_STRING, T_LONG), T_VOID, category="panel")
        a("setControlForeColor", (T_STRING, T_STRING, T_LONG), T_VOID, category="panel")
        a("makeRGB", (T_LONG, T_LONG, T_LONG), T_LONG, category="panel")
        a("openPanel", (T_STRING,), T_VOID, category="panel")
        a("closePanel", (T_STRING,), T_VOID, category="panel")

        # ==================== 9. Diagnostics / UDS Functions ====================
        a("diagSetTarget", (T_STRING,), T_LONG, category="diag")
        a("diagGetTargetQualifier", (T_STRING, T_DWORD), T_LONG, category="diag")
        a("diagSendRequest", (T_DIAGREQ,), T_LONG, category="diag")
        a("diagSendFunctional", (T_DIAGREQ,), T_LONG, category="diag")
        a("diagSendResponse", (T_DIAGRESP,), T_LONG, category="diag")
        a("diagSendPositiveResponse", (T_DIAGREQ,), T_LONG, category="diag")
        a("diagSendNegativeResponse", (T_DIAGREQ, T_LONG), T_LONG, category="diag")
        a("diagInitialize", (T_ANY, T_STRING), T_LONG, min_args=1, category="diag")
        a("diagResize", (T_ANY, T_DWORD), T_LONG, category="diag")
        a("diagGetPrimitiveSize", (T_ANY,), T_LONG, category="diag")
        a("diagGetPrimitiveByte", (T_ANY, T_DWORD), T_LONG, category="diag")
        a("diagSetPrimitiveByte", (T_ANY, T_DWORD, T_BYTE), T_LONG, category="diag")
        a("diagGetPrimitiveData", (T_ANY, T_BYTE_ARR, T_DWORD), T_LONG, category="diag")
        a("diagSetPrimitiveData", (T_ANY, T_BYTE_ARR, T_DWORD), T_LONG, category="diag")
        a("diagGetParameter", (T_ANY, T_STRING), T_DOUBLE, category="diag")
        a("diagGetParameter", (T_ANY, T_LONG, T_STRING, T_STRING, T_DWORD), T_LONG, category="diag")
        a("diagGetParameter", (T_ANY, T_STRING, T_STRING, T_DWORD), T_LONG, category="diag")
        a("diagGetParameterRaw", (T_ANY, T_STRING, T_BYTE_ARR, T_DWORD), T_LONG, category="diag")
        a("diagSetParameter", (T_ANY, T_STRING, T_DOUBLE), T_LONG, category="diag")
        a("diagSetParameter", (T_ANY, T_STRING, T_STRING), T_LONG, category="diag")
        a("diagSetParameterRaw", (T_ANY, T_STRING, T_BYTE_ARR, T_DWORD), T_LONG, category="diag")
        a("diagGetComplexParameter", (T_ANY, T_STRING, T_DWORD, T_STRING), T_DOUBLE, category="diag")
        a("diagGetComplexParameter", (T_ANY, T_STRING, T_DWORD, T_STRING, T_STRING, T_DWORD), T_LONG, category="diag")
        a("diagSetComplexParameter", (T_ANY, T_STRING, T_DWORD, T_STRING, T_ANY), T_LONG, category="diag")
        a("diagGetIterationCount", (T_ANY, T_STRING), T_LONG, category="diag")
        a("diagIsPositiveResponse", (T_DIAGRESP,), T_LONG, category="diag")
        a("diagIsNegativeResponse", (T_DIAGRESP,), T_LONG, category="diag")
        a("diagGetResponseCode", (T_DIAGRESP,), T_LONG, category="diag")
        a("diagGetLastResponse", (T_DIAGREQ, T_DIAGRESP), T_LONG, category="diag")
        a("diagGetLastResponse", (T_DIAGRESP,), T_LONG, category="diag")
        a("diagGetLastResponseCode", (T_DIAGREQ,), T_LONG, min_args=0, category="diag")
        a("diagStartTesterPresent", (T_STRING,), T_LONG, min_args=0, category="diag")
        a("diagStopTesterPresent", (T_STRING,), T_LONG, min_args=0, category="diag")
        a("diagGenerateKeyFromSeed", (T_BYTE_ARR, T_DWORD, T_DWORD, T_STRING, T_STRING, T_BYTE_ARR, T_DWORD, T_DWORD), T_LONG, min_args=6, category="diag")
        a("diagSetTimeout", (T_LONG,), T_LONG, category="diag")
        a("diagSetP2Timeouts", (T_LONG, T_LONG), T_LONG, category="diag")
        a("diagSetP2Extended", (T_LONG,), T_LONG, category="diag")
        a("diagGetErrorString", (T_LONG, T_STRING, T_DWORD), T_LONG, category="diag")

        # ==================== 10. Test Feature Set (TFS) Functions ====================
        # Structuring & Reporting
        a("testModuleTitle", (T_STRING,), T_VOID, is_test_only=True, category="tfs")
        a("testModuleDescription", (T_STRING,), T_VOID, is_test_only=True, category="tfs")
        a("testGroupBegin", (T_STRING, T_STRING), T_VOID, min_args=1, is_test_only=True, category="tfs")
        a("testGroupEnd", (), T_VOID, is_test_only=True, category="tfs")
        a("testCaseTitle", (T_STRING, T_STRING), T_VOID, min_args=1, is_test_only=True, category="tfs")
        a("testCaseDescription", (T_STRING,), T_VOID, is_test_only=True, category="tfs")
        a("testCaseComment", (T_STRING,), T_VOID, variadic=True, format_arg_index=0, is_test_only=True, category="tfs")
        a("testCaseFail", (), T_VOID, is_test_only=True, category="tfs")
        a("testStep", (T_STRING, T_STRING), T_VOID, min_args=1, variadic=True, is_test_only=True, category="tfs")
        a("testStepPass", (T_STRING, T_STRING), T_VOID, min_args=0, variadic=True, is_test_only=True, category="tfs")
        a("testStepFail", (T_STRING, T_STRING), T_VOID, min_args=0, variadic=True, is_test_only=True, category="tfs")
        a("testStepWarning", (T_STRING, T_STRING), T_VOID, min_args=0, variadic=True, is_test_only=True, category="tfs")
        a("testStepInconclusive", (T_STRING, T_STRING), T_VOID, min_args=0, variadic=True, is_test_only=True, category="tfs")
        a("testStepBegin", (T_STRING, T_STRING), T_VOID, min_args=1, is_test_only=True, category="tfs")
        a("testStepEnd", (), T_VOID, is_test_only=True, category="tfs")
        a("testStepErrorInTestSystem", (T_STRING, T_STRING), T_VOID, min_args=1, variadic=True, is_test_only=True, category="tfs")
        a("testReportAddMiscInfo", (T_STRING, T_STRING), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddMiscInfoBlock", (T_STRING,), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddExtendedInfo", (T_STRING, T_STRING), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddEngineerInfo", (T_STRING, T_STRING), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddSetupInfo", (T_STRING, T_STRING), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddSUTInfo", (T_STRING, T_STRING), T_VOID, is_test_only=True, category="tfs")
        a("testReportAddWindowCapture", (T_STRING, T_STRING, T_STRING), T_VOID, min_args=1, is_test_only=True, category="tfs")
        a("testReportWriteDiagObject", (T_ANY,), T_VOID, is_test_only=True, category="tfs")
        a("testReportWriteDiagResponse", (T_DIAGREQ,), T_VOID, is_test_only=True, category="tfs")
        a("testReportTableHead2Columns", (T_STRING, T_STRING, T_STRING), T_LONG, min_args=2, is_test_only=True, category="tfs")
        a("testReportTableAddRow", (T_LONG, T_STRING, T_STRING), T_VOID, variadic=True, is_test_only=True, category="tfs")
        a("testReportTableEnd", (T_LONG,), T_VOID, is_test_only=True, category="tfs")
        a("testGetCurrentTestCaseTitle", (T_STRING, T_DWORD), T_LONG, is_test_only=True, category="tfs")
        a("testGetVerdictLastTestCase", (), T_LONG, is_test_only=True, category="tfs")
        a("testGetVerdictModule", (), T_LONG, is_test_only=True, category="tfs")
        a("testSetVerdict", (T_LONG,), T_VOID, is_test_only=True, category="tfs")
        a("testValidateSignalMatch", (T_STRING, T_ANY, T_DOUBLE), T_LONG, is_test_only=True, category="tfs")
        a("testValidateSignalInRange", (T_STRING, T_ANY, T_DOUBLE, T_DOUBLE), T_LONG, is_test_only=True, category="tfs")
        a("testValidateSignalOutsideRange", (T_STRING, T_ANY, T_DOUBLE, T_DOUBLE), T_LONG, is_test_only=True, category="tfs")
        a("testValidateTesterConfirmation", (T_STRING, T_DWORD, T_STRING, T_STRING), T_LONG, min_args=1, is_test_only=True, category="tfs")
        a("testSupplyTextEvent", (T_STRING,), T_VOID, is_test_only=True, category="tfs")
        a("testSupplyTextEventObject", (T_STRING, T_ANY), T_VOID, is_test_only=True, category="tfs")
        a("testGetWaitEventMsgData", (T_ANY,), T_LONG, is_test_only=True, category="tfs")
        a("testGetWaitEventMsgData", (T_LONG, T_ANY), T_LONG, is_test_only=True, category="tfs")
        a("testGetWaitEventBusContext", (), T_DWORD, is_test_only=True, category="tfs")
        a("testAddCondition", (T_DWORD,), T_LONG, is_test_only=True, category="tfs")
        a("testRemoveCondition", (T_DWORD,), T_LONG, is_test_only=True, category="tfs")
        a("testAddConstraint", (T_DWORD,), T_LONG, is_test_only=True, category="tfs")
        a("testRemoveConstraint", (T_DWORD,), T_LONG, is_test_only=True, category="tfs")
        a("testJoinMessageEvent", (T_ANY,), T_LONG, is_test_only=True, category="tfs")
        a("testJoinSignalEvent", (T_ANY, T_DOUBLE), T_LONG, min_args=1, is_test_only=True, category="tfs")
        a("testJoinSysVarEvent", (T_SYSVAR,), T_LONG, is_test_only=True, category="tfs")
        a("testJoinTextEvent", (T_STRING,), T_LONG, is_test_only=True, category="tfs")
        a("testJoinDiagResponseEvent", (T_DIAGREQ,), T_LONG, is_test_only=True, category="tfs")
        a("testResetAllExpectations", (), T_VOID, is_test_only=True, category="tfs")

        # TFS WAIT FUNCTIONS (FORBIDDEN inside `on ...` event handlers!)
        a("testWaitForTimeout", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForTimeoutSilent", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForMessage", (T_ANY, T_DWORD), T_LONG, min_args=1, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForMessage", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalMatch", (T_ANY, T_DOUBLE, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalInRange", (T_ANY, T_DOUBLE, T_DOUBLE, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalOutsideRange", (T_ANY, T_DOUBLE, T_DOUBLE, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalChange", (T_ANY, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalUpdate", (T_ANY, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSignalsAvailable", (T_ANY, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForSysVar", (T_SYSVAR, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForEnvVar", (T_ANY, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForTextEvent", (T_STRING, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForDiagRequestSent", (T_DIAGREQ, T_DWORD), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForDiagResponse", (T_DIAGREQ, T_DWORD), T_LONG, min_args=1, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForDiagResponseStart", (T_DIAGREQ, T_DWORD), T_LONG, min_args=1, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForAnyJoinedEvent", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForAllJoinedEvents", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForTesterConfirmation", (T_STRING, T_DWORD), T_LONG, min_args=1, is_wait_func=True, is_test_only=True, category="tfs")
        a("testWaitForMeasurementEnd", (T_DWORD,), T_LONG, is_wait_func=True, is_test_only=True, category="tfs")

        # TFS Check functions (`ChkStart_*`, `ChkControl_*`, `ChkQuery_*`)
        a("ChkStart_MsgAbsCycleTimeViolation", (T_ANY, T_DOUBLE, T_DOUBLE), T_DWORD, category="tfs")
        a("ChkStart_MsgRelCycleTimeViolation", (T_ANY, T_DOUBLE, T_DOUBLE), T_DWORD, category="tfs")
        a("ChkStart_MsgDistViolation", (T_ANY, T_DOUBLE, T_DOUBLE), T_DWORD, category="tfs")
        a("ChkStart_MsgOccurrenceCount", (T_ANY, T_DWORD, T_DWORD), T_DWORD, category="tfs")
        a("ChkStart_ErrorFramesOccured", (T_STRING,), T_DWORD, min_args=0, category="tfs")
        a("ChkStart_UndefinedMessageReceived", (T_STRING,), T_DWORD, min_args=0, category="tfs")
        a("ChkStart_NodeMessagesRelCycleTimeViolation", (T_ANY, T_DOUBLE, T_DOUBLE), T_DWORD, category="tfs")
        a("ChkStart_InconsistentDlc", (T_ANY,), T_DWORD, min_args=0, category="tfs")
        a("ChkStart_SignalValueInvalid", (T_ANY, T_DOUBLE), T_DWORD, category="tfs")
        a("ChkControl_Stop", (T_DWORD,), T_LONG, category="tfs")
        a("ChkControl_Destroy", (T_DWORD,), T_LONG, category="tfs")
        a("ChkControl_Reset", (T_DWORD,), T_LONG, category="tfs")
        a("ChkQuery_NumEvents", (T_DWORD,), T_LONG, category="tfs")
        a("ChkQuery_EventStatusToWrite", (T_DWORD,), T_LONG, category="tfs")
        a("ChkQuery_StatMsgMinCycleTime", (T_DWORD,), T_DOUBLE, category="tfs")
        a("ChkQuery_StatMsgMaxCycleTime", (T_DWORD,), T_DOUBLE, category="tfs")
        a("ChkQuery_StatMsgAvgCycleTime", (T_DWORD,), T_DOUBLE, category="tfs")
        a("CheckSignalMatch", (T_ANY, T_DOUBLE), T_LONG, category="tfs")
        a("CheckSignalInRange", (T_ANY, T_DOUBLE, T_DOUBLE), T_LONG, category="tfs")

        # ==================== 11. LIN / FlexRay / Ethernet / SOME-IP / J1939 ====================
        a("linChangeSchedtable", (T_LONG, T_LONG), T_LONG, min_args=1, category="lin")
        a("linStopScheduler", (), T_LONG, category="lin")
        a("linStartScheduler", (), T_LONG, category="lin")
        a("linGotoSleep", (), T_LONG, category="lin")
        a("linSendWakeup", (T_LONG, T_LONG, T_LONG), T_LONG, min_args=0, category="lin")
        a("linSetRespCounter", (T_DWORD, T_LONG), T_LONG, category="lin")
        a("linSetRespError", (T_LONG,), T_LONG, category="lin")
        a("linInvertRespBit", (T_DWORD, T_LONG, T_LONG), T_LONG, category="lin")

        a("ethGetMacAddressAsNumber", (T_STRING,), T_QWORD, category="ethernet")
        a("ethGetMacAddressAsString", (T_QWORD, T_STRING, T_DWORD), T_LONG, category="ethernet")
        a("ipGetAddressAsNumber", (T_STRING,), T_DWORD, category="ethernet")
        a("ipGetAddressAsString", (T_DWORD, T_STRING, T_DWORD), T_LONG, category="ethernet")
        a("udpOpen", (T_DWORD, T_DWORD), T_DWORD, category="ethernet")
        a("udpClose", (T_DWORD,), T_LONG, category="ethernet")
        a("udpSendTo", (T_DWORD, T_DWORD, T_DWORD, T_ANY, T_DWORD), T_LONG, category="ethernet")
        a("udpReceiveFrom", (T_DWORD, T_ANY, T_DWORD), T_LONG, category="ethernet")
        a("tcpOpen", (T_DWORD, T_DWORD), T_DWORD, category="ethernet")
        a("tcpConnect", (T_DWORD, T_DWORD, T_DWORD), T_LONG, category="ethernet")
        a("tcpListen", (T_DWORD,), T_LONG, category="ethernet")
        a("tcpAccept", (T_DWORD,), T_DWORD, category="ethernet")
        a("tcpSend", (T_DWORD, T_ANY, T_DWORD), T_LONG, category="ethernet")
        a("tcpReceive", (T_DWORD, T_ANY, T_DWORD), T_LONG, category="ethernet")
        a("tcpClose", (T_DWORD,), T_LONG, category="ethernet")
        a("ipGetLastSocketError", (T_DWORD,), T_LONG, category="ethernet")
        a("ipGetLastSocketErrorAsString", (T_DWORD, T_STRING, T_DWORD), T_LONG, category="ethernet")
        a("someIpCreateMessage", (T_DWORD, T_DWORD), T_DWORD, min_args=1, category="ethernet")
        a("someIpReleaseMessage", (T_DWORD,), T_LONG, category="ethernet")
        a("someIpOutputMessage", (T_DWORD,), T_LONG, category="ethernet")
        a("someIpGetData", (T_DWORD, T_DWORD, T_BYTE_ARR), T_LONG, category="ethernet")
        a("someIpSetData", (T_DWORD, T_DWORD, T_BYTE_ARR), T_LONG, category="ethernet")

        a("j1939MakeName", (T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD), T_QWORD, category="j1939")
        a("frSetSendFrame", (T_ANY,), T_LONG, category="flexray")
        a("frUpdatePDU", (T_ANY, T_LONG, T_LONG), T_LONG, min_args=1, category="flexray")

        # ==================== 12. Security / CRC / Checksum ====================
        a("Crc_CalculateCRC8", (T_BYTE_ARR, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD), T_LONG, min_args=4, category="crypto")
        a("Crc_CalculateCRC16", (T_BYTE_ARR, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD), T_LONG, min_args=4, category="crypto")
        a("Crc_CalculateCRC32", (T_BYTE_ARR, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD, T_DWORD), T_LONG, min_args=4, category="crypto")
        a("securityLocalEncryptAES128CBC", (T_BYTE_ARR, T_DWORD, T_BYTE_ARR, T_BYTE_ARR, T_BYTE_ARR, T_DWORD), T_LONG, min_args=5, category="crypto")
        a("securityLocalDecryptAES128CBC", (T_BYTE_ARR, T_DWORD, T_BYTE_ARR, T_BYTE_ARR, T_BYTE_ARR, T_DWORD), T_LONG, min_args=5, category="crypto")
        a("securityLocalGenerateCMACAES128", (T_BYTE_ARR, T_BYTE_ARR, T_DWORD, T_BYTE_ARR), T_LONG, min_args=4, category="crypto")


# Built-in Vector CAPL global constants (always in scope)
BUILTIN_CONSTANTS: Dict[str, Tuple[CAPLType, int]] = {
    "RX": (T_LONG, 0),
    "TX": (T_LONG, 1),
    "TX_RQ": (T_LONG, 2),
    "TXREQUEST": (T_LONG, 2),
    "rx": (T_LONG, 0),
    "tx": (T_LONG, 1),
    "txrq": (T_LONG, 2),
    "kPI": (T_DOUBLE, 0),
    "pi": (T_DOUBLE, 0),
    "e": (T_DOUBLE, 0),
    # Write window sinks & severities
    "WriteSinkSystem": (T_LONG, 0),
    "WriteSinkCAPL": (T_LONG, 1),
    "WriteSinkTest": (T_LONG, 4),
    "WriteSeveritySuccess": (T_LONG, 0),
    "WriteSeverityInfo": (T_LONG, 1),
    "WriteSeverityWarning": (T_LONG, 2),
    "WriteSeverityError": (T_LONG, 3),
    # Test verdicts
    "Verdict_NotAvailable": (T_LONG, 0),
    "Verdict_Passed": (T_LONG, 1),
    "Verdict_Inconclusive": (T_LONG, 2),
    "Verdict_Failed": (T_LONG, 3),
    "Verdict_ErrorInTestSystem": (T_LONG, 4),
    # CAN controller states
    "csUnknown": (T_LONG, 0),
    "csSimulated": (T_LONG, 1),
    "csActive": (T_LONG, 2),
    "csWarningLevel": (T_LONG, 3),
    "csErrorPassive": (T_LONG, 4),
    "csBusOff": (T_LONG, 5),
    # Standard CANoe dir / bus flags
    "DIR_RX": (T_LONG, 0),
    "DIR_TX": (T_LONG, 1),
}

# Built-in properties on CAPL object types: obj_kind -> {member_name: CAPLType}
OBJECT_PROPERTIES: Dict[str, Dict[str, CAPLType]] = {
    "message": {
        "id": T_DWORD,
        "ID": T_DWORD,
        "dlc": T_BYTE,
        "DLC": T_BYTE,
        "DataLength": T_WORD,
        "dataLength": T_WORD,
        "dir": T_BYTE,
        "DIR": T_BYTE,
        "can": T_WORD,
        "CAN": T_WORD,
        "msgChannel": T_WORD,
        "rtr": T_BYTE,
        "RTR": T_BYTE,
        "type": T_DWORD,
        "time": T_DWORD,
        "time_ns": T_INT64,
        "msgFlags": T_DWORD,
        "FDF": T_BYTE,
        "fdf": T_BYTE,
        "BRS": T_BYTE,
        "brs": T_BYTE,
        "ESI": T_BYTE,
        "esi": T_BYTE,
        "EDL": T_BYTE,
        "edl": T_BYTE,
        "BitCount": T_WORD,
        "FrameDuration": T_DWORD,
        "simulated": T_BYTE,
        "name": T_STRING,
        "qword": T_QWORD,  # also callable
    },
    "canFDMessage": {
        "id": T_DWORD, "ID": T_DWORD, "dlc": T_BYTE, "DLC": T_BYTE,
        "DataLength": T_WORD, "dataLength": T_WORD, "dir": T_BYTE,
        "can": T_WORD, "msgChannel": T_WORD, "rtr": T_BYTE,
        "time": T_DWORD, "time_ns": T_INT64, "msgFlags": T_DWORD,
        "FDF": T_BYTE, "fdf": T_BYTE, "BRS": T_BYTE, "brs": T_BYTE,
        "ESI": T_BYTE, "esi": T_BYTE, "EDL": T_BYTE, "BitCount": T_WORD,
        "simulated": T_BYTE, "name": T_STRING,
    },
    "linFrame": {
        "id": T_BYTE, "ID": T_BYTE, "dlc": T_BYTE, "DLC": T_BYTE,
        "dir": T_BYTE, "msgChannel": T_WORD, "time": T_DWORD, "time_ns": T_INT64,
        "rtr": T_BYTE, "Simulated": T_BYTE, "simulated": T_BYTE,
        "HeaderBaudrate": T_DWORD, "ResponseBaudrate": T_DWORD,
        "Checksum": T_BYTE, "ChecksumModel": T_BYTE,
    },
    "linMessage": {
        "id": T_BYTE, "dlc": T_BYTE, "dir": T_BYTE, "msgChannel": T_WORD,
        "time": T_DWORD, "time_ns": T_INT64, "rtr": T_BYTE,
    },
    "ethernetPacket": {
        "source": T_QWORD, "destination": T_QWORD, "type": T_WORD,
        "Length": T_DWORD, "length": T_DWORD, "packetLength": T_DWORD,
        "dir": T_BYTE, "msgChannel": T_WORD, "time": T_DWORD, "time_ns": T_INT64,
        "L4Protocol": T_BYTE, "ipv4": T_ANY, "ipv6": T_ANY,
        "udp": T_ANY, "tcp": T_ANY, "icmpv4": T_ANY, "arp": T_ANY,
        "vlanId": T_WORD, "vlanTpid": T_WORD, "vlanPriority": T_BYTE,
    },
    "signal": {
        "raw": T_LONG, "raw64": T_INT64, "phys": T_DOUBLE,
        "time": T_DWORD, "time_ns": T_INT64, "name": T_STRING,
    },
    "pg": {
        "pgn": T_DWORD, "PGN": T_DWORD, "sa": T_BYTE, "SA": T_BYTE,
        "da": T_BYTE, "DA": T_BYTE, "prio": T_BYTE, "dlc": T_WORD,
        "dir": T_BYTE, "can": T_WORD, "time": T_DWORD, "time_ns": T_INT64,
    },
    "canErrorFrame": {
        "can": T_WORD, "msgChannel": T_WORD, "time": T_DWORD, "time_ns": T_INT64,
        "ErrorCode": T_WORD, "ErrorPosition": T_WORD, "dir": T_BYTE,
    },
}

# Methods callable on CAPL objects: obj_kind -> {method_name_lower: (ret_type, min_args, max_args)}
OBJECT_METHODS: Dict[str, Dict[str, Tuple[CAPLType, int, int]]] = {
    "message": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
        "long": (T_LONG, 1, 1),
        "int": (T_INT, 1, 1),
        "char": (T_CHAR, 1, 1),
        "int64": (T_INT64, 1, 1),
        "isavailable": (T_LONG, 0, 0),
    },
    "canFDMessage": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
        "long": (T_LONG, 1, 1),
        "int": (T_INT, 1, 1),
        "char": (T_CHAR, 1, 1),
        "int64": (T_INT64, 1, 1),
    },
    "linFrame": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
    },
    "linMessage": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
    },
    "pg": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
    },
    "ethernetPacket": {
        "byte": (T_BYTE, 1, 1),
        "word": (T_WORD, 1, 1),
        "dword": (T_DWORD, 1, 1),
        "qword": (T_QWORD, 1, 1),
        "completepacket": (T_VOID, 0, 0),
        "setdata": (T_LONG, 2, 3),
        "getdata": (T_LONG, 2, 3),
        "resize": (T_LONG, 1, 1),
        "isavailable": (T_LONG, 0, 0),
    },
    "diagRequest": {
        "sendrequest": (T_LONG, 0, 0),
        "sendfunctional": (T_LONG, 0, 0),
        "sendpositiveresponse": (T_LONG, 0, 0),
        "sendnegativeresponse": (T_LONG, 1, 1),
        "setparameter": (T_LONG, 2, 3),
        "setparameterraw": (T_LONG, 3, 3),
        "getparameter": (T_DOUBLE, 1, 4),
        "getparameterraw": (T_LONG, 3, 3),
        "setcomplexparameter": (T_LONG, 4, 4),
        "getcomplexparameter": (T_DOUBLE, 3, 5),
        "getprimitivebyte": (T_LONG, 1, 1),
        "setprimitivebyte": (T_LONG, 2, 2),
        "getprimitivedata": (T_LONG, 2, 2),
        "setprimitivedata": (T_LONG, 2, 2),
        "getprimitivesize": (T_LONG, 0, 0),
        "resize": (T_LONG, 1, 1),
        "getlastresponse": (T_LONG, 1, 1),
        "getlastresponsecode": (T_LONG, 0, 0),
        "getobjectname": (T_LONG, 2, 2),
    },
    "diagResponse": {
        "sendresponse": (T_LONG, 0, 0),
        "ispositiveresponse": (T_LONG, 0, 0),
        "ispositive": (T_LONG, 0, 0),
        "isnegativeresponse": (T_LONG, 0, 0),
        "getresponsecode": (T_LONG, 0, 0),
        "setparameter": (T_LONG, 2, 3),
        "setparameterraw": (T_LONG, 3, 3),
        "getparameter": (T_DOUBLE, 1, 4),
        "getparameterraw": (T_LONG, 3, 3),
        "setcomplexparameter": (T_LONG, 4, 4),
        "getcomplexparameter": (T_DOUBLE, 3, 5),
        "getprimitivebyte": (T_LONG, 1, 1),
        "setprimitivebyte": (T_LONG, 2, 2),
        "getprimitivedata": (T_LONG, 2, 2),
        "setprimitivedata": (T_LONG, 2, 2),
        "getprimitivesize": (T_LONG, 0, 0),
        "resize": (T_LONG, 1, 1),
        "getobjectname": (T_LONG, 2, 2),
    },
    "timer": {
        "set": (T_VOID, 1, 2),
        "setcyclic": (T_VOID, 1, 2),
        "cancel": (T_VOID, 0, 0),
        "isrunning": (T_LONG, 0, 0),
        "timetoelapse": (T_LONG, 0, 0),
    },
    "msTimer": {
        "set": (T_VOID, 1, 2),
        "setcyclic": (T_VOID, 1, 2),
        "cancel": (T_VOID, 0, 0),
        "isrunning": (T_LONG, 0, 0),
        "timetoelapse": (T_LONG, 0, 0),
    },
    "assoc": {
        "containskey": (T_LONG, 1, 1),
        "size": (T_LONG, 0, 0),
        "clear": (T_VOID, 0, 0),
        "remove": (T_VOID, 1, 1),
    },
    "enum": {
        "name": (T_STRING, 0, 0),
    },
}

DEFAULT_BUILTINS = BuiltinRegistry()
