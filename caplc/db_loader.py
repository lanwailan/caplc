"""External Vector database loaders (.dbc, .vsysvar, .cdd, custom JSON symbol manifests)."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .diagnostics import DiagnosticBag, Span
from .types import (
    ArrayType,
    CAPLType,
    T_ANY,
    T_BYTE,
    T_DOUBLE,
    T_FLOAT,
    T_INT64,
    T_LONG,
    T_STRING,
)


@dataclass
class DBCSignal:
    name: str
    message_name: str
    start_bit: int
    bit_length: int
    is_signed: bool
    scale: float
    offset: float


@dataclass
class DBCMessage:
    msg_id: int
    is_extended: bool
    name: str
    dlc: int
    sender: str
    signals: Dict[str, DBCSignal] = field(default_factory=dict)


@dataclass
class SysVarDef:
    full_name: str      # e.g. "Engine::RPM"
    var_type: CAPLType
    is_read_only: bool = False


@dataclass
class ExternalSymbols:
    """Loaded DBC, SysVar, CDD, and custom DLL/JSON symbol tables."""
    has_dbc: bool = False
    has_sysvar: bool = False
    has_cdd: bool = False

    # DBC
    messages: Dict[str, DBCMessage] = field(default_factory=dict)        # msg_name -> DBCMessage
    messages_by_id: Dict[int, DBCMessage] = field(default_factory=dict)  # raw_id -> DBCMessage
    signals: Dict[str, List[DBCSignal]] = field(default_factory=dict)    # sig_name -> list[DBCSignal]
    nodes: Set[str] = field(default_factory=set)

    # System Variables (normalized without leading `sysvar::`)
    sysvars: Dict[str, SysVarDef] = field(default_factory=dict)
    sysvar_namespaces: Set[str] = field(default_factory=set)

    # Diagnostics (ECU -> set of service qualifiers)
    diag_ecus: Dict[str, Set[str]] = field(default_factory=dict)

    # Custom DLL / project external functions (from JSON manifest)
    external_functions: Dict[str, int] = field(default_factory=dict)  # name -> arity (-1 = any)

    def lookup_sysvar(self, raw_path: str) -> Optional[SysVarDef]:
        norm = raw_path
        if norm.startswith("sysvar::"):
            norm = norm[len("sysvar::"):]
        return self.sysvars.get(norm)

    def lookup_signal(self, raw_path: str) -> Optional[DBCSignal]:
        # Supports `Sig`, `Msg::Sig`, `Bus::Msg::Sig`
        parts = raw_path.split("::")
        if len(parts) == 1:
            sigs = self.signals.get(parts[0])
            return sigs[0] if sigs else None
        msg_name = parts[-2]
        sig_name = parts[-1]
        msg = self.messages.get(msg_name)
        if msg and sig_name in msg.signals:
            return msg.signals[sig_name]
        return None


BO_RE = re.compile(r'^\s*BO_\s+(\d+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(\d+)\s+([A-Za-z_][A-Za-z0-9_]*)')
SG_RE = re.compile(
    r'^\s*SG_\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:[Mm]\d*\s*)?:\s*(\d+)\|(\d+)@[01]([+-])\s*\(([^,]+),([^)]+)\)'
)
BU_RE = re.compile(r'^\s*BU_\s*:\s*(.*)$')


def load_dbc(path: str, symbols: ExternalSymbols, diags: DiagnosticBag) -> None:
    """Parse a Vector `.dbc` file for CAN messages, signals, and nodes."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError as exc:
        diags.error("E1007", f"Cannot open DBC file `{path}`: {exc.strerror or exc}", Span(path, 1, 1))
        return

    symbols.has_dbc = True
    cur_msg: Optional[DBCMessage] = None

    for line in lines:
        m_bu = BU_RE.match(line)
        if m_bu:
            for node in m_bu.group(1).split():
                symbols.nodes.add(node.strip())
            continue

        m_bo = BO_RE.match(line)
        if m_bo:
            raw_id = int(m_bo.group(1))
            is_ext = bool(raw_id & 0x80000000)
            can_id = raw_id & 0x1FFFFFFF
            name = m_bo.group(2)
            dlc = int(m_bo.group(3))
            sender = m_bo.group(4)
            cur_msg = DBCMessage(msg_id=can_id, is_extended=is_ext, name=name, dlc=dlc, sender=sender)
            symbols.messages[name] = cur_msg
            symbols.messages_by_id[can_id] = cur_msg
            continue

        m_sg = SG_RE.match(line)
        if m_sg and cur_msg is not None:
            sig_name = m_sg.group(1)
            start_bit = int(m_sg.group(2))
            bit_len = int(m_sg.group(3))
            is_signed = m_sg.group(4) == "-"
            try:
                scale = float(m_sg.group(5))
                offset = float(m_sg.group(6))
            except ValueError:
                scale, offset = 1.0, 0.0
            sig = DBCSignal(
                name=sig_name,
                message_name=cur_msg.name,
                start_bit=start_bit,
                bit_length=bit_len,
                is_signed=is_signed,
                scale=scale,
                offset=offset,
            )
            cur_msg.signals[sig_name] = sig
            symbols.signals.setdefault(sig_name, []).append(sig)
            continue

        if line.strip() == "":
            cur_msg = None


def _vsysvar_type_to_capl(type_attr: str) -> CAPLType:
    t = (type_attr or "").lower()
    if t in ("int", "int32", "uint32"):
        return T_LONG
    if t in ("longlong", "int64", "uint64"):
        return T_INT64
    if t in ("float", "double"):
        return T_DOUBLE
    if t == "string":
        return T_STRING
    if t == "data":
        return ArrayType(T_BYTE, None)
    if t == "intarray":
        return ArrayType(T_LONG, None)
    if t == "floatarray":
        return ArrayType(T_DOUBLE, None)
    return T_ANY


def load_vsysvar(path: str, symbols: ExternalSymbols, diags: DiagnosticBag) -> None:
    """Parse a Vector `.vsysvar` XML system variable definition file."""
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError) as exc:
        diags.error("E1008", f"Cannot parse `.vsysvar` file `{path}`: {exc}", Span(path, 1, 1))
        return

    symbols.has_sysvar = True
    root = tree.getroot()

    def walk_ns(elem: ET.Element, prefix: List[str]) -> None:
        for child in elem:
            tag = child.tag.split("}")[-1].lower()
            if tag == "namespace":
                ns_name = child.attrib.get("name", "").strip()
                new_prefix = [*prefix, ns_name] if ns_name else list(prefix)
                if new_prefix:
                    symbols.sysvar_namespaces.add("::".join(new_prefix))
                walk_ns(child, new_prefix)
            elif tag == "variable":
                vname = child.attrib.get("name", "").strip()
                if not vname:
                    continue
                vtype = _vsysvar_type_to_capl(child.attrib.get("type", ""))
                ro = child.attrib.get("readOnly", "false").lower() == "true"
                full = "::".join([*prefix, vname]) if prefix else vname
                symbols.sysvars[full] = SysVarDef(full_name=full, var_type=vtype, is_read_only=ro)

    walk_ns(root, [])


def load_cdd(path: str, symbols: ExternalSymbols, diags: DiagnosticBag) -> None:
    """Parse a Vector `.cdd` (CANdelaStudio XML) file for ECU & diagnostic service qualifiers."""
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError) as exc:
        diags.error("E1009", f"Cannot parse `.cdd` file `{path}`: {exc}", Span(path, 1, 1))
        return

    symbols.has_cdd = True
    root = tree.getroot()
    ecu_names: Set[str] = set()
    services: Set[str] = set()

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].upper()
        if tag in ("ECU", "ECUDOC", "DIAGINST", "VAR"):
            q = elem.attrib.get("qual") or elem.attrib.get("qualifier")
            if q:
                ecu_names.add(q)
        if tag in ("DIAGCLASS", "SERVICE", "DIAGINST", "REQ", "POS", "NEG"):
            q = elem.attrib.get("qual") or elem.attrib.get("qualifier")
            if q:
                services.add(q)

    for ecu in (ecu_names or {"ECU"}):
        symbols.diag_ecus.setdefault(ecu, set()).update(services)


def load_symbol_manifest(path: str, symbols: ExternalSymbols, diags: DiagnosticBag) -> None:
    """Load custom JSON symbol manifest (e.g. external CAPL DLL functions, extra sysvars/signals).

    Format:
    {
      "functions": {"MyDllFunc": 2, "VariadicDllFunc": -1},
      "sysvars": ["MyNS::MyFlag", "Test::Counter"],
      "signals": {"EngineData": ["RPM", "Torque"]},
      "diag": {"ABS": ["DefaultSession_Start", "ReadDTC"]}
    }
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        diags.error("E1009", f"Cannot load symbol manifest `{path}`: {exc}", Span(path, 1, 1))
        return

    for fn, arity in data.get("functions", {}).items():
        symbols.external_functions[fn] = int(arity)

    if "sysvars" in data:
        symbols.has_sysvar = True
        for sv in data["sysvars"]:
            norm = sv[len("sysvar::"):] if sv.startswith("sysvar::") else sv
            symbols.sysvars[norm] = SysVarDef(full_name=norm, var_type=T_ANY)
            parts = norm.split("::")
            if len(parts) > 1:
                symbols.sysvar_namespaces.add("::".join(parts[:-1]))

    if "signals" in data:
        symbols.has_dbc = True
        for msg_name, sig_list in data["signals"].items():
            msg = symbols.messages.setdefault(
                msg_name, DBCMessage(msg_id=0, is_extended=False, name=msg_name, dlc=8, sender="")
            )
            for sname in sig_list:
                sig = DBCSignal(name=sname, message_name=msg_name, start_bit=0, bit_length=8, is_signed=False, scale=1.0, offset=0.0)
                msg.signals[sname] = sig
                symbols.signals.setdefault(sname, []).append(sig)

    if "diag" in data:
        symbols.has_cdd = True
        for ecu, svcs in data["diag"].items():
            symbols.diag_ecus.setdefault(ecu, set()).update(svcs)
