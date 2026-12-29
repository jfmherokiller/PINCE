# -*- coding: utf-8 -*-
"""
Copyright (C) 2026 Noah Gooder

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

# Dissection of GameMaker runner games (64-bit Windows runner under WINE/Proton, tested with 2023.x and 2024.x runners).
# Nothing is injected: the runner's structures are found by reading memory only.
#   * Object vtables come from the runner's MSVC RTTI (YYObjectBase, CInstance).
#   * The global object is the YYObjectBase referenced from the runner's .data with the largest variable map.
#   * Live instances are found by scanning for the CInstance vtable, like the Mono "Find Instances" marker scan.
#   * Variable names come from the data.win image the runner keeps in memory (VARI chunk, VM games),
#     from the YYVAR records of compiled code (YYC games) and from the runner's own variable name table.
# Every layout guess is checked against live values. A layout that doesn't verify is reported, never assumed.

import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO

from . import debugcore, typedefs, utils
from .utils import logger

# RValue kinds (low 24 bits of RValue+12)
KIND_REAL = 0
KIND_STRING = 1
KIND_ARRAY = 2
KIND_PTR = 3
KIND_VEC3 = 4
KIND_UNDEFINED = 5
KIND_OBJECT = 6
KIND_INT32 = 7
KIND_VEC4 = 8
KIND_VEC44 = 9
KIND_INT64 = 10
KIND_ACCESSOR = 11
KIND_NULL = 12
KIND_BOOL = 13
KIND_ITERATOR = 14
KIND_REF = 15
KIND_UNSET = 0xFFFFFF

KIND_NAMES = {
    KIND_REAL: "real",
    KIND_STRING: "string",
    KIND_ARRAY: "array",
    KIND_PTR: "pointer",
    KIND_VEC3: "vec3",
    KIND_UNDEFINED: "undefined",
    KIND_OBJECT: "struct",
    KIND_INT32: "int32",
    KIND_VEC4: "vec4",
    KIND_VEC44: "matrix",
    KIND_INT64: "int64",
    KIND_ACCESSOR: "accessor",
    KIND_NULL: "null",
    KIND_BOOL: "bool",
    KIND_ITERATOR: "iterator",
    KIND_REF: "ref",
}

USER_VARIABLE_BASE = 100000  # user variable ids are 100000 + slot
_EXTENSION_FUNCTION_BASE = 500000  # ids from here on are extension functions, never variables

# 64-bit layouts. Offsets that move between runner versions are lists of candidates that get verified on the live process.
RVALUE_SIZE = 16
RVALUE_KIND_OFFSET = 12
VARMAP_OFFSETS = (0x48, 0x08)  # CHashMap<int, RValue*>* in YYObjectBase: 0x48 up to 2023.x, 0x08 in 2024.x
CINSTANCE_OBJECT_OFFSETS = (0x90, 0x88, 0x98)  # CObjectGM* m_Object
CINSTANCE_MEMBER_OFFSETS = (0xB0, 0xA8, 0xB8)  # start of {flags, id, object_index, ...}
HASHMAP_SLOT_SIZE = 16  # {RValue* value, int key, uint hash}

_MAX_MAP_CAPACITY = 1 << 22
_MAX_ARRAY_LENGTH = 1 << 20
_IDENTIFIER = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{0,255}")


def _is_name(text: str | None) -> bool:
    """True for a plausible variable name. Struct member names may be any printable text, not only identifiers."""
    return bool(text) and "\ufffd" not in text and text.isprintable()


class GameMakerError(Exception):
    """Raised when the runner's structures can't be found or verified."""


@dataclass
class RunnerInfo:
    """A GameMaker runner executable mapped into a process."""

    module_path: str
    base: int  # load address of the runner executable
    arch32: bool


@dataclass
class GMVariable:
    """A variable (or array element) and the RValue that holds it."""

    name: str
    var_id: int  # variable id, or the element index for array elements
    kind: int  # RValue kind, see KIND_*
    address: int  # address of the RValue
    value: str  # display text
    child: int = 0  # address of the referenced array/struct/instance, 0 if none


@dataclass
class GMInstance:
    """A live instance of a GameMaker object."""

    address: int
    id: int
    object_index: int
    object_name: str


def detect_runner(pid: int) -> RunnerInfo | None:
    """Detect a GameMaker runner executable mapped into the given process

    Args:
        pid (int): PID of the process

    Returns:
        RunnerInfo: path, load address and bitness of the runner executable
        None: If no GameMaker runner is mapped
    """
    seen = set()
    for _, _, _, _, _, _, path in utils.get_regions(pid):
        if not path.lower().endswith(".exe") or path in seen:
            continue
        seen.add(path)
        module = utils.get_module_load_bias(pid, "^" + re.escape(path.rsplit("/", 1)[-1]) + "$")
        if module is None:
            continue
        try:
            with open(module[1], "rb") as f:
                head = f.read(0x400)
                if head[:2] != b"MZ":
                    continue
                pe = struct.unpack_from("<I", head, 0x3C)[0]
                f.seek(pe + 0x18)
                magic = struct.unpack("<H", f.read(2))[0]
                f.seek(0)
                if b".?AVYYObjectBase@@" not in f.read():
                    continue
        except (OSError, struct.error):
            continue
        return RunnerInfo(module[1], module[0], magic == 0x10B)
    return None


class _Memory:
    """Bounds-checked little-endian reads from a process memory file."""

    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle

    def read(self, address: int, size: int) -> bytes | None:
        """Returns size bytes at address, None if any of them can't be read."""
        if address <= 0 or size <= 0:
            return None
        try:
            self.handle.seek(address)
            data = self.handle.read(size)
        except (OSError, ValueError, OverflowError):
            return None
        return data if data is not None and len(data) == size else None

    def u64(self, address: int) -> int | None:
        """Returns the unsigned 64-bit integer at address, None if unreadable."""
        data = self.read(address, 8)
        return struct.unpack("<Q", data)[0] if data else None

    def i32(self, address: int) -> int | None:
        """Returns the signed 32-bit integer at address, None if unreadable."""
        data = self.read(address, 4)
        return struct.unpack("<i", data)[0] if data else None

    def cstring(self, address: int, limit: int = 256) -> str | None:
        """Returns the null-terminated UTF-8 string at address, None if unreadable or longer than limit."""
        data = self.read(address, limit)
        if data is None:
            # The string may end close to the end of a mapping
            data = self.read(address, 64)
            if data is None:
                return None
        end = data.find(b"\0")
        return data[:end].decode("utf-8", "replace") if end >= 0 else None


def _scan_qword(value: int) -> list[int]:
    """Addresses of every 8-aligned occurrence of a 64-bit value in the current process' writable memory."""
    from .libmemscan.memscan import DataType, Libmemscan, MatchType, ScanLevel

    scanner = Libmemscan(utils.get_libpince_directory() + "/libmemscan/libmemscan.so")
    try:
        scanner.attach(debugcore.currentpid)
        scanner.set_data_type(DataType.INTEGER64)
        scanner.set_scan_level(ScanLevel.ALL_RW)
        scanner.set_alignment(8)
        scanner.reset()
        scanner.scan(MatchType.MATCHEQUALTO, value)
        return [match.address for match in scanner.matches()]
    finally:
        scanner.close()


class GameMakerRuntime:
    """Read-only view of a GameMaker runner's globals, instances and variables.

    Args:
        info (RunnerInfo): The runner returned by detect_runner()
        open_memory (Callable): Returns a fresh binary handle to the process memory, defaults to debugcore.memory_handle
        scan_qword (Callable): Returns every address holding a 64-bit value, defaults to a libmemscan scan

    Raises:
        GameMakerError: If the runner's structures can't be found
    """

    def __init__(
        self,
        info: RunnerInfo,
        open_memory: Callable[[], BinaryIO] | None = None,
        scan_qword: Callable[[int], list[int]] | None = None,
    ) -> None:
        if info.arch32:
            raise GameMakerError("32-bit GameMaker runners (GameMaker Studio 1.4) are not supported")
        self.info = info
        self._open_memory = open_memory or debugcore.memory_handle
        self._scan_qword = scan_qword or _scan_qword
        self._names: dict[int, str] = {}
        self._name_table = 0
        self._varmap_offset = VARMAP_OFFSETS[0]
        self._object_offset: int | None = None
        self._member_offset: int | None = None
        self._array_layout: tuple[int, int] | None = None
        self.is_yyc = False
        with self._open_memory() as handle:
            mem = _Memory(handle)
            self._read_sections(mem)
            self.vtable_object = self._find_vtable("YYObjectBase")
            self.vtable_instance = self._find_vtable("CInstance")
            self.vtable_method = self._find_vtable("CScriptRef")
            if not self.vtable_object or not self.vtable_instance:
                raise GameMakerError("YYObjectBase/CInstance vtables not found in the runner's RTTI")
            self._load_names(mem)
            self.global_object = self._find_global_object(mem)
            arrays = []
            for _, rvalue in self._variable_slots(mem, self.global_object):
                raw = mem.read(rvalue, RVALUE_SIZE)
                if raw and struct.unpack_from("<I", raw, RVALUE_KIND_OFFSET)[0] & 0xFFFFFF == KIND_ARRAY:
                    arrays.append(struct.unpack_from("<Q", raw)[0])
            self._calibrate_arrays(mem, arrays)

    # ---------------------------------------------------------------- runner image
    def _read_sections(self, mem: _Memory) -> None:
        """Copy the runner's .rdata and .data sections out of the mapped executable."""
        base = self.info.base
        pe = mem.i32(base + 0x3C)
        header = mem.read(base + pe, 0x18) if pe else None
        if not header or header[:4] != b"PE\0\0":
            raise GameMakerError("runner executable is not mapped")
        count, optional_size = struct.unpack_from("<H", header, 6)[0], struct.unpack_from("<H", header, 20)[0]
        table = mem.read(base + pe + 0x18 + optional_size, 40 * count) or b""
        self.sections: dict[str, tuple[int, bytes]] = {}
        for i in range(len(table) // 40):
            name = table[40 * i : 40 * i + 8].rstrip(b"\0").decode("latin1")
            virtual_size, rva = struct.unpack_from("<II", table, 40 * i + 8)
            if name in (".rdata", ".data"):
                data = mem.read(base + rva, virtual_size)
                if data is None:
                    raise GameMakerError(f"runner section {name} is not readable")
                self.sections[name] = (base + rva, data)
        if ".rdata" not in self.sections or ".data" not in self.sections:
            raise GameMakerError("runner executable has no .rdata/.data section")

    def _in_section(self, name: str, address: int) -> bool:
        """True if address lies in the given section of the runner executable."""
        start, data = self.sections[name]
        return start <= address < start + len(data)

    def _find_vtable(self, class_name: str) -> int:
        """Vtable address of an MSVC class from its RTTI: type descriptor -> complete object locator -> vtable."""
        base = self.info.base
        mangled = f".?AV{class_name}@@\0".encode()
        descriptor = 0
        for name in (".data", ".rdata"):
            start, data = self.sections[name]
            index = data.find(mangled)
            if index >= 0:
                descriptor = start + index - 0x10  # type_info: vtable pointer, spare, name
                break
        if not descriptor:
            return 0
        rdata_start, rdata = self.sections[".rdata"]
        needle = struct.pack("<I", descriptor - base)
        index = rdata.find(needle)
        while index >= 0:
            locator = index - 12
            if locator >= 0 and locator % 4 == 0:
                signature, offset, _, _, _, self_rva = struct.unpack_from("<IIIIII", rdata, locator)
                if signature == 1 and offset == 0 and self_rva == rdata_start + locator - base:
                    reference = rdata.find(struct.pack("<Q", rdata_start + locator))
                    while reference >= 0 and reference % 8:
                        reference = rdata.find(struct.pack("<Q", rdata_start + locator), reference + 1)
                    if reference >= 0:
                        return rdata_start + reference + 8
            index = rdata.find(needle, index + 1)
        return 0

    def _data_pointers(self) -> list[tuple[int, int]]:
        """(slot address, value) of every aligned qword in the runner's .data that looks like a heap pointer."""
        start, data = self.sections[".data"]
        values = struct.unpack_from(f"<{len(data) // 8}Q", data)
        return [(start + 8 * i, value) for i, value in enumerate(values) if value > 0x10000 and value & 7 == 0 and value >> 48 == 0]

    # ---------------------------------------------------------------- names
    def _load_names(self, mem: _Memory) -> None:
        """Variable id -> name from the in-memory data.win (VM) or the YYVAR records (YYC), then the runner's name table."""
        image = self._find_data_win(mem)
        if image is not None:
            self._names = self._vari_names(mem, image)
        if not self._names:
            self.is_yyc = True
            self._names = self._yyvar_names(mem)
        self._name_table = self._find_name_table(mem)
        logger.info(f"GameMaker: {len(self._names)} variable names, {'YYC' if self.is_yyc else 'VM'}, name table {hex(self._name_table)}")

    def _find_data_win(self, mem: _Memory) -> tuple[int, dict[str, tuple[int, int]]] | None:
        """The data.win image the runner keeps loaded: a pointer in .data to "FORM" <size> "GEN8"."""
        for _, value in self._data_pointers():
            header = mem.read(value, 12)
            if header is None or header[:4] != b"FORM" or header[8:12] != b"GEN8":
                continue
            size = struct.unpack_from("<I", header, 4)[0]
            chunks, offset = {}, 8
            while offset + 8 <= size + 8:
                chunk = mem.read(value + offset, 8)
                if chunk is None:
                    break
                name, length = chunk[:4].decode("latin1"), struct.unpack_from("<I", chunk, 4)[0]
                chunks[name] = (offset + 8, length)
                offset += 8 + length
            if "VARI" in chunks or "STRG" in chunks:
                return value, chunks
        return None

    def _vari_names(self, mem: _Memory, image: tuple[int, dict[str, tuple[int, int]]]) -> dict[int, str]:
        """The runner walks VARI in file order and finds-or-adds every non built-in name in one table
        shared by self, global and local variables. The id is 100000 + the insertion index."""
        address, chunks = image
        if "VARI" not in chunks:
            return {}
        start, length = chunks["VARI"]
        data = mem.read(address + start, length)
        if data is None or length < 12:
            return {}
        names: dict[int, str] = {}
        slots: dict[str, int] = {}
        for offset in range(12, length - 19, 20):
            name_offset, instance_type, var_id = struct.unpack_from("<Iii", data, offset)
            if instance_type == -6 or var_id == -6:
                continue  # built-in variable
            name = mem.cstring(address + name_offset, 128)
            if not name or name in slots:
                continue
            slots[name] = len(slots)
            names[USER_VARIABLE_BASE + slots[name]] = name
        return names

    def _yyvar_names(self, mem: _Memory) -> dict[int, str]:
        """YYC code references variables through YYVAR {const char* name; int id} records in .data,
        whose ids the runner fills in at startup."""
        start, data = self.sections[".data"]
        rdata_start, rdata = self.sections[".rdata"]
        names: dict[int, str] = {}
        for offset in range(0, len(data) - 15, 8):
            pointer, var_id = struct.unpack_from("<Qi", data, offset)
            if not USER_VARIABLE_BASE <= var_id < _EXTENSION_FUNCTION_BASE or not rdata_start <= pointer < rdata_start + len(rdata):
                continue
            match = _IDENTIFIER.match(rdata, pointer - rdata_start)
            if match is None or rdata[match.end() : match.end() + 1] != b"\0" or match.group().startswith(b"gml_"):
                continue  # gml_Script_* records are function ids, which share the 100000+ range
            names.setdefault(var_id, match.group().decode())
        return names

    def _find_name_table(self, mem: _Memory) -> int:
        """The runner's char*[slot] variable name table, which also names variables added at run time
        (struct members, variable_instance_set). Found by value: pointers in .data whose entries match known names
        at a spread of slots. A few known names may be wrong (YYVAR look-alikes), so 3/4 of them is enough.
        Some runners keep copies that only cover the names known at load; the live table is the one that
        also has names past the last known slot."""
        known = sorted(self._names.items())
        if len(known) < 8:
            return 0
        probes = [known[i * (len(known) - 1) // 15] for i in range(16)]

        def entry_text(table: int, var_id: int) -> str | None:
            entry = mem.u64(table + 8 * (var_id - USER_VARIABLE_BASE))
            return mem.cstring(entry, 128) if entry else None

        best, best_score = 0, None
        for _, value in self._data_pointers():
            if not any(entry_text(value, var_id) == name for var_id, name in probes[:4]):
                continue
            count = sum(entry_text(value, var_id) == name for var_id, name in probes)
            if count < len(probes) * 3 // 4:
                continue
            last_known = next((var_id for var_id, name in reversed(known[-64:]) if entry_text(value, var_id) == name), known[-1][0])
            beyond = sum(_is_name(entry_text(value, last_known + i)) for i in range(1, 33))
            if best_score is None or (beyond, count) > best_score:
                best, best_score = value, (beyond, count)
        return best

    @property
    def variable_name_count(self) -> int:
        """Number of variable names known up front (VARI names or YYVAR records)."""
        return len(self._names)

    def variable_name(self, var_id: int, mem: _Memory | None = None) -> str:
        """Returns the name of a variable id, or "var#<id>" if it has none."""
        name = self._names.get(var_id)
        if name is None and self._name_table and mem is not None and USER_VARIABLE_BASE <= var_id < USER_VARIABLE_BASE + _MAX_MAP_CAPACITY:
            entry = mem.u64(self._name_table + 8 * (var_id - USER_VARIABLE_BASE))
            text = mem.cstring(entry, 128) if entry else None
            if _is_name(text):
                name = self._names[var_id] = text
        return name or f"var#{var_id}"

    # ---------------------------------------------------------------- objects
    def _map_header(self, mem: _Memory, obj: int, offset: int) -> tuple[int, int] | None:
        """(capacity, elements) of the variable hash map pointed to by obj+offset, None if it isn't one.
        The header is {int capacity, int count, int mask, int grow threshold, Element* elements}."""
        hashmap = mem.u64(obj + offset)
        header = mem.read(hashmap, 24) if hashmap else None
        if header is None:
            return None
        capacity, count, mask = struct.unpack_from("<iii", header)
        if not 0 < capacity <= _MAX_MAP_CAPACITY or capacity & (capacity - 1) or mask != capacity - 1 or not 0 <= count <= capacity:
            return None
        return capacity, struct.unpack_from("<Q", header, 16)[0]

    def _variable_slots(self, mem: _Memory, obj: int, offset: int | None = None) -> list[tuple[int, int]]:
        """(var id, RValue address) of every variable in an object's variable hash map."""
        header = self._map_header(mem, obj, self._varmap_offset if offset is None else offset)
        if header is None:
            return []
        capacity, elements = header
        data = mem.read(elements, capacity * HASHMAP_SLOT_SIZE)
        if data is None:
            return []
        result = []
        for i in range(capacity):
            rvalue, key, hash_value = struct.unpack_from("<QiI", data, i * HASHMAP_SLOT_SIZE)
            if hash_value and rvalue:
                result.append((key, rvalue))
        return result

    def _find_global_object(self, mem: _Memory) -> int:
        """The YYObjectBase referenced from .data whose variable map holds the most named variables.
        This also tells where YYObjectBase keeps its map in this runner version."""
        best, best_count = 0, 0
        for _, value in self._data_pointers():
            if mem.u64(value) != self.vtable_object:
                continue
            for offset in VARMAP_OFFSETS:
                slots = self._variable_slots(mem, value, offset)
                named = sum(1 for key, _ in slots if key in self._names) if self._names else len(slots)
                if named > best_count:
                    best, best_count, self._varmap_offset = value, named, offset
        if not best:
            raise GameMakerError("global object not found")
        return best

    def _plausible_rvalue(self, mem: _Memory, raw: bytes) -> bool | None:
        """True if raw looks like a set RValue, False if it looks like an empty one, None if it can't be one."""
        value, kind = struct.unpack_from("<Q", raw)[0], struct.unpack_from("<I", raw, RVALUE_KIND_OFFSET)[0] & 0xFFFFFF
        if kind in (KIND_REAL, KIND_BOOL):
            number = struct.unpack_from("<d", raw)[0]
            if number == 0:
                return False
            return True if number == number and 1e-200 < abs(number) < 1e300 else None
        if kind in (KIND_INT32, KIND_INT64):
            return True
        if kind == KIND_STRING:
            return True if value and mem.cstring(mem.u64(value) or 0, 64) is not None else None
        if kind in (KIND_ARRAY, KIND_OBJECT):
            return True if value and mem.u64(value) is not None else None
        if kind in (KIND_UNDEFINED, KIND_UNSET, KIND_NULL, KIND_PTR, KIND_REF):
            return False
        return None

    def _array_fields(self, mem: _Memory, array: int, layout: tuple[int, int]) -> tuple[int, int, int] | None:
        """(elements, length, set elements among the first 16) of an array under a candidate layout,
        None if the elements don't look like RValues."""
        elements, length = mem.u64(array + layout[0]), mem.i32(array + layout[1])
        if length is None or not 0 <= length <= _MAX_ARRAY_LENGTH or (length and not elements):
            return None
        sample = min(length, 16)
        data = mem.read(elements, RVALUE_SIZE * sample) if sample else b""
        if data is None:
            return None
        set_count = 0
        for i in range(sample):
            plausible = self._plausible_rvalue(mem, data[i * RVALUE_SIZE : (i + 1) * RVALUE_SIZE])
            if plausible is None:
                return None
            set_count += plausible
        return elements, length, set_count

    def _calibrate_arrays(self, mem: _Memory, arrays: list[int]) -> None:
        """Find where array objects keep their element pointer and length. Candidate layouts have to decode
        every sampled array into plausible RValues. The best one decodes the most set elements; between fields
        that do equally well (length vs capacity), the smaller one is the length."""
        arrays = arrays[:64]
        if not arrays:
            return
        best_layout, best_score = None, None
        for elements_offset in range(0, 0xB0, 8):
            for length_offset in range(0, 0xB0, 4):
                if length_offset // 8 == elements_offset // 8:
                    continue
                fields = [self._array_fields(mem, array, (elements_offset, length_offset)) for array in arrays]
                if None in fields:
                    continue
                score = (sum(field[2] for field in fields), -sum(field[1] for field in fields))
                if score[0] and (best_score is None or score > best_score):
                    best_layout, best_score = (elements_offset, length_offset), score
        self._array_layout = best_layout
        logger.info(f"GameMaker: array layout {best_layout}")

    def _describe(self, mem: _Memory, name: str, var_id: int, address: int) -> GMVariable:
        """Decode the RValue at address into a GMVariable."""
        raw = mem.read(address, RVALUE_SIZE)
        if raw is None:
            return GMVariable(name, var_id, -1, address, "??")
        value, kind = struct.unpack_from("<Q", raw)[0], struct.unpack_from("<I", raw, RVALUE_KIND_OFFSET)[0] & 0xFFFFFF
        child = 0
        if kind in (KIND_REAL, KIND_BOOL):
            text = repr(struct.unpack_from("<d", raw)[0])
        elif kind == KIND_INT32:
            text = str(struct.unpack_from("<i", raw)[0])
        elif kind == KIND_INT64:
            text = str(struct.unpack_from("<q", raw)[0])
        elif kind == KIND_STRING:
            chars = mem.u64(value) if value else None
            text = repr(mem.cstring(chars, 256) if chars else "")
        elif kind == KIND_ARRAY:
            fields = self._array_fields(mem, value, self._array_layout) if value and self._array_layout else None
            text, child = (f"array[{fields[1]}]", value) if fields else ("array", 0)
        elif kind == KIND_OBJECT and value and mem.u64(value) in (self.vtable_object, self.vtable_instance):
            instance = self._instance(mem, value) if mem.u64(value) == self.vtable_instance else None
            text, child = (f"instance {instance.object_name} ({instance.id})" if instance else "struct"), value
        elif kind == KIND_OBJECT and value and self.vtable_method and mem.u64(value) == self.vtable_method:
            text = "method"
        elif kind in (KIND_PTR, KIND_OBJECT, KIND_REF):
            text = f"{KIND_NAMES[kind]} {hex(value)}"
        else:
            text = KIND_NAMES.get(kind, f"kind {kind}")
        return GMVariable(name, var_id, kind, address, text, child)

    def variables(self, obj: int) -> list[GMVariable]:
        """Variables of the global object, an instance or a struct, sorted by name.

        Args:
            obj (int): Address of the YYObjectBase/CInstance

        Returns:
            list: GMVariable of every set variable in the object's variable map
        """
        with self._open_memory() as handle:
            mem = _Memory(handle)
            result = [self._describe(mem, self.variable_name(key, mem), key, rvalue) for key, rvalue in self._variable_slots(mem, obj)]
        return sorted((variable for variable in result if variable.kind != KIND_UNSET), key=lambda variable: variable.name.lower())

    def global_variables(self) -> list[GMVariable]:
        """Returns the variables of the global object (global.*)."""
        return self.variables(self.global_object)

    def array_elements(self, array: int, limit: int = 10000) -> list[GMVariable]:
        """Elements of an array.

        Args:
            array (int): Address of the array object (GMVariable.child of an array)
            limit (int): Maximum number of elements returned

        Returns:
            list: GMVariable per element, var_id is the index
        """
        if self._array_layout is None:
            return []
        with self._open_memory() as handle:
            mem = _Memory(handle)
            fields = self._array_fields(mem, array, self._array_layout)
            if fields is None:
                return []
            elements, length, _ = fields
            return [self._describe(mem, f"[{i}]", i, elements + RVALUE_SIZE * i) for i in range(min(length, limit))]

    # ---------------------------------------------------------------- instances
    def _calibrate_instances(self, mem: _Memory, candidates: list[int]) -> None:
        """Find CInstance::m_Object (a CObjectGM* whose first field is the object name) and the
        {flags, id, object_index} block. Both move between runner versions."""
        object_votes = dict.fromkeys(CINSTANCE_OBJECT_OFFSETS, 0)
        member_votes = dict.fromkeys(CINSTANCE_MEMBER_OFFSETS, 0)
        for address in candidates[:256]:
            for offset in CINSTANCE_OBJECT_OFFSETS:
                name = mem.cstring(mem.u64(mem.u64(address + offset) or 0) or 0, 128)
                object_votes[offset] += bool(name) and bool(_IDENTIFIER.fullmatch(name.encode()))
            for offset in CINSTANCE_MEMBER_OFFSETS:
                instance_id, object_index = mem.i32(address + offset + 4), mem.i32(address + offset + 8)
                member_votes[offset] += (
                    instance_id is not None and USER_VARIABLE_BASE <= instance_id and object_index is not None and 0 <= object_index < 1 << 20
                )
        offset, votes = max(object_votes.items(), key=lambda item: item[1])
        self._object_offset = offset if votes else None
        offset, votes = max(member_votes.items(), key=lambda item: item[1])
        self._member_offset = offset if votes else None
        logger.info(f"GameMaker: CInstance object offset {self._object_offset}, member offset {self._member_offset}")

    def _instance(self, mem: _Memory, address: int) -> GMInstance | None:
        """The instance at address, None if it isn't a constructed CInstance."""
        if self._object_offset is None or mem.u64(address) != self.vtable_instance:
            return None
        object_gm = mem.u64(address + self._object_offset)
        name = mem.cstring(mem.u64(object_gm) or 0, 128) if object_gm else None
        if not name or not _IDENTIFIER.fullmatch(name.encode()):
            return None  # freed or not yet constructed
        if self._member_offset is None:
            return GMInstance(address, 0, -1, name)
        return GMInstance(address, mem.i32(address + self._member_offset + 4) or 0, mem.i32(address + self._member_offset + 8) or -1, name)

    def instances(self) -> list[GMInstance]:
        """Live instances, found by scanning writable memory for the CInstance vtable.

        Returns:
            list: GMInstance sorted by object name and id
        """
        candidates = self._scan_qword(self.vtable_instance)
        with self._open_memory() as handle:
            mem = _Memory(handle)
            if self._object_offset is None:
                self._calibrate_instances(mem, candidates)
            result = [instance for instance in (self._instance(mem, address) for address in candidates) if instance]
        return sorted(result, key=lambda instance: (instance.object_name.lower(), instance.id))

    # ---------------------------------------------------------------- address table
    @staticmethod
    def value_type(kind: int) -> typedefs.ValueType | None:
        """PINCE value type that edits a variable of the given kind in place, None if it can't be edited."""
        if kind in (KIND_REAL, KIND_BOOL):
            return typedefs.FloatValueType(64)
        if kind == KIND_INT32:
            return typedefs.IntegerValueType(32, value_repr=typedefs.VALUE_REPR.SIGNED)
        if kind == KIND_INT64:
            return typedefs.IntegerValueType(64, value_repr=typedefs.VALUE_REPR.SIGNED)
        if kind == KIND_STRING:
            return typedefs.StringValueType("utf-8", length=64)
        return None

    def address_expression(self, rvalue: int, kind: int, indices: list[int] | None = None) -> str | typedefs.PointerChainRequest:
        """Address table expression that reaches a variable's value.
        Strings go through RValue -> RefString -> chars. Array elements go through each array's element buffer,
        so the row keeps working when the game reallocates the array.

        Args:
            rvalue (int): Address of the variable's RValue (for array elements: the RValue holding the outermost array)
            kind (int): RValue kind of the value, see KIND_*
            indices (list): Element indices from the outermost array inwards, empty or None for a plain variable

        Returns:
            str: Absolute address
            PointerChainRequest: Pointer chain rooted at rvalue
        """
        offsets = []
        for index in indices or []:
            offsets += [self._array_layout[0] if self._array_layout else 0, RVALUE_SIZE * index]
        if kind == KIND_STRING:
            offsets += [0, 0]
        return typedefs.PointerChainRequest(hex(rvalue), offsets) if offsets else hex(rvalue)


# The runtime of the current process or None.
_runtime: GameMakerRuntime | None = None


def init_gamemaker() -> GameMakerRuntime:
    """Find the GameMaker runner structures of the current process. Reuses the previous result for the same process.

    Returns:
        GameMakerRuntime: The runtime of the current process

    Raises:
        GameMakerError: If no supported runner is found
    """
    global _runtime
    pid = debugcore.currentpid
    if pid == -1:
        raise GameMakerError("no process attached")
    if _runtime is not None:
        return _runtime
    info = detect_runner(pid)
    if info is None:
        raise GameMakerError("no GameMaker runner found in this process")
    _runtime = GameMakerRuntime(info)
    return _runtime


def get_runtime() -> GameMakerRuntime | None:
    """Returns the active GameMakerRuntime or None if init_gamemaker() hasn't succeeded."""
    return _runtime


def reset() -> None:
    """Drop the cached runtime. Call when the inferior changes/exits."""
    global _runtime
    _runtime = None
