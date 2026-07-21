"""Compiled RGBDS symbol-file parsing for the isolated LADX RL runtime."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


_SYM_RE = re.compile(r"^\s*([0-9A-Fa-f]{2}):([0-9A-Fa-f]{4})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Symbol:
    name: str
    address: int
    bank: int | None = None


class SymbolTable:
    """Name-to-address lookup for LADX symbols."""

    def __init__(self, symbols: dict[str, Symbol]) -> None:
        self._symbols = symbols

    def __contains__(self, name: str) -> bool:
        return name in self._symbols

    def resolve(self, name: str) -> int:
        try:
            return self._symbols[name].address
        except KeyError as exc:
            raise KeyError(f"Unknown symbol: {name}") from exc

    def get(self, name: str, default: int | None = None) -> int | None:
        symbol = self._symbols.get(name)
        return default if symbol is None else symbol.address

    @classmethod
    def from_sym_file(cls, path: str | Path) -> "SymbolTable":
        symbols: dict[str, Symbol] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            match = _SYM_RE.match(line)
            if not match:
                continue
            bank = int(match.group(1), 16)
            address = int(match.group(2), 16)
            name = match.group(3)
            symbols[name] = Symbol(name=name, address=address, bank=bank)
        return cls(symbols)

def default_ladx_symbol_table(repo_root: str | Path = ".") -> SymbolTable:
    """Load the compiled symbol table shipped in ``game/symbols``."""

    root = Path(repo_root)
    candidates = (root / "game" / "symbols" / "ladx.sym", root / "ladx.sym")
    for path in candidates:
        if path.exists():
            return SymbolTable.from_sym_file(path)
    raise FileNotFoundError(
        f"Compiled LADX symbol file not found; expected {candidates[0]}"
    )
