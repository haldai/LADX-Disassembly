# Game Runtime Assets

This directory contains the only compiled game artifacts required by the RL
environment:

```text
rom/ladx.gbc                   English LADX v1.0 training ROM
symbols/ladx.sym               RGBDS symbol map used by the state extractor
states/tail_cave_room2.state   deterministic Tail Cave room-2 reset
```

The environment does not build the ROM and has no dependency on LADX assembly
source. Runtime code reads the symbol file and emulator memory directly. The
canonical room-2 state lives here because it is the default for the current
task; the complete 54-state curriculum and debugging corpus is preserved in
the repository-level `save_states/` directory.

## Integrity

| File | SHA-256 |
| --- | --- |
| `rom/ladx.gbc` | `c95dd3d9cb798e86c28e3269554e458d434bf3277b96cadf5bc81cfacfb5ee60` |
| `symbols/ladx.sym` | `a89e19ad95071b07ae0f728be1e29272594457cad9a2756ed2657f1f7f860c79` |
| `states/tail_cave_room2.state` | `c35d28aaa2bb8f409e750642f6e27f7580fab9aa5cef267ee9822f7e917210de` |

The ROM is copyrighted game data. Keep this branch private unless you have the
right to distribute it. Training runs, replay buffers, RAM dumps, and
screenshots remain ignored local artifacts. The existing `save_states/` files
are intentionally tracked; additional states require an explicit decision to
add them to the reproducible corpus.
