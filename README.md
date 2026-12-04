# Zachtronics-Minigame-Autosolver

Are you achievement hunter? Do you love zachtronics games? Are you tired after 20 minigames while completing only 3? You have come to the right place, welcome to my ultimate collection of zachtronics minigame autosolvers!

This project is designed as a **growing, modular collection** of automated Zachtronics minigame solvers sharing a single macOS window controller, vision/input layer, session logger, and interactive terminal menu with automatic per-game submenus (`v1.3.0`).

---

## Supported Minigames

| Parent Game | Minigame | Status | Notes |
| :--- | :--- | :---: | :--- |
| **SHENZHEN I/O** | *Shenzhen Solitaire* | ✅ **Working** | Dynamic green-felt board vision, weighted A* solver, closed-loop drag verification, automatic `NEW GAME` |
| **Opus Magnum** | *Sigmar's Garden* | ✅ **Working** | Dynamic 91-hex board vision (14 lit & faded marble templates + exact 55-marble deck assignment), bitmask DFS solver, closed-loop click verification, automatic `NEW GAME` |
| **MOLEK-SYNTEZ** | *Solitaire* | ✅ **Working** | Dynamic button-bar anchor vision (1-bit rank templates + inverted cheated-card detection + `VICTORY` overlay), weighted A* solver with strategic cheating, closed-loop click verification, automatic `NEW GAME` |
| **U.V.S. Nirmana** | *Eternal Solitaire* | ✅ **Working** | Dynamic central `SCORE`-disc anchor vision (phase-invariant 1-bit single & multi-digit OCR, crimson peril-ring & teal glow detection), multi-alpha high-score beam search (regularly 105–120+ pts), closed-loop sowing/capture verification |
| *More Zachtronics games* | *Coming soon* | 🗓️ **Roadmap** | Architecture is built to drop in isolated solvers under `src/solvers/` (with automatic per-game submenus for collections like Last Call BBS) |

---

## Requirements & OS Constraints

- **macOS only**: Built specifically around macOS Quartz (`CGWindowListCopyWindowInfo`, `CGEventPost` via `kCGHIDEventTap`) and `mss` screen capture. Windows and Linux are **not** supported.
- **Python 3.10+**
- **`make`** *(strongly recommended)*: Automatically creates `.venv/`, installs dependencies from `pyproject.toml`, runs incremental `ruff` / `mypy --strict` checks, and launches the interactive menu.
- **macOS Privacy Permissions** *(required for your terminal app, e.g., Ghostty, Terminal, iTerm2)*:
  1. **Screen & System Audio Recording**: `System Settings → Privacy & Security → Screen & System Audio Recording` — enables reading the game board from the screen.
  2. **Accessibility**: `System Settings → Privacy & Security → Accessibility` — enables sending mouse clicks and drags to the game.
  3. **Fully quit (`Cmd+Q`) and reopen your terminal app** after toggling either permission so macOS applies the change. *(If a permission was already checked from an older version, toggle it off and back on, then restart the terminal.)*

---

## Resolution & Display Support

- **Dynamic resolution & aspect ratio**: Solvers detect each game board dynamically on screen (Shenzhen Solitaire locates the dark-green felt board; Sigmar's Garden locates the warm-beige hexagonal board; MOLEK-SYNTEZ anchors to the bottom button bar; Eternal Solitaire locates the central `SCORE` medallion disc) and map normalized coordinates back to live logical macOS screen points. This makes them independent of monitor aspect ratio (16:9, 16:10, MacBook notch displays, ultrawide), Retina scaling, and fullscreen vs. windowed mode.
- **Recommended resolution**: **Native fullscreen or ≥ 1280×800** (tested live at `2048×1330` fullscreen and verified across `0.5×`–`2.0×` resizes from `1024×665` up to `4096×2660`). Higher resolutions keep card glyphs and marble symbols crisper with the widest recognition margins.

---

## How to Use

1. Launch the interactive menu from your terminal:
   ```bash
   make
   # or:
   make run
   ```
   *(First run automatically creates `.venv/` and installs all dependencies. You can also double-click **`start.command`** in Finder.)*
2. **Select a Minigame**: Use `↑`/`↓` (or number keys) and press `Enter`.
3. **Set Target Finishes**: Type how many wins you want (e.g., `100`), or leave blank and press `Enter` for **Unlimited (`∞`)**.
4. **Switch to the Game**: Open the minigame inside the Zachtronics game and `Cmd+Tab` into the game window. The solver waits until the game window is focused, reads the board, computes a winning sequence, and plays automatically.
5. **Stop Anytime**: `Cmd+Tab` away from the game window (every mouse action is focus-guarded and immediately aborts if the game loses focus), then press **`ESC`**, **`Q`**, or **`Ctrl+C`** in the terminal to return to the selector menu.

### Session Logs
Each launch writes diagnostic logs to `logs_YYYYMMDD_HHMMSS.log` in the project directory (gitignored), with a `=== === === === ===` banner separating each session inside the same launch.

---

## What It Can & Can't Do

### What It Can Do
- **Solve full games hands-free**: Play 1 game, 100 games for achievements, or run indefinitely (`∞`), automatically clicking `NEW GAME` after wins and skipping the rare unsolvable deal.
- **Start from any point**: Works from a fresh deal, an empty post-win board, or even an in-progress mid-game board.
- **Closed-loop self-healing**: All solvers verify the live board after every move against the expected post-move state (Shenzhen auto-move cascades, Sigmar's 91-bit occupancy mask, MOLEK-SYNTEZ stack collapses and cheated cards, Eternal Solitaire 12-pit counts, peril state, and lingering sowing/capture glows), automatically retry missed drags/clicks cleanly, and replan mid-game if the board ever diverges.
- **Focus-guarded input safety**: Checks that the target game window is frontmost before every click and drag so it never clicks into other apps if you `Cmd+Tab` away.
- **Dry-run mode**: If the target game isn't open, waits 10 seconds and runs a harmless stub so you can test the UI without launching a game.

### What It Can't Do
- **Not cross-platform**: Does not run on Windows or Linux (macOS Quartz/HID APIs only).
- **Cannot run in the background / minimized**: Because Zachtronics games (Mono/SDL2) require real focus + cursor events and visible frames for screen capture, the game must remain **visible and focused** while the bot plays—don't move the mouse or cover the board with overlays/popups during a solve.
- **Cannot bypass missing macOS permissions**: Without both **Screen Recording** and **Accessibility** granted to your terminal app, macOS silently hides the game window or drops synthetic mouse input.
- **Not a memory-hacking / cheat tool**: It only sees pixels and sends mouse inputs like a human player; it does not patch game files or read process memory.

---

## Development Commands

| Command | Description |
| :--- | :--- |
| `make` / `make run` | Type-check/lint (incrementally) and launch the level selector |
| `make check` | Run `ruff` linter and `mypy --strict` type checker |
| `make test` | Run the `pytest` test suite |
| `make format` | Auto-format and fix imports via `ruff` |
| `make clean` | Clean caches and build stamps (keeps `.venv`) |
| `make clean-all` | Clean everything including `.venv` |
