# Zachtronics-Minigame-Autosolver

Are you achievement hunter? Do you love zachtronics games? Are you tired after 20 minigames while completing only 3? You have come to the right place, welcome to my ultimate collection of zachtronics minigame autosolvers!

---

## Requirements & Platform

- **macOS only**: Uses macOS Quartz (`CGWindowListCopyWindowInfo` and `CGEventPostToPid`) to detect the active game window, send mouse inputs directly to the game process PID, and listen globally for `ESC` to stop the solver at any time.
- **Python 3.10+**
- **`make`** *(strongly recommended)*: Handles virtual environment creation (`.venv`), dependency installation, incremental linting/type-checking, and launching automatically.
- **macOS Accessibility Permission**: Grant your terminal app Accessibility / Input Monitoring permission in **System Settings → Privacy & Security** so the global `ESC` kill-switch works while the game window is focused.

---

## Quick Start

Run from the terminal using `make`:

```bash
make
# or:
make run
```

*(On the first run, `make` automatically creates `.venv/` and installs all dependencies from `pyproject.toml`. Subsequent launches are instant.)*

You can also double-click **`start.command`** in Finder on macOS.

### How It Works

1. **Select a Minigame**: Use `↑`/`↓` arrow keys (or number keys) in the terminal menu and press `Enter`.
2. **Set Target Finishes**: Enter how many games you want the solver to win (e.g. `100`), or leave blank and press `Enter` for **Unlimited (`∞`)**.
3. **Focus the Game**: `Cmd+Tab` into the open Zachtronics game window—the solver waits until the game window is in front before starting.
4. **Stop Anytime**: Press **`ESC`** at any time (even while inside the game window) to stop the solver and return to the level selector menu.

---

## Direct CLI Options

You can also pass arguments to skip the initial menu or list available solvers:

```bash
# List registered solver keys
make run ARGS="--list"

# Launch a specific solver directly for 10 wins
make run ARGS="shenzhen -n 10"
```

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
