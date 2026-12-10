# Privacy policy: Kogni·OS Memory

Last updated 2026-12-10.

**What is stored.** Only the facts and notes saved through the plugin's tools.

**Where.** In a SQLite database on your own machine, `~/.kognios/claude.db` by default (set `KOGNIOS_DB` to move it).

**What is sent.** The author receives nothing. The server makes no network requests and has no telemetry. On first run, `uvx` downloads the package and its dependencies from PyPI, and a Python interpreter from GitHub if you have no suitable one. Anything Claude reads back from memory becomes part of your conversation with Claude and is handled under Anthropic's privacy policy.

**How long.** Until you delete it. Ask Claude to forget a fact or delete a note. To erase everything, close Claude and delete `claude.db`, `claude.db-wal` and `claude.db-shm`.

**Questions.** Open an issue at https://github.com/lavkeshdwivedi/kogniOS/issues without including private data.
