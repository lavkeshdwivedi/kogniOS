# Kogni·OS Memory

Persistent local memory for Claude. Ask it to remember something in one session and look it up in the next.

## Tools

| Tool | What it does |
|---|---|
| `remember` | Save or replace a short fact under a key |
| `recall` | Read one fact, or list them |
| `forget` | Delete a fact |
| `save_note` | Save or replace longer text under a label |
| `search_notes` | Full-text search over saved notes |
| `delete_note` | Delete a note |

## Requirements

[uv](https://docs.astral.sh/uv/) on your PATH. The plugin uses it to download the `kognios` package from PyPI and run its `kognios-mcp` server. If you have no Python 3.11 or newer, uv also downloads one from GitHub.

## Examples

- "Remember that we deploy with `make release`."
- "What did I tell you about deploys?"
- "Save these meeting notes, then find the part about pricing."

## Troubleshooting

- **The tools don't appear in your first session.** The first start downloads the package and can take longer than Claude Code waits. Run `uvx --from "kognios[mcp]==1.7.0" python -c "import kognios.mcp.server, mcp.server.fastmcp"` once in a terminal, then restart Claude Code.
- **`uvx` is not found.** Install uv, then open a new terminal.
- **"database is locked".** Another session is writing. Try again.
- **Memory looks empty.** Check whether `KOGNIOS_DB` is set differently between sessions.

## Privacy

Everything is stored on your machine in `~/.kognios/claude.db`. The server makes no network requests and collects no telemetry. See the [privacy policy](PRIVACY.md).

## Support and security

Open an issue at https://github.com/lavkeshdwivedi/kogniOS/issues. To report a security problem privately, use "Report a vulnerability" on the repository's [Security tab](https://github.com/lavkeshdwivedi/kogniOS/security).

## License

MIT
