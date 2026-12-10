# Kogni·OS Memory

Persistent local memory for Claude. Ask it to remember something in one session and look it up in the next.

## Tools

| Tool | What it does |
|---|---|
| `remember` | Save or replace a fact under a key |
| `recall` | Read one fact, or all of them |
| `forget` | Delete a fact |
| `save_note` | Save longer text |
| `search_notes` | Full-text search over saved notes |

## Requirements

[uv](https://docs.astral.sh/uv/) on your PATH. The plugin uses it to run the `kognios-mcp` server from PyPI.

## Examples

- "Remember that we deploy with `make release`."
- "What did I tell you about deploys?"
- "Save these meeting notes, then find the part about pricing."

## Privacy

Everything is stored in `~/.kognios/claude.db` on your machine (set `KOGNIOS_DB` to move it). The server makes no network requests and collects no telemetry. Anything Claude reads back from memory becomes part of your conversation with Claude. Delete the file to erase all data.

## License

MIT
