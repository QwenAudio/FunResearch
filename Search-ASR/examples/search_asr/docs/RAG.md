# External RAG interface

No internal RAG binary, model or lexicon is distributed.
The existing scheduler expects an unencrypted TCP daemon on a trusted network:

- `PING\n` -> `PONG`.
- UTF-8 query followed by `\n` -> UTF-8 result text, then close connection.
- The original result representation is pipe-separated candidates, e.g. `Foo|Fou`.
- Default query timeout: 10 seconds.
- Query preprocessing replaces CR/LF with spaces.

The operator implements and supplies their own authorized lexicon service.
Changing lexicons changes evaluation conditions. Change `RAG_HOTWORD_PATH` as a
cache namespace when changing your lexicon. Do not expose this TCP service publicly.

Legacy runtime error behavior is retained: some timeout/network error branches
log warnings and return an empty-result observation. Startup preflight prevents
missing service configuration, but does not guarantee runtime availability.
Such runs require tool-log review and must not be described as fully successful
retrieval. A fail-closed runtime policy needs separate approval/testing.
