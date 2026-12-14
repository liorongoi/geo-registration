# 9. MCP agents use tokens the app issues to signed-in users

Date: 2026-12-14 · Status: proposed

## Context

SRS FR-MCP-005 asks for the MCP server on Streamable HTTP with OAuth 2.1 access tokens
issued for an AD user, and FR-XFM-007 asks for point transforms limited to what that user
may see. Users sign in with their AD name and password (NFR-SEC-001); the site has no
OAuth authorization server in front of AD. Lior accepted the default on 14 Dec 2026: the
app issues its own tokens to users signed in through AD.

## Decision

- A signed-in user issues a token on `POST /mcp-tokens`, with a name (the agent's) and a
  life of 1 to 90 days. The token is shown once. Only its SHA-256 is kept, with its owner,
  name and end, in the queue's PostgreSQL database (`mcp_tokens`).
- An agent sends it as an RFC 6750 bearer token to `/mcp` and acts as its owner: the
  same jobs and files the owner sees in the app, and the same audit trail, with the
  token's name as the agent.
- The owner or an administrator lists and removes tokens. A user holds at most 20 live
  tokens.
- `/mcp` answers only addresses on the admin's allow-list (`--mcp-allow`) and this
  machine (FR-MCP-003). Behind the site's NGINX, the address NGINX saw
  (`X-Forwarded-For`, its last entry) is the one checked, against the allow-list only.
  NGINX must set it itself (`proxy_set_header X-Forwarded-For
  $proxy_add_x_forwarded_for;`), so a caller cannot choose it.
- The MCP Python SDK (`mcp`, MIT) serves the endpoint statelessly, with JSON answers.

## Consequences

- An agent's owner hands it the token by hand; there is no OAuth sign-in screen or
  dynamic client registration. An OAuth 2.1 authorization-code flow can be added later on
  top of the same token store, if agents that expect one are used.
- A token keeps the administrator flag its owner had when it was issued, until it ends
  or is removed. Removing an administrator from the AD group does not end their tokens:
  an administrator removes them.
- A token leaked from an agent's settings works until it ends or is removed; the `grt_`
  prefix lets a secret scanner find it.
