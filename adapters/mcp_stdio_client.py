"""Minimal MCP stdio JSON-RPC client.

Reason for not using the official `mcp` SDK: it validates `structuredContent`
against the tool's `outputSchema` and chokes on legitimate `None` values for
fields like `validTo` (bi-temporal validity, often null). Our bench needs the
text content only, not the structured payload, so we bypass the validator.

The MCP protocol is JSON-RPC 2.0 over stdio. Each message is a single line of
JSON terminated by '\\n'. Server messages we care about:
- `result.tools` (list_tools)
- `result.content[].text` (call_tool — text content blocks)

Lifecycle per question:
    client = MCPStdioClient(command, args, env)
    client.start()        # spawns subprocess, sends initialize
    client.list_tools()
    client.call_tool("nex_learn", {...})
    client.call_tool("nex_search", {...})
    client.stop()         # closes stdin, waits for exit
"""
from __future__ import annotations
import json
import os
import subprocess
import threading
import time
import uuid
from queue import Queue, Empty
from typing import Any


class MCPClientError(RuntimeError):
    pass


class MCPStdioClient:
    def __init__(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        startup_timeout: float = 10.0,
        call_timeout: float = 60.0,
    ):
        self.command = command
        self.args = args
        self.env = env
        self.startup_timeout = startup_timeout
        self.call_timeout = call_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._responses: dict[str, dict[str, Any]] = {}
        self._cv = threading.Condition()
        self._stderr_buf: list[str] = []
        self._next_id = 0

    # ---- lifecycle ----------------------------------------------------------

    def start(self) -> dict[str, Any]:
        merged_env = dict(os.environ) if self.env is None else dict(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            bufsize=0,
        )
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._stderr_loop, daemon=True).start()

        # Send initialize handshake.
        init_result = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nex-local-bench", "version": "0.1"},
            },
        )
        # Spec requires sending `notifications/initialized` after initialize.
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return init_result

    def stop(self):
        if not self._proc:
            return
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        self._proc = None

    # ---- RPC ----------------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        r = self._rpc("tools/list", {})
        return r.get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        r = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return r

    def text_content(self, result: dict[str, Any]) -> str:
        """Pull the first text block out of an MCP tool result."""
        for c in (result.get("content") or []):
            if c.get("type") == "text":
                return c.get("text") or ""
        return ""

    # ---- internals ----------------------------------------------------------

    def _next_request_id(self) -> str:
        self._next_id += 1
        return f"req-{self._next_id}"

    def _send(self, msg: dict[str, Any]):
        if not self._proc or not self._proc.stdin:
            raise MCPClientError("subprocess not started or stdin closed")
        line = (json.dumps(msg) + "\n").encode("utf-8")
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_request_id()
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self._send(msg)
        # Wait for matching response
        deadline = time.time() + self.call_timeout
        with self._cv:
            while req_id not in self._responses:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise MCPClientError(f"timeout waiting for {method}")
                self._cv.wait(timeout=remaining)
            resp = self._responses.pop(req_id)
        if "error" in resp:
            raise MCPClientError(f"{method} error: {resp['error']}")
        return resp.get("result", {})

    def _read_loop(self):
        assert self._proc and self._proc.stdout
        for raw in self._proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                # Not a JSON-RPC line, possibly a stray log. Skip.
                continue
            req_id = msg.get("id")
            if req_id is not None:
                with self._cv:
                    self._responses[str(req_id)] = msg
                    self._cv.notify_all()
            # else: notification — ignored

    def _stderr_loop(self):
        assert self._proc and self._proc.stderr
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_buf.append(line)
                if len(self._stderr_buf) > 200:
                    self._stderr_buf = self._stderr_buf[-200:]

    def stderr_tail(self, n: int = 20) -> list[str]:
        return list(self._stderr_buf[-n:])


if __name__ == "__main__":
    # Smoke test — reads DSN from .env (NEX_BENCH_PG_*) like the real adapter.
    from pathlib import Path
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

    pw = os.environ.get("NEX_BENCH_PG_PASSWORD")
    if not pw:
        raise SystemExit("NEX_BENCH_PG_PASSWORD missing — copy .env.example to .env first")

    from urllib.parse import quote
    NODE_BIN = os.environ.get(
        "NEX_BENCH_NODE",
        "/home/simple/.nvm/versions/node/v22.22.1/bin/node",
    )
    SERVER = os.environ.get(
        "NEX_BENCH_SERVER",
        "/home/simple/studiomeyer/mcp/mcp-nex/dist/server.js",
    )
    user = os.environ.get("NEX_BENCH_PG_USER", "matthiasmeyer")
    host = os.environ.get("NEX_BENCH_PG_HOST", "127.0.0.1")
    port = os.environ.get("NEX_BENCH_PG_PORT", "5433")
    db = os.environ.get("NEX_BENCH_PG_DBNAME", "matthiasmeyer_db")
    DSN = f"postgresql://{quote(user)}:{quote(pw)}@{host}:{port}/{db}"

    tenant = f"bench-smoke-{uuid.uuid4().hex[:8]}"
    client = MCPStdioClient(
        command=NODE_BIN,
        args=[SERVER],
        env={
            "DATABASE_URL": DSN,
            "NEX_TENANT_ID": tenant,
            "PATH": "/usr/bin:/usr/local/bin",
        },
    )
    init = client.start()
    print(f"initialized: {init.get('serverInfo', {}).get('name')} v{init.get('serverInfo', {}).get('version')}")
    tools = client.list_tools()
    print(f"tools: {len(tools)}")

    r = client.call_tool("nex_learn", {
        "category": "research",
        "content": "[2024/03/15 (Fri) 18:30] [user] My dog Rocco is a 4-year-old border collie.",
        "project": "bench-smoke",
        "tags": ["bench", "smoke"],
    })
    print(f"nex_learn: {client.text_content(r)[:200]}")

    r = client.call_tool("nex_search", {
        "query": "What kind of dog do I have?",
        "project": "bench-smoke",
        "limit": 5,
    })
    print(f"nex_search: {client.text_content(r)[:500]}")

    client.stop()
