#!/usr/bin/env node
/**
 * Bench-server for nex-local-bench.
 *
 * Acts like the regular mcp-nex stdio server but wraps every tool call in
 * `withTenant(BENCH_TENANT_ID, BENCH_PLAN, ...)` — same pattern saas/server.ts
 * uses to bind a request to its tenant.
 *
 * That way the bench:
 *   - Never touches the 'local' tenant (= matthiasmeyer's daily memory).
 *   - Runs the exact handler code path a Free-Tier SaaS user gets,
 *     including plan-gate for agentic-search + reranker.
 *   - Cleans up by deleting all rows with tenant_id matching the bench prefix
 *     after the run.
 *
 * Required env:
 *   DATABASE_URL          — Postgres DSN (read by core/db.ts)
 *   BENCH_TENANT_ID       — per-question tenant id (e.g. nex-bench-XYZ-abcd)
 *   BENCH_PLAN            — 'free' | 'pro' | 'team' | 'scale'  (default 'free')
 */
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';

// Path to the locally-built mcp-nex dist/. Set MCP_NEX_DIST env to override.
const MCP_NEX_DIST = process.env.MCP_NEX_DIST
  ?? '/home/simple/studiomeyer/mcp/mcp-nex/dist';

const { TOOLS } = await import(`${MCP_NEX_DIST}/schemas/index.js`);
const { handleToolCall } = await import(`${MCP_NEX_DIST}/handlers/index.js`);
const { withTenant, disconnectDb } = await import(`${MCP_NEX_DIST}/core/db.js`);
const { validateToolInput } = await import(`${MCP_NEX_DIST}/lib/validation.js`);
const { validateArgsWithZod, ZodArgsError } = await import(
  `${MCP_NEX_DIST}/lib/zod-args.js`
);
await import(`${MCP_NEX_DIST}/schemas/zod-schemas.js`); // register

const TENANT = process.env.BENCH_TENANT_ID;
if (!TENANT || !TENANT.startsWith('nex-bench-')) {
  console.error('FATAL: BENCH_TENANT_ID missing or not prefixed nex-bench-');
  process.exit(1);
}
const PLAN = (process.env.BENCH_PLAN || 'free');
if (!['free', 'pro', 'team', 'scale'].includes(PLAN)) {
  console.error('FATAL: BENCH_PLAN must be one of free|pro|team|scale');
  process.exit(1);
}

const server = new Server(
  { name: 'nex-bench-stdio', version: '0.1.0' },
  { capabilities: { tools: {} } },
);

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOLS }));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;

  const errors = validateToolInput(name, args || {}, TOOLS);
  if (errors.length > 0) {
    return {
      content: [{ type: 'text', text: JSON.stringify({ error: errors.join('; ') }) }],
      isError: true,
    };
  }
  let validatedArgs;
  try {
    validatedArgs = validateArgsWithZod(name, args);
  } catch (e) {
    if (e instanceof ZodArgsError) {
      return {
        content: [{ type: 'text', text: JSON.stringify({ error: e.message }) }],
        isError: true,
      };
    }
    throw e;
  }
  // KEY LINE — same as saas/server.ts:171
  return withTenant(TENANT, PLAN, () => handleToolCall(name, validatedArgs));
});

const transport = new StdioServerTransport();
await server.connect(transport);
console.error(`[bench-server] tenant=${TENANT} plan=${PLAN} ready`);

process.on('SIGTERM', async () => {
  await disconnectDb();
  process.exit(0);
});
