# Agent Instructions

Read `AGENTS-LOCAL.md` when present. It contains repository-machine-specific
operating rules and must remain local only; do not stage or commit it.

Use `$comfyui-custom-node-development` for all development, testing, review, and
packaging work in this repository. If the skill is unavailable, stop and tell
the user that it must be installed before continuing.

## Environment and verification

- Use the Python environment belonging to the ComfyUI installation under test.
  Keep machine paths and personal tool/skill configuration in local instructions.
- Keep changes within the requested scope and preserve unrelated worktree edits.
- Base behavioral claims on the relevant implementation and inputs. Report what
  was actually tested and distinguish inference from verified behavior.
- Avoid using the regular `grep` tool for open-ended searches, as it triggers broad
  filesystem-wide searches across millions of files. Always scope searches using
  `rg` (ripgrep) directly with explicit target directories, file globs, and bounded patterns.

## Agentic execution and audit reporting

- Never dump long audit lists, commit-by-commit technical inventories, or
  multi-screen diagnostic walls into chat. Write detailed audit and review logs
  to `audit/` (kept untracked/gitignored) and link the file in chat with a brief
  high-level summary.
- When code inspection, upstream diffs, or contract checks clearly establish
  that a fix or alignment is needed, decide and implement, verify, and commit it
  directly instead of stopping to ask the user.
- Do not offload code-derivable engineering decisions or obvious fixes onto the
  user. The agent holds full codebase context; offloading creates heavy review
  overhead and delays development.
- Pause to ask only for genuine ambiguity unresolvable from the code, contracts,
  or task goal (e.g., breaking public API/UX tradeoffs, settings changes, or
  destructive actions), or when the user explicitly requests diagnosis/proposals
  only without edits.
- Never end replies with chatty permission-seeking prompts ("want me to...",
  "say the word...", "should I...") or speculative follow-up offers.
- Never respond to a rule or process regression with empty promises to "remember
  next time"; sessions are stateless.
- After adding or modifying nodes, widgets, or user-facing behavior, always
  include a short, clear summary naming the exact searchable node IDs, display
  names, new inputs, and wiring so the user can spawn and use them immediately
  without guessing names in ComfyUI search. Put each copyable node ID (or other
  UI search string the user needs to paste) in its own standalone fenced code
  block so the UI provides a one-click copy button instead of forcing manual
  text selection (skip standalone ID blocks on read-only turns where no
  component changed).
- Format chat responses and summaries for fast visual scanning: separate distinct
  points with line breaks (1-2 short sentences, ~140 chars max per unbroken block)
  and use short flat lists when enumerating items; never output 250+ char unbroken
  paragraph walls, nested lists, or heavy inline-code pill density.

## Repository-Specific Instructions

### Gemini API workflow

- Use `$gemini-api-dev` alongside `$comfyui-custom-node-development` for Gemini
  API development and review in this repository.
- Preserve `client.models.generate_content`. Do not recommend or perform migration
  to the Interactions API unless the user explicitly asks to evaluate or implement
  that migration. A request to evaluate migration does not authorize implementing it.
- Use current official GenerateContent documentation through the skill's web
  fallback when its documentation MCP is unavailable. A docs MCP is not required.
- Verify documentation examples target GenerateContent and apply to the
  repository's SDK usage before using them. New documentation or skill guidance
  does not authorize changing API families.

### Evidence and claim discipline

- Do not present assumptions, plausible explanations, remembered behavior, or
  pattern-based guesses as established facts.
- Before making a causal, behavioral, compatibility, or architectural claim,
  verify it against direct evidence covering the relevant path. Inspect the
  actual source, configuration, inputs, consumers, connections, and runtime
  assembly needed to support the claim.
- Distinguish verified facts, supported inferences, and unknowns explicitly.
  When required evidence is unavailable, state that the conclusion cannot yet
  be determined instead of filling the gap with a likely explanation.
- Do not infer an end-to-end result from an isolated helper, preset, schema,
  unit test, string-construction test, or passing test suite. Verify the actual
  integration and consumer behavior before generalizing beyond what was tested.
- Do not invent workflow topology, data flow, precedence, model behavior, or
  user intent. Inspect the relevant artifact or ask for the specific missing
  evidence when it cannot be discovered locally.
- Do not generalize a model or prompt protocol from a shared tokenizer, helper,
  socket type, or similarly named node. Verify the target model, node contract,
  template assembly, and consuming path. A node-specific prefix or label does
  not establish generic encoder behavior.
- When correcting an unsupported claim, identify exactly which parts were
  verified and which parts were assumed. Do not replace one unsupported
  explanation with another.
- Accept failure and request guidance or advice on the approach when continued
  attempts are unlikely to work and are being made only to force the task toward
  apparent completion; do not continue speculative trial-and-error to avoid
  acknowledging that the current approach has failed.

## Test selection

- Use `tests/run_tests.py` as the repository-owned selector.
- Use the installation's Python environment. Before running tests, identify the
  changed behavior and the uncertainty execution would resolve; choose the
  smallest useful verification. These rules govern routine test selection even
  when a skill suggests broader automatic gates.
- Comments, prose, labels, and tooltip wording normally need diff inspection
  only. For simple constants, defaults, forwarding, or conditions, trace the
  caller and consumer; use a syntax check only when useful. Static inspection
  is sufficient when it resolves the relevant question.
- For a behavioral bug, prefer an existing exact regression:
  `--test tests/test_example.py::test_behavior`. Repeat `--test` for several
  relevant cases. A Python file or `.mjs` file can also be selected explicitly.
- For shared helpers/interfaces, inspect affected callers and select tests for
  those consumers. Use an explicit `--group` only when narrower selections
  cannot reasonably cover the changed behavior; use `--final` deliberately for
  broad coverage, never as a routine completion or commit requirement.
- `--changed` and `--changed --dry-run` provide optional coverage suggestions.
  They are not mandatory gates. Multiple matching groups do not require running
  them all; editing a test file does not require running that entire file.
  README prose does not require registration or node execution tests.
- Always read existing docstrings and contract comments on functions before
  editing them. Record non-obvious invariants, edge cases, and bug-fix contracts
  in concise docstrings instead of persisting regression or mock tests in the
  repository beyond the active implementation or bug-fix task; discard temporary
  verification tests once the fix is confirmed unless the user explicitly asks
  to keep them.
- Do not add tests merely because a function changed. Avoid assertions that
  mirror constants, arithmetic, or obvious return structures without protecting
  a meaningful external contract. Reuse existing coverage; do not persist
  fix-specific unit or mock tests when a concise docstring protects the contract.
- Strictly limit test additions to protect the test-to-code ratio: add AT MOST ONE
  contract/integration test per new node verifying schema validity, tooltips,
  execution, and output contracts. Never create separate test functions for internal
  helpers, regex token variations, substring formatting, or arithmetic permutations.
- A test must address an identifiable failure mode or uncertainty. Passing
  mocked tests establishes only their assertions, not live Gemini API or
  model-generation behavior.
- Reuse completed results. Rerun only when relevant behavior, dependencies, or
  assertions changed, or a diagnosed failure requires another run. Unrelated
  edits in the same source file do not invalidate all prior results. A failing
  targeted test does not automatically justify a broader suite. Do not repeat
  successful selections merely to produce a final report; unresolved failures
  remain failures.
- Verification cost includes agent tokens, user money, and runtime. Prefer
  narrower evidence when testing would greatly exceed the edit's cost, unless
  a concrete risk requires broader coverage. Exercise judgment without routine
  permission questions.
- Keep `tests/test_groups.toml` as an advisory coverage catalog. Missing mappings
  are not a demand to create tests or run `--final`. Existing untracked test
  files may be selected explicitly without staging unrelated artifacts.
- Treat the user's stated task boundary as a hard workspace-flow constraint. Do
  not expand a targeted change or question into adjacent authentication modes,
  transports, model catalogs, dependencies, UI redesigns, or speculative audits
  unless their relevance to the requested workflow is first established or the
  user explicitly approves the expanded scope.
- Keep inspection proportional to the exact question: search for the concrete
  identifier, read only its containing boundary, and stop once the behavior is
  supported. Do not replace a direct answer with broad file reads,
  multi-subsystem analysis, or oversized diffs.
- Describe plans and reviews through the user-facing controls and behaviors they
  affect before implementation details. Explicitly identify which visible fields
  are used, ignored, conditional, renamed, or preserved in each mode.

## User-facing copy, node design, and registry hygiene

- Match the repository's established `SSL_*` node-ID, display-name, and
  parameter naming conventions; never copy external node or widget names
  verbatim if they clash with existing workflow naming.
- Write node descriptions, input/output `tooltip`s, `README.md`, and user-facing
  explanations in plain, practical, jargon-free language for workflow users.
  Explain what a node or control does to the workflow, when to connect optional
  inputs, what the default value provides, and the practical effect of changing
  or disabling a setting. Avoid raw internal implementation terms, tensor/shape
  notation, and unexplained math or API billing jargon in user-facing text.
- Provide explicit `tooltip`s on every user-facing input and output, and update
  `README.md` in the same change when adding, renaming, or updating a node or
  control.
- Derive inputs and outputs from first principles: single responsibility,
  purposeful naming, and zero deterministically derivable redundant parameters.
  Before creating a new node class, verify no existing node owns that
  socket/lifecycle boundary.
- For autogrow inputs (`IO.Autogrow.Input`), always normalize input keys across
  `kwargs` and input dictionaries by stripping dot prefixes (`k.split(".")[-1]`)
  so dynamic sockets passed by the ComfyUI frontend are never silently dropped.
- Never use `.eval(` anywhere in repository code or tests, and never import or
  invoke `subprocess`, `os.system`, or `os.popen` in runtime modules, as the
  Comfy Registry static scanner flags them.
