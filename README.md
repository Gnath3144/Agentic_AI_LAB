# Agentic AI Research Assistant

A command-line assistant that uses either the OpenAI API or Google Gemini to
decide when to call two local Python tools: a bounded calculator and a search
over the project's research dataset.

The research tool searches only `data/research_data.json`. It does not browse
the internet, and its results are labelled as local dataset findings.

## Architecture

- `config.py` loads and validates the selected provider's settings.
- `providers/base_provider.py` defines provider-neutral turns, tool calls,
  results, and errors.
- `providers/provider_factory.py` creates only the explicitly selected
  adapter; it never falls back to another provider.
- `providers/openai_provider.py` uses the official OpenAI Responses API.
- `providers/gemini_provider.py` uses the official Google Gen AI SDK
  Interactions API.
- `tools/registry.py` defines each tool schema and Python implementation once.
- `agent.py` validates tool requests and runs one shared multi-turn loop.
- `main.py` provides the CLI and a safe, non-network `--status` command.

Both adapters translate their provider-specific conversation formats into the
same internal `ProviderTurn`, `ToolCall`, and `ToolResult` types. The model
never executes Python. Only the explicit tool registry can dispatch local
functions.

## Requirements

- Python 3.10 or newer
- An API key for whichever provider you select

The dependencies include the OpenAI SDK and `google-genai`. The Gemini adapter
uses the Interactions API (`client.interactions.create()`), the current
recommended API in the [official Google Gen AI Python SDK documentation](https://googleapis.github.io/python-genai/).
The implementation was checked with `google-genai` 3.11.1. Model names below
are examples; availability depends on the provider account.

## Install on Windows

From the project directory, create and activate a virtual environment only if
one does not already exist:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the declared dependencies:

```powershell
python -m pip install -r requirements.txt
```

If `.env` does not exist, copy the example:

```powershell
Copy-Item .env.example .env
```

If `.env` already exists, keep it and add or update settings there; do not
overwrite it with the example. Configure the provider you intend to use:

```dotenv
# Select active provider: openai or gemini
AI_PROVIDER=openai

OPENAI_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_MODEL=gpt-4.1-mini
# Optional custom OpenAI-compatible endpoint
OPENAI_BASE_URL=

GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-3.5-flash-lite

AI_TIMEOUT=60
AI_MAX_RETRIES=3
AI_TEMPERATURE=0.2
AGENT_MAX_ITERATIONS=8
```

Replace the placeholder for the selected provider with a valid key. A missing
key for the unselected provider does not prevent startup. The example model
names may need to be changed to one available to your account. Do not commit
`.env` or paste real keys into chat, source code, logs, or tests.

### Select OpenAI

Set `AI_PROVIDER=openai`, configure `OPENAI_API_KEY`, and optionally set
`OPENAI_BASE_URL` when using a compatible gateway. The OpenAI adapter sends
tool results with their original Responses API `call_id` and continues with
`previous_response_id`.

### Select Gemini

Set `AI_PROVIDER=gemini` and configure `GEMINI_API_KEY`. The Gemini adapter
uses the Interactions API, returns function results using each original call
ID, and continues the interaction with `previous_interaction_id`.

The shared agent does not silently switch providers if the selected provider
fails.

## Run the assistant

```powershell
python main.py "Calculate 18% of 45000."
python main.py "Research the benefits and risks of Generative AI in education."
```

To print the five matching records from the local research dataset without
calling an AI provider:

```powershell
python research_demo.py
```

At startup, the CLI logs the active provider, selected model, the source of
`AI_PROVIDER`, and whether the selected key is configured. To see the same
information plus SDK availability without making an API request:

```powershell
python main.py --status
```

The status command never prints the key value. The agent reports an explicit
error if the selected provider's key is missing or its SDK is unavailable.

## Tests

Run the offline suite (mocked API responses; no credentials or API credits
required):

```powershell
python -m unittest discover -v
```

Optional live tests are separate and run only when explicitly enabled. They
use the keys and models configured in `.env`; set both provider keys if you
want both tests to run:

```powershell
$env:RUN_LIVE_PROVIDER_TESTS = "1"
python -m unittest discover -s integration_tests -v
Remove-Item Env:RUN_LIVE_PROVIDER_TESTS
```

Live tests make real API requests and may incur charges. A successful offline
test does not prove that a key is valid or that a model is available to the
account.

## How function calling works

1. The selected adapter sends the user's goal and schemas for `calculate` and
   `search_research`.
2. The shared agent checks each returned tool name and argument object against
   the allowlist and schema.
3. Only registered local Python functions execute.
4. The adapter returns each result using the provider's corresponding call
   identifier and conversation continuation format.
5. The shared loop continues until a final answer or the iteration/tool-call
   limit is reached.

The calculator uses a restricted arithmetic parser, not `eval`. The research
tool searches the bundled JSON records only; it is not live internet research.

## Add a tool

1. Implement a Python function under `tools/`.
2. Add its schema and implementation once in `tools/registry.py`.
3. Add focused validation and tests for its arguments and behavior.
4. The provider adapters convert the shared schema to their native tool
   formats; do not add provider-specific copies of the business logic.

This registry can later be exposed through an MCP server. MCP discovery and
direct OpenAI/Gemini function calling are separate integration paths; MCP is
not installed or implemented by this project.

## Troubleshooting

- **Wrong provider despite `.env`:** Process environment variables take
  precedence over `.env`. In PowerShell, remove an `AI_PROVIDER` override from
  the current terminal with
  `Remove-Item Env:AI_PROVIDER -ErrorAction SilentlyContinue`, then rerun
  `python main.py --status`. If it returns in new terminals, remove or update
  the persistent Windows `AI_PROVIDER` environment variable.
- **Missing selected key:** Set the key for the value of `AI_PROVIDER`.
- **Authentication error:** Confirm the selected key is current and belongs
  to the provider/project you intend to use.
- **Model unavailable:** Change the configured model to one enabled for the
  account.
- **Rate limit or quota error:** Check provider account limits and retry
  later.
- **Timeout or connection error:** Check network access and the configured
  `AI_TIMEOUT`.
- **No research results:** Use terms present in `data/research_data.json` or
  add verified local findings to that file.
