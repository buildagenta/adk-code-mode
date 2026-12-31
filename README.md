# ADK Code Mode

A [Code Mode](https://blog.cloudflare.com/code-mode/) sandboxed code-execution tool for [Agent Development Kit (ADK)](https://github.com/google/adk-python).

`ExecuteCodeTool` lets ADK agents write Python code to call tools and read and write files.
Code runs inside a sandboxed container, and tools (and their credentials) are executed on the host.
The base image comes with the stdlib and can be extended with any Python package you want.
The sandboxed container can list, load, and save ADK Artifacts, and files it creates are returned as artifacts.

Inspired by Cloudflare's [Code Mode](https://blog.cloudflare.com/code-mode/) and Anthropic's [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp).

## ✨ Features

- **Call ADK tools from sandbox code** — imports against the `tools` package proxy back to the host and run through ADK's `before_tool` / `after_tool` / `on_error` callbacks and the plugin manager exactly as direct tool calls would.
- **Failed tool calls raise** — a REST tool whose API answers with an HTTP error raises `HTTPStatusError` (with `status_code` and `body`), and any other failure, including an MCP tool that reports one, raises `ToolError`. ADK returns these as values for a model to read, but sandbox code reads return values, so it would otherwise carry on as if the call had worked.
- **Bake any Python package into the image** — extend the published base image with anything the model's code needs to `import`, no runtime `pip install` required. The sandbox reports what it has installed, so the model is told about it automatically.
- **Cross-turn persistence via ADK Artifacts** — files the code creates or changes are saved as artifacts automatically, and `save_artifact` / `load_artifact` / `list_artifacts` are auto-injected and route through your configured `ArtifactService`.
- **Tool results saved as artifacts** — on by default; every tool's result is persisted as a `code_mode.tool_result` artifact (with optional model-supplied name/description) so hosts can forward outputs and later turns can reload them. The code always gets the full result. Opt out with `save_tool_results_as_artifacts=False`.
- **Approvals** — when a block uses a tool that needs confirmation (ADK's `require_confirmation`, or any `check_require_confirmation` that returns `True`), none of its calls run until the person answers. It asks once, then either runs as they approved it or not at all. See [Approvals](#approvals).
- **Bounded stdout/stderr** — overflow lands in a session artifact instead of poisoning the prompt.
- **Production-ready remote sandbox** — `RemoteBackend` connects to an isolated per-turn container over WebSocket, reused across the turn's `execute_code` calls. Deploy on any cloud platform (Cloud Run, Fargate, ACI, Kubernetes, Fly.io, etc.).
- **Local development** — `UnsafeLocalDockerBackend` runs the sandbox against your local Docker daemon for fast iteration. **Not for production** — see [Safety](#-safety).

|                                     | BuiltIn | AgentEngineSandbox              | VertexAi                        | Container | Gke | CodeMode                 |
| ----------------------------------- | ------- | -------------------------------- | -------------------------------- | --------- | --- | ------------------------ |
| Call ADK tools from code            | no      | no                                | no                                | no        | no  | yes (with limitations)   |
| Extra Python packages               | no      | no (more than stdlib but fixed)  | no (more than stdlib but fixed)  | yes       | yes | yes                      |
| Variables are stateful              | no      | yes                               | yes                               | no        | no  | yes (within a turn)      |
| Input files                         | no      | yes                               | yes                               | no        | no  | no (use Artifacts)       |
| Output files                        | no      | yes                               | yes                               | no        | no  | yes (as Artifacts)       |
| Storage                             | no      | yes (via variables)               | yes (via variables)               | no        | no  | yes (via ADK Artifacts)  |
| Local development version available | no      | no                                | no                                | yes       | yes | yes                      |
| Bounded stdout/stderr               | no      | no                                | no                                | no        | no  | yes (`max_output_chars`) |

## 📦 Install

```bash
pip install adk-code-mode
```

Or with uv:

```bash
uv add adk-code-mode
```

For local development with `UnsafeLocalDockerBackend`, install the `docker` extra:

```bash
pip install adk-code-mode[docker]
```

Requires Python 3.11+ and ADK 2. Local development requires [Docker](https://docs.docker.com/get-docker/); remote deployment only needs network access to the sandbox URL.

## 🚀 Usage

Build an `ExecuteCodeTool`, give it the tools the sandboxed code may call, and attach it to your agent. Wire `release_invocation` into `after_agent_callback` to release the turn's sandbox container when the turn ends. ADK skips that callback when an invocation stops early (it raises, is cancelled, or its event stream is closed before it finishes), so also `await tool.close()` once nothing is using the tool, e.g. when tearing down a request-scoped agent. An idle reaper (`session_idle_timeout_seconds`, default `600`) is a backstop while the tool is alive.

### Production (remote sandbox)

```python
from google.adk.agents import LlmAgent
from google.adk.features import FeatureName, override_feature_enabled
from adk_code_mode import ExecuteCodeTool, RemoteBackend

# Required for docstrings to show full tool schemas
override_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True)

tool = ExecuteCodeTool(
    tools=[my_fn_tool, McpToolset(...), OpenAPIToolset(...)],
    backend=RemoteBackend(
        url="https://sandbox-xyz.run.app",
        token="your-secret-token",
    ),
)

async def _release_sandbox(callback_context):
    await tool.release_invocation(callback_context.invocation_id)

root_agent = LlmAgent(
    name="assistant",
    model="gemini-3.5-flash",
    instruction="You are a helpful assistant.",
    tools=[tool],
    after_agent_callback=[_release_sandbox],
)
```

### Local development only

> **`UnsafeLocalDockerBackend` is not safe for production or multi-tenant use.** See [Safety](#-safety).

```python
from google.adk.features import FeatureName, override_feature_enabled
from adk_code_mode import ExecuteCodeTool, UnsafeLocalDockerBackend

# Required for docstrings to show full tool schemas
override_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True)

tool = ExecuteCodeTool(
    tools=[my_fn_tool, McpToolset(...), OpenAPIToolset(...)],
    backend=UnsafeLocalDockerBackend(image="ghcr.io/buildagenta/adk-code-mode:latest"),
)
```

Inside the sandbox, the model writes code like:

```python
from tools.slack import send_message
print(send_message(channel="C123", text="hi"))
```

## 🌐 Remote Deployment

**Every turn runs in its own container**, which the platform destroys when the turn ends — no cross-turn or cross-tenant state. The sandbox runs as a WebSocket server (set `ADK_CODE_MODE_CONTROL_HTTP=1`) and accepts exactly one connection, so you **must** configure your platform for one container per turn (`--concurrency 1` on Cloud Run, or equivalent).

### Deploy to Cloud Run

```bash
# Push the sandbox image to Artifact Registry
gcloud auth configure-docker <region>-docker.pkg.dev
docker pull --platform linux/amd64 ghcr.io/buildagenta/adk-code-mode:latest
docker tag  ghcr.io/buildagenta/adk-code-mode:latest \
    <region>-docker.pkg.dev/<project>/<repository>/adk-code-mode-sandbox:latest
docker push <region>-docker.pkg.dev/<project>/<repository>/adk-code-mode-sandbox:latest

# Create a VPC connector with no egress routes (blocks outbound network from sandbox)
gcloud compute networks create adk-sandbox-vpc --subnet-mode=custom
gcloud compute networks subnets create adk-sandbox-subnet \
    --network=adk-sandbox-vpc \
    --region=<region> \
    --range=10.8.0.0/28
gcloud compute firewall-rules create adk-sandbox-deny-all-egress \
    --network=adk-sandbox-vpc \
    --direction=EGRESS \
    --action=DENY \
    --rules=all \
    --priority=1000
gcloud compute networks vpc-access connectors create adk-sandbox-connector \
    --region=<region> \
    --subnet=adk-sandbox-subnet

# Deploy — note --concurrency 1, --vpc-egress=all-traffic, and the /health startup probe
gcloud run deploy adk-code-mode-sandbox \
    --image <region>-docker.pkg.dev/<project>/<repository>/adk-code-mode-sandbox:latest \
    --region <region> \
    --port 8080 \
    --cpu 1 \
    --memory 1Gi \
    --concurrency 1 \
    --timeout 3600 \
    --max-instances 120 \
    --allow-unauthenticated \
    --vpc-connector=adk-sandbox-connector \
    --vpc-egress=all-traffic \
    --set-env-vars "ADK_CODE_MODE_CONTROL_HTTP=1" \
    --set-secrets "ADK_CODE_MODE_AUTH_TOKEN=<your-secret-name>:latest" \
    --startup-probe "httpGet.path=/health,httpGet.port=8080,timeoutSeconds=3,periodSeconds=3,failureThreshold=80"
```

> These flags are **recommendations to tune per deployment**, not hard requirements. `--timeout 3600` (Cloud Run's max) is the per-turn ceiling since the container holds the WebSocket for the whole turn; `--max-instances` should cover your peak concurrent *turns* (`120` covers a 10–100 target — verify your region's Cloud Run vCPU quota). The `/health` startup probe avoids cold-start `HTTP 503`s — Cloud Run's default TCP probe opens a raw socket the WebSocket server rejects.

Then in your agent:

```python
RemoteBackend(
    url="https://adk-code-mode-sandbox-xxxxx.run.app",
    token="<your-secret>",
)
```

> **`--concurrency 1` is critical for security.** It pins one turn to one container. Without this flag, Cloud Run may route multiple turns to the same container. The sandbox rejects the second connection, but the misconfiguration itself is a risk.

> **`--vpc-egress=all-traffic` with a deny-all VPC is critical for security.** Without it, user code can make arbitrary outbound requests — including hitting the GCP metadata endpoint (`169.254.169.254`) to steal the service account token, exfiltrating data, or scanning your VPC. The sandbox only needs to _accept_ inbound connections; it never needs outbound access.

### Deploy on other platforms

The same pattern works on any platform that runs Docker containers as HTTP services (AWS Fargate/ECS, Azure Container Instances, Kubernetes, Fly.io, etc.):

1. **One container per turn.** Each container handles exactly one turn (one or more `execute_code` calls) and exits.
2. **Block all outbound network access.** Without egress restrictions, user code can exfiltrate data, access cloud metadata endpoints, or scan internal networks.
3. **Keep `/workspace` and `/tools` writable.** The sandbox stages the working directory and materialises the `tools` package into `/tools` at connect time. If you set a read-only root filesystem (e.g., `readOnlyRootFilesystem: true` in Kubernetes), mount both as writable volumes (e.g., an `emptyDir`).
4. **Authenticate connections.** Set `ADK_CODE_MODE_AUTH_TOKEN` and layer platform-level auth (IAM, NetworkPolicy, security groups) on top.

Required env vars:

| Env var                              | Required | Default | Purpose                          |
| ------------------------------------ | -------- | ------- | -------------------------------- |
| `ADK_CODE_MODE_CONTROL_HTTP`         | yes      | —       | Set to `1` to run the sandbox as a WebSocket server (required for remote) |
| `ADK_CODE_MODE_AUTH_TOKEN`           | yes      | —       | Bearer token for WebSocket auth  |
| `PORT`                               | no       | `8080`  | Listen port                      |
| `ADK_CODE_MODE_MAX_UPLOAD_TOOLS`     | no       | 100 MiB | Max tools tar archive size       |
| `ADK_CODE_MODE_MAX_UPLOAD_WORKSPACE` | no       | 100 MiB | Max workspace tar archive size   |

Connection tuning, retry, and the same upload limits (plus a download limit) are configurable on `RemoteBackend`:

```python
RemoteBackend(
    url="...",
    token="...",
    connect_timeout=10.0,             # seconds to wait for the WS handshake (default)
    start_attempts=3,                 # connect attempts before giving up (default)
    start_retry_delay_seconds=1.0,    # linear backoff base: delay * attempt (default)
    start_retry_jitter_seconds=0.25,  # uniform jitter added per retry (default)
    max_upload_tools_bytes=100 * 1024 * 1024,       # 100 MiB (default)
    max_upload_workspace_bytes=100 * 1024 * 1024,    # 100 MiB (default)
    max_download_workspace_bytes=100 * 1024 * 1024,  # 100 MiB (default)
)
```

## 🗂️ Storage

Code Mode exposes two file surfaces:

- **The working directory** — the turn's workspace. It persists across the turn's `execute_code` calls and resets between turns. Files created or changed by a call are collected afterward and saved as session artifacts automatically, returned to the model as a list of filenames (reloadable via `load_artifact`) — nothing is re-hydrated into the working directory on the next turn unless the model explicitly loads it back with `load_artifact`.

- **ADK Artifacts** — persistent cross-turn storage. `ExecuteCodeTool` injects three tools into the sandbox:

```python
import json
from tools import save_artifact, load_artifact, list_artifacts

save_artifact(
    filename="report.json",
    content=json.dumps({"status": "ready"}),
    mime_type="application/json",
)
print(list_artifacts())
report = load_artifact(filename="report.json")  # {"status": "ready"}, already parsed
```

Pass `include_artifact_tools=False` to opt out. To react when the model saves an artifact, pass `on_artifacts_saved`:

```python
async def on_saved(invocation_context, delta):
    # delta is {filename: version} for everything the sandbox-side save_artifact
    # calls (or wrapped tool results) saved this turn.
    ...

ExecuteCodeTool(tools=..., backend=..., on_artifacts_saved=on_saved)
```

To record the tool calls the code makes, pass `on_tool_call`. It hears each call once it has its result, including calls to unknown tools, timeouts and failures:

```python
async def on_call(invocation_context, call):
    # call.execution_id is the execute_code call's id, call.path the tool's dotted
    # path (e.g. "slack.send_message"), plus call.ok, call.duration_seconds and
    # call.args. call.response is what the tool sent back: a success's result, an
    # HTTP error's body or an MCP tool's failed CallToolResult. A failure also has
    # call.error_type and call.error_message, and an HTTP error call.status_code.
    ...

ExecuteCodeTool(tools=..., backend=..., on_tool_call=on_call)
```

### Tool results as artifacts

By default (`save_tool_results_as_artifacts=True`) every non-artifact tool is wrapped so its return value is saved as a session artifact tagged `code_mode.tool_result = "true"`. This lets a host forward tool outputs to the user (read the marker in `on_artifacts_saved`) and lets a later turn reload a result with `load_artifact`. The code always gets the full result.

Naming is transparent: the filename is derived from the tool name and call id. Each wrapped tool also gains two **optional** parameters — `artifact_name` and `artifact_description` — that the model may pass to name/describe the saved artifact; both land in the artifact's `custom_metadata` (`code_mode.artifact_name` / `code_mode.artifact_description`) alongside the marker. Set `save_tool_results_as_artifacts=False` to return tool results inline without persisting them.

```python
ExecuteCodeTool(tools=..., backend=..., save_tool_results_as_artifacts=True)
```

## 🐳 Sandbox Image

The published base image (`ghcr.io/buildagenta/adk-code-mode`) works as-is for tools whose execution is fully host-side. To bake in extra Python packages:

```dockerfile
FROM ghcr.io/buildagenta/adk-code-mode:latest
RUN pip install --no-cache-dir pandas==2.2.*
```

The same image works for both `RemoteBackend` and `UnsafeLocalDockerBackend`. To build directly from this repo, run `make docker-image`.

Whatever you install is advertised to the model automatically — no host-side configuration. The sandbox reports its Python version and maps each top-level import name to the installed distribution and version that provides it; they appear in the `<code-mode>` block as `<python-version>` and `<installed-packages>`. Because the report only arrives once a container has booted, the first model call of a host process doesn't carry them yet; from then on the values are cached per sandbox image for the life of the process.

## ⚙️ Configuration

All settings are `ExecuteCodeTool` constructor arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `append_code_mode_metadata_to_system_instruction` | `True` | Appends the `<code-mode>` block — Python version, installed packages, and the function catalog — to the system instruction on every model turn. Set `False` for a bare system instruction; the tool description then points the model at `/tools/` instead, and the Python version and package list are not surfaced at all. |
| `max_code_mode_metadata_chars` | `50_000` | Budget for the whole rendered `<code-mode>` block, tags included. Oversized blocks degrade in tiers rather than disappearing — see [What the model sees](#what-the-model-sees). |
| `max_output_chars` | `50_000` | Caps stdout/stderr handed back to the model. Overflow is saved as a session artifact at `code_mode/stdout/<call-id>.txt` and the model sees a head-and-tail view pointing to it. |
| `max_code_chars` | `1_000_000` | Rejects oversized code payloads before starting a container. |
| `timeout_seconds` | `60` | Caps overall execution time of one `execute_code` call, and with it every tool the block calls. A block past the cap is stopped with its output so far, keeping the turn's variables and working directory. If it won't stop within a few seconds or leaves a worker thread or child process running, its sandbox is restarted and its output and state are lost. The model is told the cap. `None` lifts it, leaving the platform request timeout (e.g. Cloud Run `--timeout`) as the only bound. |
| `per_tool_timeout_seconds` | `None` | Caps each individual tool call made from within the sandbox. |
| `session_idle_timeout_seconds` | `600` | Idle reaper: closes a turn's container once it goes untouched this long. Backstop for turns that never call `release_invocation` or `close`. Stops once the tool is garbage-collected. |

The model can read spilled stdout back from the overflow artifact:

```python
from tools import load_artifact
spilled = load_artifact(filename="code_mode/stdout/<call-id>.txt")
print(spilled[-2000:])
```

### Turn-scoped sessions

A sandbox container is held open for one **turn** (one ADK invocation) and reused across that turn's `execute_code` calls, so cold start is paid at most once per turn. Python globals **and** the working directory persist across a turn's calls and reset between turns — use ADK Artifacts for cross-turn persistence. The container is released when the turn ends (via `await tool.release_invocation(...)` or `await tool.close()`, wired in [Usage](#-usage)) and destroyed by the platform, so no state survives into another turn or tenant.

### Approvals

A tool needs approval when it needs confirmation, even if it only reads: `FunctionTool(..., require_confirmation=True)`, an `McpToolset` with `require_confirmation`, or any tool whose `check_require_confirmation` returns `True`. A block runs as the person approved it, or none of its calls run.

Before a block runs, code mode finds the tools its code uses. If none needs approval, the block runs normally: calls run straight away, and code can use their results. Otherwise:

1. **First pass.** The block runs with every call held, even reads, so nothing runs before the person answers and no read returns a value from before a change. Each call returns a placeholder. Code can print a placeholder, or a key or attribute of one, but passing one to another call, checking its value or type (`is None`, `isinstance`, `match`), comparing its text, or using one in a condition or loop fails the block, and the error tells the model to split it. A block that fails or times out doesn't ask.
2. **One approval per block.** The block asks once, through ADK's `request_confirmation`. The confirmation's `hint` lists each call that needs approval, and its `payload` is `{"writes": [{"tool": "issues.create", "args": {...}}]}` for clients that render their own approval. Pass `build_approval_request` to build both yourself, e.g. to describe each call in words. The run pauses there, and everything the run's blocks did is saved in session state, including what their calls returned, so don't send that state to a client or accept it from one.
3. **Approve.** ADK runs `execute_code` again with the person's answer. A fresh sandbox replays the run's earlier blocks with every call answered from the log, to rebuild the code's variables. The block then runs again for real. Each call runs when the code reaches it, through the usual callbacks with `tool_context.tool_confirmation` set, if it matches one the first pass recorded. The block stops making calls at the first failure, or the first call that doesn't match, so a call the person didn't see never runs. `timeout_seconds` covers its calls, as in any block.
4. **Reject.** None of the block's calls run, and the model is told which ones the person rejected. The variables from earlier blocks stay.

When a call didn't run or failed, or the code did, the result lists each of the block's calls and what happened to it.

`check_require_confirmation` is first called without arguments, to decide whether to hold the block. If your check depends on them, return `True` or raise when they're missing. When none of the calls the block made needs approval, they run without asking.

A call that uses a random ID or the time has to match too, so when any tool can need approval, each block gets the same random values and times whenever it runs. The clock (`time.time`, `datetime.now`) runs as normal the first time, and the first 10,000 times the block reads are saved with it. When it runs again, it reads those in the same order, then the real clock. So once approved, those times are from before the person answered: use `time.monotonic`, which always runs as normal, to measure how long a call takes. Threads can read random values and times in another order, and a call that uses one then doesn't match.

Code can still hide a tool, e.g. behind `getattr`. That call is held when the code reaches it, and so is every call after it, but the ones before it have run. It can also hide a decision, e.g. `f"{found}".startswith("[")`. If the first pass took another path because of it, the block stops before the first call that wasn't recorded, but the ones before it have run.

Before-tool callbacks run for a call in the first pass as well as when it runs, as they do in ADK's own confirmation flow, so a callback can refuse a call before the person is asked.

## 🏗️ Architecture

**Host wheel (`adk-code-mode`).** Lives in the same process as your `LlmAgent`. `ExecuteCodeTool.process_llm_request` resolves tools and, when `append_code_mode_metadata_to_system_instruction` is enabled, renders the `<code-mode>` block and appends it to the system instruction. At execution time (`run_async`), it generates a `tools/` Python package of thin stubs, stages the working directory, and opens (or reuses) the turn's sandbox connection — the container spans the whole turn.

**Sandbox wheel (`adk-code-mode-sandbox`).** Pre-installed in the container image. When model code calls a stub, it sends a JSON-Lines frame over the control connection; the host runs the real tool (with callbacks and plugins) and sends the result back.

The only things crossing the boundary are: code, tool call arguments, tool return values, and log frames.

| Backend                    | Transport              | Multi-tenant safe? | When to use                     |
| -------------------------- | ---------------------- | ------------------- | -------------------------------- |
| `RemoteBackend`            | WebSocket over HTTPS   | **Yes**            | Production — any cloud platform |
| `UnsafeLocalDockerBackend` | TCP over Docker bridge | No                  | Local development only          |

### What the model sees

Two surfaces, deliberately kept apart. The **tool description** is the invariant contract of calling `execute_code` — the same for every deployment, and the model's only map when the `<code-mode>` block is disabled. `execute_code` has a single `code: string` parameter and this description:

~~~
Execute Python code in a sandboxed container. Custom tools are Python functions to
import from the `tools` package (e.g. `from tools.slack import send_message`). See
the `<code-mode>` section of the system instruction for the Python version,
preinstalled packages, and available functions. Print function calls, variables,
etc. to see output, only stdout/stderr are returned. Variables and files persist
across calls within the same turn and reset on the next turn. Every file the code
writes in the working directory, and every tool's result, is saved as an artifact;
use `load_artifact` (imported the same way) to read one in a later turn. Tool calls
that call APIs raise HTTP errors as `HTTPStatusError` (with `status_code` and
`body`); other failures raise `ToolError`. Import both from `tools`. Some tools need
the person's approval: usually ones that change something, but sometimes reads too.
When a block uses one, none of its calls run until the person answers, so code can
print a call's result, but passing it to another call, checking its value or type,
or using it in a condition or loop fails the block. Get what you need in one block,
then make the calls that need approval in the next. The person approves or rejects
the whole block: it runs as they approved it, or none of its calls run. Don't base a
decision on a result's text, e.g. `f"{result}".startswith("[")`: the code can then
make a call the person didn't see, and the block stops there, after the calls before
it have run. The output lists what ran, so don't run those calls again. Once
approved, `time.time()` and `datetime.now()` give the times from before the person
answered, so time your code with `time.monotonic()`. In any other block, calls run
straight away and can use each other's results. Each call can run for up to 60s.
~~~

With `append_code_mode_metadata_to_system_instruction` disabled that middle sentence is replaced by the discovery text the pointer tier uses (see [Fitting the budget](#fitting-the-budget)), so the description never points at a section that wasn't appended. With `save_tool_results_as_artifacts=False` the description drops "and every tool's result", and with `include_artifact_tools=False` it drops the `load_artifact` clause. The last sentence follows `timeout_seconds` and is left out when it's `None`.

The **`<code-mode>` block** is the per-deployment inventory of the sandbox, appended to the system instruction on every model turn:

~~~
…your instruction…

<code-mode>
  <how-to-use>
This section describes the sandbox that `execute_code` runs in: the Python version available, the third-party packages preinstalled in it, and the functions you can import from the `tools` package.
  </how-to-use>
  <python-version>3.13.2</python-version>
  <installed-packages>
pandas: pandas 2.3.3
yaml: PyYAML 6.0.2
  </installed-packages>
  <tools-package>
# tools.slack

from tools.slack import list_channels, send_message

class ListChannelsResponse(TypedDict):
    channels: list[ChannelsItem]
    next_cursor: NotRequired[str]

class ChannelsItem(TypedDict):
    id: str
    name: str

def list_channels() -> ListChannelsResponse:
    """List Slack channels."""
    ...

def send_message(*, channel: str, text: str, thread_ts: str | None = ...) -> Any:
    """Send a message to a Slack channel."""
    ...

# tools

from tools import save_artifact, load_artifact, list_artifacts
…
  </tools-package>
</code-mode>
~~~

Return types come from each tool's `response_json_schema`, or an MCP tool's `outputSchema`; a tool without one returns `Any`. Objects become `TypedDict` classes named after their `$defs` key or `title`, else the property holding them. Identical shapes share one class across a module, defined once at the top of its catalog section; a name clash with another module's class falls back to the tool's or parent's name; each stub file carries the classes its tool uses. An MCP tool's `outputSchema` describes the `structuredContent` field in its result. A tool with exactly one required parameter takes it positionally (`load_artifact("report.csv", version=2)`); every other parameter is keyword-only.

Tags are indented; their content is not. The `<tools-package>` body is Python source, where leading whitespace is meaningful. Each installed-package line is `<import name>: <distribution> <version>`; namespace imports supplied by multiple distributions list every provider in deterministic order. Import names and providers are sorted so the block stays byte-stable for prompt caching. `<python-version>` and `<installed-packages>` are omitted entirely — rather than rendered blank — when the sandbox hasn't reported yet or the image has no extra packages, since an empty tag reads as "none exist".

With `save_tool_results_as_artifacts` enabled (the default), each non-artifact tool above — e.g. `list_channels` and `send_message` — also carries two optional `artifact_name: str | None = ...` / `artifact_description: str | None = ...` parameters for naming its saved result.

#### Fitting the budget

A block over `max_code_mode_metadata_chars` degrades in tiers instead of vanishing. The Python version and package list survive every tier — they're small, and the model cannot discover them any other way.

1. **Full** — as above.
2. **Names only** — types, signatures and docstrings dropped, import lines kept. `<how-to-use>` gains:

   > Before calling a function you haven't used, print its stub to see its signature, docstring and the fields of its return type: `/tools/<module>/<fn>.py`, or `/tools/<fn>.py` for a function imported from `tools`. Print every stub you need in one `execute_code` call.


   ~~~
     <tools-package>
   # tools.slack

   from tools.slack import list_channels, send_message
     </tools-package>
   ~~~

3. **Pointer** — the catalog is replaced by a note, and this tier is emitted no matter how small the budget. `<how-to-use>` gains the same text, prefixed with "List `/tools/` and its module directories to find the functions available.":

   ~~~
     <tools-package>
   The full catalog is too large to include here.
     </tools-package>
   ~~~

At the last tier the model navigates the sandbox from Python instead:

```python
import pathlib
print(sorted(pathlib.Path("/tools").rglob("*.py")))
print(open("/tools/slack/send_message.py").read())  # types, signature + docstring
print(open("/tools/slack/list_channels.py").read())
```

Text and JSON-like MIME types travel as plain strings in artifact tools; binary content is base64-encoded. `load_artifact` returns the content itself: the parsed value for JSON, a `str` for other text, and `{"mime_type": str, "bytes": str}` (base64) for binary.

## 🛡️ Safety

### `RemoteBackend` (production)

`RemoteBackend` is designed for multi-tenant production use where untrusted users submit arbitrary Python code:

- **One container per turn (one tenant, one invocation).** Within a turn the process/filesystem are reused across that turn's `execute_code` calls; the container is destroyed at turn end, with **no cross-turn or cross-tenant sharing**.
- **Environment sanitization.** All env vars are stripped except a safe allowlist (`PATH`, `HOME`, `USER`, locale vars, Python config) before user code runs.
- **Credentials never enter the sandbox.** API keys, OAuth tokens, and connection strings stay in the host process. The container only receives tool results.
- **Bearer token authentication.** WebSocket connections without a valid token are rejected. Always set `ADK_CODE_MODE_AUTH_TOKEN` and layer platform-level auth on top.
- **Hardened tar extraction.** Path traversal (`../`), symlinks, hardlinks, and absolute paths are rejected.
- **Non-root user.** The sandbox runs as `sandbox`, not root.
- **Tool dispatch runs ADK's guard callbacks.** `before_tool`, `after_tool`, `on_error`, and the plugin manager all fire normally.
- **Bounded inputs and outputs.** See [Configuration](#-configuration) for `max_code_chars`, `max_output_chars`, `timeout_seconds`, `per_tool_timeout_seconds`, and upload/download size limits.

### `UnsafeLocalDockerBackend` (development only)

> **Do not use in production or for multi-tenant workloads.**

Named "Unsafe" intentionally: it binds a TCP listener on `0.0.0.0`, communicates over unencrypted TCP, and relies on the local Docker daemon. It does still sanitize env vars, run as non-root, drop all Linux capabilities (`cap_drop=["ALL"]`), and mount the root filesystem read-only — but it is not a security boundary for untrusted users.

### What this does NOT protect against

- **Network egress (if you skip egress restrictions).** The sandbox does NOT block outbound network by itself — configure this at the platform level. Without it, user code can exfiltrate data, access cloud metadata endpoints (`169.254.169.254`), or scan internal networks. See [Remote Deployment](#-remote-deployment).
- **Container runtime escapes.** Keep your container runtime patched.
- **Exfiltration through legitimate tool calls.** If your tool surface includes `send_email`, a prompt-injected payload could use it. Keep your tool surface least-privilege.
- **Denial of service within resource limits.** User code can consume its full CPU/memory allocation. Set platform-level limits.

## ⚠️ Limitations

- **No credential-requesting tools.** Tools that need ADK to request credentials, UI widgets, agent transfer, escalation, or that yield without an immediate response are rejected with a structured error. So is a tool that calls `request_confirmation` itself while it runs: mark it with `require_confirmation` instead, so the dry run can hold it.
- **State is turn-scoped.** Variables and the working directory persist across `execute_code` calls **within** a turn, but reset between turns. Files the code writes and tool results are saved as artifacts; use `load_artifact` to read them in a later turn.
- **No runtime package installation.** The sandbox ships with the Python Standard Library and the runtime's own dependencies only. Extra packages must be baked into the image at build time.

## 🛠️ Development

```bash
make install       # uv sync --group dev
make ci            # ruff + mypy + pytest
```

Docker integration tests are opt-in:

```bash
uv run pytest -m docker
```

## 📄 License

`adk-code-mode` is distributed under the terms of the [Apache-2.0](https://spdx.org/licenses/Apache-2.0.html) license.

## 🤝 Join the Agenta Community

Agenta is a site to find and share AI agents and open-source community. Join to share your A2A agents, ask questions, stay up-to-date with the latest A2A news, be the first to hear about open-source releases, tutorials, and more!

- 🌍 Site: [Agenta](https://buildagenta.com)
- 🤖 Discord: [Join the Discord](https://discord.gg/674NGXpAjU)
