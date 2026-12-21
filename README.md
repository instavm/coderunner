<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/instavm/coderunner?color=yellow&style=flat&label=stars)](https://github.com/instavm/coderunner/stargazers)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg?style=flat)](LICENSE)

</div>

# CodeRunner: a private AI assistant with its own sandboxed computer

CodeRunner runs on your own computer. It picks a local model that suits your machine, does tasks on its own Linux computer in a VM that you can watch and take over, and searches the files you share with it.

The sandbox also serves your own agents: Claude Code, Codex and others can run code in it over MCP.

Models run on your machine. What leaves it is what the assistant looks up on the web for a task. A remote model or a chat channel gets data only after you turn it on.

![CodeRunner opening NHK World Japan, reading its top three stories and answering with a summary and link for each (4x speed)](docs/images/demo-nhk-world.gif)

<sub>A real task at 4x speed: the assistant opens NHK World Japan in its own browser, reads the top three stories and answers with a line and a link for each.</sub>

### More tasks

Each clip is one real run, sped up, with long waits shortened.

**Research to a PDF.** The assistant reads the National Park Service pages and Wikipedia for the five most visited US national parks, then writes a one-page report with a table and a numbered source list (5 minutes, shown at about 6x).

![The assistant reading park pages and writing a PDF report with a table and sources](docs/images/demo-research-pdf.gif)

**A web app in the sandbox.** It writes a small weather page for five Japanese cities from the Open-Meteo API, serves it in the VM and opens it in its browser to check it (2.5 minutes, shown at 4x).

![The assistant building a weather web app in the sandbox and opening it in its browser](docs/images/demo-coding-webapp.gif)

**A spreadsheet, analysed and charted.** Given a year of café sales as a CSV, it finds the fastest-growing product and the best and worst months, and draws a chart. Running code on your file's data asks for your approval first (2 minutes, shown at 3x).

![The assistant analysing an attached CSV and answering with a revenue chart](docs/images/demo-data-chart.gif)

## Quick start

### The assistant (macOS 26 on Apple silicon, or Linux with Docker)

```bash
git clone https://github.com/instavm/coderunner.git && cd coderunner
./install.sh            # add --build to build the sandbox image locally
```

The installer sets up the sandbox VM and the `coderunner` command, then opens the app. The app shows the model it chose for this machine and what it will download. Choose **Download and set up**.

- The installer asks for your admin password once, to install Apple's container tool.
- You do not need a model runtime. Setup fetches its own `llama.cpp`: on a Mac with a Core ML embedding model, on Linux the build for your NVIDIA card (CUDA with driver 570 or later, Vulkan with an older one). To use Ollama instead, pass `--runtime ollama`.
- `coderunner app` opens the app again later.
- To set up in the terminal instead, pass `--terminal-setup` (the default over SSH and on Linux without a display) or run `coderunner setup`.
- If `coderunner` is not found, add `~/.local/bin` to your PATH.

### File search only (for Claude Code, Codex or Claude Desktop)

```bash
git clone https://github.com/instavm/coderunner.git && cd coderunner
./install.sh --search                       # embedding model and index only (about 1.5 GB)
coderunner files add ~/Documents            # share a folder
coderunner files sources add mail           # optional: mail, messages, notes, calendar
claude mcp add coderunner-search -- coderunner mcp --tools search
```

This works on Apple silicon with macOS 15 or later, where embeddings run on the Neural Engine, and on Linux and Intel Macs, where they run on `llama.cpp` on the processor. For Codex: `codex mcp add coderunner-search -- coderunner mcp --tools search`. From the terminal: `coderunner find "apartment lease notice period"`.

The sandbox on its own is on the [`v1` branch](https://github.com/instavm/coderunner/tree/v1).

## What it does

**Tasks.** You ask in the app. The assistant plans, browses and runs code on its own computer, a Linux VM with a desktop and Chrome. The app shows that screen live and you can take control at any point. You can attach files, dictate, and schedule a task to repeat.

![The CodeRunner app: a research task on the left, the assistant's screen on the right](docs/images/workspace-overview.png)

**A model chosen for your hardware.** Setup reads the chip and memory, picks a model that fits, downloads it, and checks tool calls and vision before using it. Settings → Models & Mac shows what was chosen and can time it on your machine (`coderunner models bench` does the same). You can instead use your own OpenAI-compatible model server, or Claude with your own Anthropic key (`coderunner claude on`). The app says it is not private while Claude is on.

![Models and benchmarks in Settings](docs/images/benchmarks-and-mac.png)

**Approvals.** Reading pages and filling in searches need no approval. Anything that pays, books, sends, posts, deletes or changes settings asks you first. The assistant does not type passwords, 2FA codes or CAPTCHAs: it hands the screen to you. Text from web pages, mail and the sandbox is treated as untrusted, and after reading it a sensitive action needs a fresh approval.

**Browsing.** The assistant browses in Chrome inside the VM. If a site blocks the VM, it asks once to continue in its own browser on the Mac, which is separate from your browser. You can import your cookies for a single site.

![Browser settings: the VM's browser and CodeRunner's own Mac browser](docs/images/settings-browser.png)

**File search.** The folders and Mac apps you choose are indexed on your machine: documents, PDFs, notes, code, spreadsheets, screenshots (read on device), photos, video and audio. Search them from the app's search box (⌘K), from the terminal, or let the assistant use them in a task.

### Use Inkling with a local visual browser operator

Select your Inkling model server as the assistant in CodeRunner. To give screenshot clicks, typing, selections,
and delegated browser tasks to LFM3-VL-2B, serve its Q4_K_M weights and F16 vision projector with llama.cpp
on the computer running CodeRunner. Download both files from [Liquid AI’s GGUF repository](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849).

```sh
llama-server -m LFM3-VL-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-VL-2B-F16.gguf \
  --alias lfm3-vl-2b -c 4096 -np 1 --host 127.0.0.1 --port 18976
```

Set the following `driver` object inside the existing `models` object in
`~/.coderunner/assistant/config.json`, then restart CodeRunner. The driver sends screenshots to its
`base_url`, which must support image inputs and JSON-schema responses. Keep the model server running while
the driver is enabled. To disable it, remove this driver object and restart.

```json
{"driver": {"format": "lfm-vl", "model": "lfm3-vl-2b", "base_url": "http://127.0.0.1:18976/v1", "with_server": true}}
```

## File search for other agents

Agents connected with `coderunner mcp --tools search` get `files_search`, `file_read`, `file_view`, `file_listen`, `memory_search` and `memory_save`.

- Search combines meaning and keywords. On the reproducible benchmark corpus the right file is first for 94.4% of questions, and a search takes 19 ms at the median ([VALIDATION.md](VALIDATION.md)).
- Secrets, private keys, `.env` files, hidden folders and `~/Library` are never indexed. One-time codes and sign-in links are removed from indexed mail.
- Small files that are only in iCloud can be downloaded to index and then returned to iCloud.

## The sandbox VM

Code runs in a Linux VM (Apple `container` on macOS 26, Docker elsewhere) with an authenticated MCP server and a `/workspace` folder that persists.

### Lifecycle

```bash
coderunner sandbox stop        # stop the VM; its files are kept
coderunner sandbox start       # start it
coderunner sandbox reset       # delete the VM and its files and create it again
coderunner sandbox status      # health and disk use
coderunner sandbox logs -f     # follow the VM's logs
```

### Resources, mounts and network

```bash
./install.sh --cpus 4 --memory 8g \
  --mount "$HOME/projects/api:/workspace/api" \
  --mount "$HOME/projects/output:/workspace/output:rw"

./install.sh --network proxy   # only hosts you approve; no LAN, loopback or tailnet
./install.sh --network none    # no network
```

Extra mounts are read-only unless they end in `:rw`. To change resources, mounts or the network later, run `coderunner sandbox reset` with the same flags.

Running `./install.sh` again keeps the VM's CPUs, memory, profile and mounts unless you give new ones. Giving settings that differ from the VM's asks before replacing it (`--replace-sandbox` agrees in advance). It first copies the VM's uploads, browser profile, Downloads and `/workspace` to `~/.coderunner/sandbox-files-<time>.tar`. Packages installed inside the VM are not kept.

### Connecting MCP clients to the sandbox

The sandbox MCP server listens at `http://coderunner.local:8222/mcp` (`http://127.0.0.1:8222/mcp` in `proxy`/`none` modes and on Linux). Every endpoint except `GET /health` requires `Authorization: Bearer <token>` (`coderunner token` prints the generated token in `~/.coderunner/api-token`).

```bash
# Claude Code
claude mcp add --transport http coderunner http://coderunner.local:8222/mcp \
  --header "Authorization: Bearer $(coderunner token)"
```

```json
// Gemini CLI (~/.gemini/settings.json) or OpenCode (~/.config/opencode/opencode.json)
{
  "mcpServers": {
    "coderunner": {
      "httpUrl": "http://coderunner.local:8222/mcp",
      "headers": {
        "Authorization": "Bearer <output of coderunner token>"
      }
    }
  }
}
```

For Claude Desktop and Kiro, point them at the stdio bridge in `examples/claude_desktop/mcpproxy.py` using `~/.coderunner/venv/bin/python` (see `examples/claude_desktop/claude_desktop_config.example.json`). For managed cloud VMs, see [InstaVM](https://instavm.io).

### Skills

A skill is a folder with a `SKILL.md` and scripts under `~/.coderunner/assets/skills/user/<name>/`. The sandbox lists and serves them through `list_skills`, `get_skill_info` and `get_skill_file`. Two are built in: `pdf-text-replace` and `image-crop-rotate`. See [SKILLS-README.md](SKILLS-README.md).

## Documentation

- [ASSISTANT.md](ASSISTANT.md): architecture, safety model, model tiers and the CLI
- [VALIDATION.md](VALIDATION.md): tests and measured benchmark runs
- [AUTHENTICATION.md](AUTHENTICATION.md): tokens and network boundaries
- [THREAT_MODEL.md](THREAT_MODEL.md): what the sandbox isolates and what it does not
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup

## License

Apache 2.0. See [LICENSE](LICENSE).
