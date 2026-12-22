# ai-console-web

Lightweight, zero-dependency Python 3 HTTP console for Proxmox VE nodes (both local AI inference hosts and general LXC/VM fleet nodes). Provides real-time host, LXC/QEMU CPU, RAM, and physical disk telemetry, NVIDIA / AMD Vulkan GPU metrics, service health checks with one-click launch links, lifecycle actions, and a server-side authenticated API inspect bridge — all in a single self-contained script.

## Features

- **Service monitoring & fleet launcher:** live status checks for AI endpoints (Ollama, Open WebUI, Strata, Hermes Gateway), host services (ttyd, Proxmox VE, Proxmox Backup Server), and custom LXC/host endpoints (`EXTRA_SERVICES`) with quick launch (`Open ↗`) and restart triggers (`systemctl` / `pct`).
- **Server-side API bridge:** authenticated inspect views (`/hermes`, `/strata`) that inject Bearer tokens server-side without exposing API keys in the browser, plus an `/ollama` inspect view combining resident VRAM models (`/api/ps`) and installed tags (`/api/tags`).
- **Direct kernel & storage telemetry:** reads host hardware specs and metrics (`/proc`, DMI, `hwmon` / thermal zones, ZFS ARC `arcstats`, swap, rootfs) plus LXC and QEMU CPU, RAM, and **physical rootfs/volume disk usage** directly from cgroup v2, `/proc/<pid>/root` `statvfs`, ZFS subvolumes/zvols, and LVM-thin volumes (zero `pvesh` or `pct exec` polling latency).
- **GPU / VRAM & Unified Memory panel (NVIDIA & Vulkan):**
  - **NVIDIA GPUs (`nvidia-smi`):** tracks core utilization, VRAM usage, temperature, and power draw / power limit via `nvidia-smi` on the host, with automatic `pct exec` fallback into an LXC inference container — suited for monitoring both CUDA and Vulkan inference workloads.
  - **AMD iGPUs / APUs (`amdgpu` sysfs):** zero-overhead sysfs telemetry (`/sys/class/drm/card*/device`) reporting core utilization, active shader clock (`pp_dpm_sclk`), temperature, power draw, and split UMA (BIOS-carved VRAM) + GTT (shared system memory) active Vulkan memory budget.
  - **Resident Ollama models & GPU warmup:** displays currently loaded models, VRAM footprint, GPU offload percentage, and context length (`/api/ps`), with a one-click **Warmup GPU** action (`keep_alive: -1`).
  - **Adaptive panel visibility (`GPU_PANEL=auto`):** automatically hides the GPU panel on general-purpose or storage Proxmox nodes that have neither an active compute GPU nor Ollama configured.
  - *(Optional / planned: multi-vendor Vulkan ICD and API/device capability discovery via `vulkaninfo`.)*
- **Guest lifecycle & service launch controls:** dynamic discovery of all LXC containers (`/etc/pve/lxc`) and QEMU VMs (`/etc/pve/qemu-server`) with CPU, RAM, physical Disk usage bars, optional per-guest service launch buttons (`GUEST_URLS`), and Start, Reboot, and Stop actions (`pct` / `qm`).
- **Dual clock & versioning:** live UTC / local timezone clock (IANA) and explicit version reporting (`--version` and UI header).

## Requirements

- **Proxmox VE** (Debian, cgroup v2)
- **Python 3** (standard library only — no `pip` packages required)
- **Optional:**
  - `nvidia-smi` on the host or inside the target LXC container (for NVIDIA GPU telemetry)
  - `amdgpu` kernel module exposing `/sys/class/drm/card*/device` (for AMD GPU / APU Unified Memory telemetry)
  - `vulkan-tools` (`vulkaninfo`) when inspecting Vulkan ICD/API details

## Installation

Run as `root` on your Proxmox VE host:

```bash
# 1. Install the script
install -m 0755 ai-console-web.py /usr/local/bin/ai-console-web.py
/usr/local/bin/ai-console-web.py --version

# 2. Install and edit the environment configuration
install -m 0600 systemd/ai-console-web.default.example /etc/default/ai-console-web
chmod 0600 /etc/default/ai-console-web
nano /etc/default/ai-console-web

# 3. Install and enable the systemd unit
install -m 0644 systemd/ai-console-web.service /etc/systemd/system/ai-console-web.service
systemctl daemon-reload
systemctl enable --now ai-console-web.service
```

Verify the service and JSON telemetry endpoint:

```bash
systemctl status ai-console-web.service
curl -sS http://127.0.0.1/api/status | python3 -m json.tool
```

## Configuration

All runtime settings are read from environment variables (loaded automatically from `/etc/default/ai-console-web` by systemd). Keep `/etc/default/ai-console-web` mode `0600` when configuring Bearer keys.

| Variable | Default | Description |
|---|---|---|
| `AI_CONSOLE_HOST` | `0.0.0.0` | Listen address (set to a LAN/VPN IP to restrict access) |
| `AI_CONSOLE_PORT` | `80` | HTTP listen port |
| `NODE_LABEL` | short hostname | Node name displayed in the UI header and page title |
| `LOCAL_TZ` | `Europe/Zurich` | Secondary IANA timezone displayed next to UTC |
| `LOCAL_TZ_LABEL` | `Zurich` | Short label for the secondary timezone |
| `INFERENCE_CT` | *(empty)* | LXC VMID running inference services (status, restarts, `nvidia-smi` fallback) |
| `NVIDIA_CT` | `INFERENCE_CT` | Explicit LXC VMID override for `pct exec <vmid> -- nvidia-smi` |
| `OLLAMA_URL` | *(empty)* | Ollama base URL (e.g. `http://192.0.2.245:11434`) |
| `OLLAMA_LABEL` | auto | Custom label for the Ollama service row |
| `WARMUP_MODELS` | *(empty)* | Space-separated Ollama model tags preloaded via **Warmup GPU** |
| `OPENWEBUI_URL` | *(empty)* | Open WebUI URL |
| `STRATA_URL` | *(empty)* | Strata OpenAI-compatible gateway URL |
| `STRATA_KEY` | *(empty)* | Bearer API key injected server-side for `/strata` and health checks |
| `STRATA_LABEL` | `Strata` | Custom label for the Strata service row |
| `HERMES_CT` | *(empty)* | LXC VMID running Hermes Gateway (enables CT reboot button) |
| `HERMES_URL` | *(empty)* | Hermes Gateway base URL (e.g. `http://192.0.2.101:8642`) |
| `HERMES_KEY` | *(empty)* | Bearer API key injected server-side for `/hermes` and health checks |
| `TTYD_URL` | `http://<node>:7681` | Optional `ttyd-ai-monitor.service` web terminal URL |
| `PVE_URL` | `https://<node>:8006` | Proxmox VE web UI URL |
| `PBS_URL` | auto (`:8007`) | Proxmox Backup Server URL (auto-shown when `proxmox-backup-proxy.service` is active) |
| `GPU_PANEL` | `auto` | GPU panel display mode (`auto`, `always`, `hide`) |
| `EXTRA_SERVICES` | *(empty)* | Semicolon-separated custom service rows (`Name\|Target\|URL[\|ProbeURL]`) |
| `GUEST_URLS` | *(empty)* | Space- or semicolon-separated `vmid=url` map adding `Open ↗` buttons to running guest rows |

## HTTP Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Single-page live dashboard (polls `/api/status` every 5s; background sampler runs every 2.5s) |
| `GET` | `/api/status` | Full JSON snapshot (`host`, `services`, `gpu`, `guests`) |
| `GET` | `/ollama` | Inspect view for Ollama `/api/ps` (resident VRAM models) and `/api/tags` |
| `GET` | `/hermes` | Authenticated server-side proxy view for `HERMES_URL/v1/models` |
| `GET` | `/strata` | Authenticated server-side proxy view for `STRATA_URL/v1/models` |
| `POST` | `/api/warmup` | Asynchronously loads `WARMUP_MODELS` into GPU memory (`keep_alive: -1`) |
| `POST` | `/api/restart/<id>` | Triggers configured service or container restart (`ollama_svc`, `ct_infer`, `ct_hermes`, `ttyd`) |
| `POST` | `/api/guest/<kind>/<vmid>/<act>` | Executes `pct` (`lxc`) or `qm` (`qemu`) `start`, `reboot`, `stop`, or `shutdown` |

## Security Notes

`ai-console-web` runs as `root` on the Proxmox VE host so it can read guest cgroups and invoke `pct`, `qm`, and `systemctl` without built-in HTTP authentication. Deploy it strictly on trusted management VLANs, WireGuard/Tailscale interfaces (`AI_CONSOLE_HOST`), or behind an authenticated reverse proxy — never expose port 80 directly to untrusted networks.

## License

Released under the [GNU General Public License v3.0](LICENSE).
