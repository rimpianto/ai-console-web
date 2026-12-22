#!/usr/bin/env python3
import concurrent.futures
import html
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

APP_VERSION = "1.10.1"
NODE_NAME = os.environ.get("NODE_LABEL", socket.gethostname().split(".")[0])

HOST = os.environ.get("AI_CONSOLE_HOST", "0.0.0.0")
PORT = int(os.environ.get("AI_CONSOLE_PORT", "80"))

LOCAL_TZ = os.environ.get("LOCAL_TZ", "Europe/Zurich")
LOCAL_TZ_LABEL = os.environ.get("LOCAL_TZ_LABEL", "Zurich")

INFERENCE_CT = os.environ.get("INFERENCE_CT", "").strip()
NVIDIA_CT = os.environ.get("NVIDIA_CT", INFERENCE_CT).strip()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "").strip().rstrip("/")
OLLAMA_LABEL = os.environ.get("OLLAMA_LABEL", "").strip()
WARMUP_MODELS = [m.strip() for m in os.environ.get("WARMUP_MODELS", "").split() if m.strip()]

OPENWEBUI_URL = os.environ.get("OPENWEBUI_URL", "").strip().rstrip("/")
STRATA_URL = os.environ.get("STRATA_URL", "").strip().rstrip("/")
STRATA_KEY = os.environ.get("STRATA_KEY", "").strip()
STRATA_LABEL = os.environ.get("STRATA_LABEL", "Strata").strip() or "Strata"
HERMES_CT = os.environ.get("HERMES_CT", "").strip()
HERMES_URL = os.environ.get("HERMES_URL", "").strip().rstrip("/")
HERMES_KEY = os.environ.get("HERMES_KEY", "").strip()

TTYD_URL = os.environ.get("TTYD_URL", f"http://{NODE_NAME}:7681").strip()
PVE_URL = os.environ.get("PVE_URL", f"https://{NODE_NAME}:8006").strip()
PBS_URL = os.environ.get("PBS_URL", "").strip().rstrip("/")
GPU_PANEL = os.environ.get("GPU_PANEL", "auto").strip().lower() or "auto"


def _parse_extra_services(raw):
    items = []
    for chunk in (raw or "").replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split("|")]
        if len(parts) == 2:
            name, url = parts[0], parts[1]
            target, probe = "", url
        elif len(parts) == 3:
            name, target, url = parts[0], parts[1], parts[2]
            probe = url
        elif len(parts) >= 4:
            name, target, url, probe = parts[0], parts[1], parts[2], parts[3]
        else:
            continue
        if not name or not url:
            continue
        ct_id = ""
        m = re.match(r"^CT\s+(\d+)\b", target, re.IGNORECASE)
        if m:
            ct_id = m.group(1)
        elif target.isdigit():
            ct_id = target
            target = ""
        if not target:
            u = urlparse(url)
            port = u.port or (443 if u.scheme == "https" else 80)
            target = f"CT {ct_id} :{port}" if ct_id else f":{port}"
        elif ct_id and ":" not in target:
            u = urlparse(url)
            port = u.port or (443 if u.scheme == "https" else 80)
            target = f"CT {ct_id} :{port}"
        items.append({
            "name": name,
            "sub": target,
            "url": url,
            "probe_url": probe or url,
            "ct_id": ct_id,
        })
    return items


def _parse_guest_urls(raw):
    mapping = {}
    for tok in re.split(r"[\s;,]+", (raw or "").strip()):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k, v = k.strip(), v.strip()
        if k.isdigit() and v:
            mapping[k] = v
    return mapping


EXTRA_SERVICES = _parse_extra_services(os.environ.get("EXTRA_SERVICES", ""))
GUEST_URLS = _parse_guest_urls(os.environ.get("GUEST_URLS", ""))


_TLS_NOVERIFY = ssl.create_default_context()
_TLS_NOVERIFY.check_hostname = False
_TLS_NOVERIFY.verify_mode = ssl.CERT_NONE


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_PROBE_OPENER = urllib.request.build_opener(
    _NoRedirectHandler(),
    urllib.request.HTTPSHandler(context=_TLS_NOVERIFY),
)


def url_tcp_up(url, timeout=1.2):
    try:
        u = urlparse(url)
        scheme = (u.scheme or "").lower()
        host = u.hostname
        port = u.port or (443 if scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout) as sock:
            if scheme == "https":
                with _TLS_NOVERIFY.wrap_socket(sock, server_hostname=host):
                    return True
            return True
    except Exception:
        return False


def url_probe_up(url, timeout=1.5):
    if not url:
        return False
    u = urlparse(url)
    scheme = (u.scheme or "").lower()
    if scheme in ("http", "https"):
        for method in ("HEAD", "GET"):
            try:
                req = urllib.request.Request(
                    url,
                    method=method,
                    headers={"User-Agent": f"ai-console-web/{APP_VERSION}"},
                )
                with _PROBE_OPENER.open(req, timeout=timeout) as r:
                    return 100 <= r.status < 500
            except urllib.error.HTTPError as e:
                if method == "HEAD" and e.code in (405, 501):
                    continue
                return 100 <= e.code < 500
            except Exception:
                return False
        return False
    return url_tcp_up(url, timeout=timeout)


def url_port_label(ct_id, url):
    u = urlparse(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    return f"CT {ct_id} :{port}" if ct_id else f":{port}"


def api_up(url, key=None, timeout=1.5):
    if not url:
        return False
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def svc_up(name):
    try:
        r = subprocess.run(
            ["systemctl", "is-active", name],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        return r.stdout.strip() == "active"
    except Exception:
        return False


INSPECT_TPL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__NODE__ / __SLUG__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 28px 20px; background: #111214; color: #d8dde6; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid #262930; }
  .crumb { font: 600 14px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #eceff4; }
  .crumb a { color: #8b949e; text-decoration: none; }
  .crumb a:hover { color: #eceff4; }
  .meta { display: flex; align-items: center; gap: 12px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #7d8590; }
  .st { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  .up { color: #8ddb8c; } .up .dot { background: #3fb950; }
  .down { color: #f47067; } .down .dot { background: #e5534b; }
  .bar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #8b949e; }
  .btn { font: 500 12px inherit; color: #d8dde6; background: #21242b; border: 1px solid #323640; border-radius: 4px; padding: 4px 10px; cursor: pointer; text-decoration: none; }
  .btn:hover { background: #2a2e37; border-color: #454b57; }
  pre { margin: 0; padding: 16px; background: #181a1f; border: 1px solid #262930; border-radius: 4px; overflow: auto; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #d8dde6; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="crumb"><a href="/">&#8592; __NODE__</a> / __SLUG__</div>
    <div class="meta">
      <span class="st __STATE_CLS__"><span class="dot"></span>__STATE_TXT__</span>
      <span>v__VER__</span>
    </div>
  </header>
  <div class="bar">
    <span>endpoint: __ENDPOINT__</span>
    <div>
      <button class="btn" id="cp" onclick="copyOut()">Copy JSON</button>
      <a class="btn" href="/__SLUG__">Reload</a>
    </div>
  </div>
  <pre id="out">__BODY__</pre>
</div>
<script>
async function copyOut(){
  const txt = document.getElementById("out").textContent;
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(txt);
  } else {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }
  const b = document.getElementById("cp");
  b.textContent = "Copied";
  setTimeout(() => { b.textContent = "Copy JSON"; }, 1200);
}
</script>
</body>
</html>"""

_TELEM_CACHE = {
    "ts": 0.0,
    "host": {},
    "services": [],
    "guests": [],
    "gpu": {"ok": False, "visible": False, "gpus": [], "source": "init", "error": "initializing"},
}
_TELEM_LOCK = threading.Lock()
_SAMPLER_STARTED = False
_CPU_PREV = {}
_HOST_CPU_PREV = [0, 0]
_STATIC_HW = None
_BLOCK_VOL_CACHE = {"ts": 0.0, "vols": {}}
_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _fnum(v):
    try:
        return float(v)
    except Exception:
        return None


def _read_first(path):
    try:
        if os.path.exists(path):
            with open(path, "r", errors="replace") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""


def _read_int(path, default=None):
    raw = _read_first(path)
    if raw and raw.lstrip("-").isdigit():
        return int(raw)
    return default


def _get_static_hw():
    global _STATIC_HW
    if _STATIC_HW is not None:
        return _STATIC_HW
    bad = {
        "", "none", "n/a", "null", "unknown", "invalid", "not specified",
        "default string", "to be filled by o.e.m.", "system product name",
        "system version", "system manufacturer", "base board product name",
    }

    def _clean(val):
        v = " ".join(val.split())
        return "" if v.lower() in bad else v

    db = "/sys/devices/virtual/dmi/id"
    vendor = _clean(_read_first(f"{db}/sys_vendor"))
    pver = _clean(_read_first(f"{db}/product_version"))
    pname = _clean(_read_first(f"{db}/product_name"))
    bname = _clean(_read_first(f"{db}/board_name"))
    if vendor.upper() == "LENOVO":
        vendor = "Lenovo"

    hw_parts = []
    if vendor:
        hw_parts.append(vendor)
    if vendor == "Lenovo" and pver and pver.lower() not in ("lenovo", "thinkpad", "thinkcentre", "thinkstation"):
        hw_parts = [pver] if pver.lower().startswith("lenovo") else hw_parts + [pver]
        if pname and pname.lower() != pver.lower() and len(pname) <= 16:
            hw_parts.append(f"({pname})")
    elif pname:
        hw_parts = [pname] if (vendor and pname.lower().startswith(vendor.lower())) else hw_parts + [pname]
        if pver and pver.lower() != pname.lower() and len(pver) <= 16:
            hw_parts.append(f"({pver})")
    elif bname:
        hw_parts.append(bname)
    sys_model = " ".join(hw_parts) or NODE_NAME

    cpu_model = ""
    for ln in _read_first("/proc/cpuinfo").splitlines():
        if ln.startswith("model name") and ":" in ln:
            cpu_model = ln.split(":", 1)[1].strip()
            break
    for tok in ("(R)", "(TM)", "(tm)", " CPU", " Processor"):
        cpu_model = cpu_model.replace(tok, "")
    cpu_model = " ".join(cpu_model.split()) or "CPU"

    threads = os.cpu_count() or 1
    core_groups = set()
    cpu_sys = "/sys/devices/system/cpu"
    if os.path.isdir(cpu_sys):
        for entry in os.listdir(cpu_sys):
            if entry.startswith("cpu") and entry[3:].isdigit():
                clist = _read_first(os.path.join(cpu_sys, entry, "topology", "thread_siblings_list"))
                if clist:
                    core_groups.add(clist)
    cores = len(core_groups) if core_groups else threads
    topo = f"{cores}c/{threads}t" if cores != threads else f"{threads}c"

    _STATIC_HW = {
        "sys_model": sys_model,
        "cpu_model": cpu_model,
        "cores": cores,
        "threads": threads,
        "topo": topo,
        "kernel": os.uname().release,
    }
    return _STATIC_HW


def _host_cpu_temp():
    best = None
    hwbase = "/sys/class/hwmon"
    if os.path.isdir(hwbase):
        for fn in sorted(os.listdir(hwbase)):
            hdir = os.path.join(hwbase, fn)
            hname = _read_first(os.path.join(hdir, "name")).lower()
            if hname in ("k10temp", "zenpower", "coretemp", "amdgpu", "cpu_thermal", "thinkpad", "acpitz"):
                for tfn in sorted(os.listdir(hdir)):
                    if tfn.startswith("temp") and tfn.endswith("_input"):
                        val_raw = _read_int(os.path.join(hdir, tfn))
                        if val_raw is not None:
                            val = val_raw / 1000.0
                            if 5.0 < val < 115.0:
                                if hname in ("k10temp", "zenpower", "coretemp"):
                                    return round(val, 0)
                                if best is None:
                                    best = round(val, 0)
    thbase = "/sys/class/thermal"
    if best is None and os.path.isdir(thbase):
        for fn in sorted(os.listdir(thbase)):
            if fn.startswith("thermal_zone"):
                tdir = os.path.join(thbase, fn)
                ttype = _read_first(os.path.join(tdir, "type")).lower()
                val_raw = _read_int(os.path.join(tdir, "temp"))
                if val_raw is not None:
                    val = val_raw / 1000.0
                    if 5.0 < val < 115.0:
                        if "pkg" in ttype or "x86" in ttype:
                            return round(val, 0)
                        if best is None:
                            best = round(val, 0)
    return best


def _zfs_arc_gib():
    arc_path = "/proc/spl/kstat/zfs/arcstats"
    if os.path.exists(arc_path):
        try:
            with open(arc_path, "r") as f:
                for ln in f:
                    parts = ln.split()
                    if len(parts) == 3 and parts[0] == "size" and parts[2].isdigit():
                        return round(int(parts[2]) / 1073741824.0, 1)
        except Exception:
            pass
    return None


def collect_host():
    hw = _get_static_hw()
    host_cpu_pct = 0.0
    try:
        with open("/proc/stat", "r") as f:
            first = f.readline().split()
        if first and first[0] == "cpu":
            nums = [int(x) for x in first[1:9]]
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            tot = sum(nums)
            prev_tot, prev_idle = _HOST_CPU_PREV
            _HOST_CPU_PREV[0], _HOST_CPU_PREV[1] = tot, idle
            if prev_tot > 0 and tot > prev_tot:
                dtot = tot - prev_tot
                didle = idle - prev_idle
                host_cpu_pct = max(0.0, min(100.0, ((dtot - didle) / float(dtot)) * 100.0))
    except Exception:
        pass

    try:
        l1, l5, l15 = os.getloadavg()
    except Exception:
        l1, l5, l15 = 0.0, 0.0, 0.0

    up_sec = 0
    try:
        up_sec = int(float(_read_first("/proc/uptime").split()[0]))
    except Exception:
        pass
    days, rem = divmod(up_sec, 86400)
    hrs, rem = divmod(rem, 3600)
    mins = rem // 60
    uptime_txt = f"{days}d {hrs:02d}h {mins:02d}m" if days > 0 else f"{hrs:02d}h {mins:02d}m"

    mi = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mi[parts[0].rstrip(":")] = int(parts[1]) * 1024
    except Exception:
        pass
    mem_tot = mi.get("MemTotal", 0)
    mem_avail = mi.get("MemAvailable", mi.get("MemFree", 0))
    mem_used = max(0, mem_tot - mem_avail)
    swap_tot = mi.get("SwapTotal", 0)
    swap_used = max(0, swap_tot - mi.get("SwapFree", 0))

    disk_used = disk_tot = disk_free = 0
    try:
        stv = os.statvfs("/")
        disk_tot = stv.f_frsize * stv.f_blocks
        disk_free = stv.f_frsize * stv.f_bavail
        disk_used = max(0, disk_tot - (stv.f_frsize * stv.f_bfree))
    except Exception:
        pass

    return {
        "sys_model": hw["sys_model"],
        "cpu_model": hw["cpu_model"],
        "cores": hw["cores"],
        "threads": hw["threads"],
        "topo": hw["topo"],
        "kernel": hw["kernel"],
        "uptime": uptime_txt,
        "cpu_pct": round(host_cpu_pct, 1),
        "temp_c": _host_cpu_temp(),
        "load": [round(l1, 2), round(l5, 2), round(l15, 2)],
        "load_pct": round(min(100.0, (l1 / float(max(1, hw["threads"]))) * 100.0), 1),
        "ram_used_gib": round(mem_used / 1073741824.0, 2),
        "ram_total_gib": round(mem_tot / 1073741824.0, 2),
        "ram_pct": round((mem_used / mem_tot) * 100.0, 1) if mem_tot > 0 else 0.0,
        "zfs_arc_gib": _zfs_arc_gib(),
        "swap_used_gib": round(swap_used / 1073741824.0, 2),
        "swap_total_gib": round(swap_tot / 1073741824.0, 2),
        "disk_used_gib": round(disk_used / 1073741824.0, 1),
        "disk_total_gib": round(disk_tot / 1073741824.0, 1),
        "disk_free_gib": round(disk_free / 1073741824.0, 1),
        "disk_pct": round((disk_used / disk_tot) * 100.0, 1) if disk_tot > 0 else 0.0,
    }


def _host_mem_bytes():
    try:
        with open("/proc/meminfo", "r") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _parse_pve_conf(path):
    meta = {}
    try:
        with open(path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("["):
                    break
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    meta[k.strip()] = v.strip()
    except Exception:
        pass
    return meta


def _lxc_cg_dirs(vmid_str):
    return [
        d for d in (
            f"/sys/fs/cgroup/lxc/{vmid_str}",
            f"/sys/fs/cgroup/lxc.payload.{vmid_str}",
            f"/sys/fs/cgroup/unified/lxc/{vmid_str}",
        )
        if os.path.isdir(d)
    ]


def _lxc_running(vmid_str):
    if not vmid_str:
        return False
    for d in _lxc_cg_dirs(vmid_str):
        for ev in (f"{d}/cgroup.events", f"{d}/ns/cgroup.events"):
            try:
                if os.path.exists(ev):
                    with open(ev, "r") as f:
                        for ln in f:
                            if ln.strip() == "populated 1":
                                return True
            except Exception:
                pass
        for pc in (f"{d}/pids.current", f"{d}/ns/pids.current"):
            val = _read_int(pc, 0)
            if val and val > 0:
                return True
    lxc_info = "/usr/bin/lxc-info" if os.path.exists("/usr/bin/lxc-info") else shutil.which("lxc-info")
    if lxc_info:
        try:
            r = subprocess.run([lxc_info, "-n", vmid_str, "-s"], capture_output=True, text=True, timeout=1.2)
            if r.returncode == 0 and "RUNNING" in r.stdout:
                return True
        except Exception:
            pass
    return False


def _lxc_cpu_usec(vmid_str):
    for d in _lxc_cg_dirs(vmid_str):
        for p in (f"{d}/cpu.stat", f"{d}/ns/cpu.stat"):
            try:
                if os.path.exists(p):
                    with open(p, "r") as f:
                        for ln in f:
                            if ln.startswith("usage_usec "):
                                return int(ln.split()[1])
                            if ln.startswith("usage_nsec "):
                                return int(ln.split()[1]) // 1000
            except Exception:
                pass
    return None


def _lxc_mem_bytes(vmid_str, cfg_maxmem):
    for d in _lxc_cg_dirs(vmid_str):
        base = d if os.path.exists(f"{d}/memory.current") else f"{d}/ns"
        if os.path.exists(f"{base}/memory.current"):
            mem_cur = _read_int(f"{base}/memory.current", 0) or 0
            mem_max = cfg_maxmem
            raw_max = _read_int(f"{base}/memory.max")
            if raw_max and 0 < raw_max < (1 << 50):
                mem_max = raw_max
            stat = {}
            try:
                with open(f"{base}/memory.stat", "r") as f:
                    for ln in f:
                        parts = ln.split()
                        if len(parts) == 2 and parts[1].isdigit():
                            stat[parts[0]] = int(parts[1])
            except Exception:
                pass
            file_cache = max(0, stat.get("file", 0) - stat.get("shmem", 0))
            used = max(0, mem_cur - file_cache)
            if mem_max <= 0:
                mem_max = _host_mem_bytes()
            return used, mem_max
    return 0, (cfg_maxmem if cfg_maxmem > 0 else _host_mem_bytes())


def _qemu_pid(vmid_str):
    for pid_file in (f"/run/qemu-server/{vmid_str}.pid", f"/var/run/qemu-server/{vmid_str}.pid"):
        pid = _read_first(pid_file)
        if pid.isdigit() and os.path.isdir(f"/proc/{pid}"):
            return pid
    cg_procs = f"/sys/fs/cgroup/qemu.slice/{vmid_str}.scope/cgroup.procs"
    if os.path.exists(cg_procs):
        for ln in _read_first(cg_procs).splitlines():
            pid = ln.strip()
            if pid.isdigit() and os.path.isdir(f"/proc/{pid}"):
                return pid
    return None


def _qemu_cpu_ticks(pid_str):
    try:
        st = _read_first(f"/proc/{pid_str}/stat")
        fields = st.rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])
    except Exception:
        return None


def _qemu_rss_bytes(pid_str):
    try:
        for ln in _read_first(f"/proc/{pid_str}/status").splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _int_opt(meta, key, default):
    try:
        return int(str(meta.get(key, default)).split()[0])
    except Exception:
        return default


def _parse_size_bytes(spec):
    if not spec:
        return 0
    for part in str(spec).split(","):
        part = part.strip()
        if part.startswith("size="):
            raw = part[5:].strip().upper()
            mult = 1073741824
            if raw.endswith("K"):
                mult, raw = 1024, raw[:-1]
            elif raw.endswith("M"):
                mult, raw = 1048576, raw[:-1]
            elif raw.endswith("G"):
                mult, raw = 1073741824, raw[:-1]
            elif raw.endswith("T"):
                mult, raw = 1099511627776, raw[:-1]
            try:
                return int(float(raw) * mult)
            except Exception:
                return 0
    return 0


def _guest_cfg_disk_bytes(meta, kind):
    if kind == "lxc":
        return _parse_size_bytes(meta.get("rootfs", ""))
    for prefix in ("scsi", "virtio", "sata", "ide"):
        for idx in range(8):
            val = meta.get(f"{prefix}{idx}", "")
            if val and "media=cdrom" not in val:
                sz = _parse_size_bytes(val)
                if sz > 0:
                    return sz
    return 0


def _statvfs_bytes(path):
    try:
        st = os.statvfs(path)
        tot = st.f_frsize * st.f_blocks
        if tot <= 0:
            return None
        free = st.f_frsize * st.f_bavail
        used = max(0, tot - (st.f_frsize * st.f_bfree))
        return used, tot, free
    except Exception:
        return None


def _lxc_any_pid(vmid_str):
    for d in _lxc_cg_dirs(vmid_str):
        candidates = [
            f"{d}/ns/init.scope/cgroup.procs",
            f"{d}/init.scope/cgroup.procs",
            f"{d}/ns/cgroup.procs",
            f"{d}/cgroup.procs",
        ]
        for base in (f"{d}/ns", d):
            if os.path.isdir(base):
                try:
                    for sub in os.scandir(base):
                        if sub.is_dir(follow_symlinks=False):
                            candidates.append(os.path.join(sub.path, "cgroup.procs"))
                except Exception:
                    pass
        for p in candidates:
            try:
                if os.path.exists(p):
                    for tok in _read_first(p).split():
                        if tok.isdigit() and os.path.isdir(f"/proc/{tok}/root"):
                            return tok
            except Exception:
                pass
    lxc_info = "/usr/bin/lxc-info" if os.path.exists("/usr/bin/lxc-info") else shutil.which("lxc-info")
    if lxc_info:
        try:
            r = subprocess.run([lxc_info, "-n", vmid_str, "-pH"], capture_output=True, text=True, timeout=0.8)
            pid = r.stdout.strip()
            if r.returncode == 0 and pid.isdigit() and os.path.isdir(f"/proc/{pid}/root"):
                return pid
        except Exception:
            pass
    return None


def _proc_subvol_mounts():
    mounts = {}
    try:
        with open("/proc/mounts", "r") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 2:
                    continue
                mp = parts[1]
                m = re.search(r"/subvol-(\d+)-disk-0$", mp)
                if m:
                    mounts[m.group(1)] = mp
    except Exception:
        pass
    return mounts


def _block_volumes_map():
    now = time.monotonic()
    if now - _BLOCK_VOL_CACHE["ts"] < 30.0:
        return _BLOCK_VOL_CACHE["vols"]

    vols = {}
    lvs_bin = "/sbin/lvs" if os.path.exists("/sbin/lvs") else (
        "/usr/sbin/lvs" if os.path.exists("/usr/sbin/lvs") else shutil.which("lvs")
    )
    if lvs_bin:
        try:
            r = subprocess.run(
                [lvs_bin, "--noheadings", "--units", "b", "--nosuffix", "-o", "lv_name,lv_size,data_percent"],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            if r.returncode == 0:
                for ln in r.stdout.splitlines():
                    parts = ln.split()
                    if len(parts) < 2:
                        continue
                    m = re.match(r"^(?:vm|subvol)-(\d+)-disk-0$", parts[0])
                    if not m:
                        continue
                    tot = int(float(parts[1]))
                    used = None
                    if len(parts) >= 3:
                        pct = _fnum(parts[2])
                        if pct is not None:
                            used = int(round(tot * (pct / 100.0)))
                    free = max(0, tot - used) if used is not None else None
                    vols[m.group(1)] = (used, tot, free)
        except Exception:
            pass

    zfs_bin = "/sbin/zfs" if os.path.exists("/sbin/zfs") else (
        "/usr/sbin/zfs" if os.path.exists("/usr/sbin/zfs") else shutil.which("zfs")
    )
    if zfs_bin:
        try:
            r = subprocess.run(
                [zfs_bin, "list", "-Hp", "-t", "volume", "-o", "name,refer,volsize"],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            if r.returncode == 0:
                for ln in r.stdout.splitlines():
                    parts = ln.split()
                    if len(parts) < 3:
                        continue
                    m = re.search(r"/(?:vm|subvol)-(\d+)-disk-0$", parts[0])
                    if not m or not parts[1].isdigit() or not parts[2].isdigit():
                        continue
                    used = int(parts[1])
                    tot = int(parts[2])
                    vols[m.group(1)] = (used, tot, max(0, tot - used))
        except Exception:
            pass

    _BLOCK_VOL_CACHE["ts"] = now
    _BLOCK_VOL_CACHE["vols"] = vols
    return vols


def _guest_disk_fields(vid_s, kind, running, cfg_disk_b, subvol_mounts, block_vols_ref):
    res = None
    if kind == "lxc" and running:
        pid = _lxc_any_pid(vid_s)
        if pid:
            res = _statvfs_bytes(f"/proc/{pid}/root")
    if res is None and kind == "lxc" and vid_s in subvol_mounts:
        res = _statvfs_bytes(subvol_mounts[vid_s])
    if res is None:
        if block_vols_ref[0] is None:
            block_vols_ref[0] = _block_volumes_map()
        res = block_vols_ref[0].get(vid_s)

    used_b, tot_b, free_b = res if res is not None else (None, cfg_disk_b or 0, None)
    if not tot_b and cfg_disk_b:
        tot_b = cfg_disk_b

    disk_tot_gib = round(tot_b / 1073741824.0, 2) if tot_b > 0 else 0.0
    disk_used_gib = round(used_b / 1073741824.0, 2) if used_b is not None else None
    disk_free_gib = round(free_b / 1073741824.0, 2) if free_b is not None else None
    disk_pct = (
        round(min(100.0, (used_b / tot_b) * 100.0), 1)
        if (used_b is not None and tot_b > 0)
        else None
    )
    return {
        "disk_used_gib": disk_used_gib,
        "disk_total_gib": disk_tot_gib,
        "disk_free_gib": disk_free_gib,
        "disk_pct": disk_pct,
    }


def collect_guests():
    host_cpus = os.cpu_count() or 1
    entries = []
    subvol_mounts = _proc_subvol_mounts()
    block_vols_ref = [None]

    lxc_dir = "/etc/pve/lxc"
    if os.path.isdir(lxc_dir):
        for fn in os.listdir(lxc_dir):
            if fn.endswith(".conf") and fn[:-5].isdigit():
                vid_s = fn[:-5]
                meta = _parse_pve_conf(os.path.join(lxc_dir, fn))
                entries.append({
                    "key": f"lxc-{vid_s}",
                    "vmid": int(vid_s),
                    "vid_s": vid_s,
                    "kind": "lxc",
                    "name": meta.get("hostname") or f"ct-{vid_s}",
                    "running": _lxc_running(vid_s),
                    "cpus": _int_opt(meta, "cores", 0) or host_cpus,
                    "maxmem": _int_opt(meta, "memory", 0) * 1048576,
                    "cfg_disk": _guest_cfg_disk_bytes(meta, "lxc"),
                    "pid": None,
                })

    vm_dir = "/etc/pve/qemu-server"
    if os.path.isdir(vm_dir):
        for fn in os.listdir(vm_dir):
            if fn.endswith(".conf") and fn[:-5].isdigit():
                vid_s = fn[:-5]
                meta = _parse_pve_conf(os.path.join(vm_dir, fn))
                cores = _int_opt(meta, "cores", 1) or 1
                sockets = _int_opt(meta, "sockets", 1) or 1
                pid = _qemu_pid(vid_s)
                entries.append({
                    "key": f"qemu-{vid_s}",
                    "vmid": int(vid_s),
                    "vid_s": vid_s,
                    "kind": "qemu",
                    "name": meta.get("name") or f"vm-{vid_s}",
                    "running": pid is not None,
                    "cpus": cores * sockets,
                    "maxmem": _int_opt(meta, "memory", 0) * 1048576,
                    "cfg_disk": _guest_cfg_disk_bytes(meta, "qemu"),
                    "pid": pid,
                })

    now = time.monotonic()
    guests = []
    for e in entries:
        disk_info = _guest_disk_fields(
            e["vid_s"], e["kind"], e["running"], e["cfg_disk"], subvol_mounts, block_vols_ref
        )
        guest_url = GUEST_URLS.get(e["vid_s"], "")
        if not e["running"]:
            _CPU_PREV.pop(e["key"], None)
            row = {
                "vmid": e["vmid"],
                "kind": e["kind"],
                "name": e["name"],
                "status": "stopped",
                "cpu_pct": 0.0,
                "cpus": e["cpus"],
                "mem_gib": 0.0,
                "maxmem_gib": round(e["maxmem"] / 1073741824.0, 2),
                "ram_pct": 0.0,
                "url": guest_url,
            }
            row.update(disk_info)
            guests.append(row)
            continue

        cpu_pct = 0.0
        val = _lxc_cpu_usec(e["vid_s"]) if e["kind"] == "lxc" else _qemu_cpu_ticks(e["pid"])
        if val is not None:
            prev = _CPU_PREV.get(e["key"])
            _CPU_PREV[e["key"]] = (now, val)
            if prev and now > prev[0]:
                dt = now - prev[0]
                du = max(0, val - prev[1]) / (1000000.0 if e["kind"] == "lxc" else float(_CLK_TCK))
                denom = e["cpus"] if e["cpus"] > 0 else 1
                cpu_pct = min(100.0, (du / dt / denom) * 100.0)

        if e["kind"] == "lxc":
            used_b, max_b = _lxc_mem_bytes(e["vid_s"], e["maxmem"])
        else:
            used_b = _qemu_rss_bytes(e["pid"])
            max_b = e["maxmem"] if e["maxmem"] > 0 else _host_mem_bytes()

        ram_pct = min(100.0, (used_b / max_b) * 100.0) if max_b > 0 else 0.0
        row = {
            "vmid": e["vmid"],
            "kind": e["kind"],
            "name": e["name"],
            "status": "running",
            "cpu_pct": round(cpu_pct, 1),
            "cpus": e["cpus"],
            "mem_gib": round(used_b / 1073741824.0, 3),
            "maxmem_gib": round(max_b / 1073741824.0, 2),
            "ram_pct": round(ram_pct, 1),
            "url": guest_url,
        }
        row.update(disk_info)
        guests.append(row)

    guests.sort(key=lambda item: item["vmid"])
    return guests


def _ollama_loaded_models():
    if not OLLAMA_URL or (INFERENCE_CT and not _lxc_running(INFERENCE_CT)):
        return []
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/ps")
        with urllib.request.urlopen(req, timeout=0.8) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        out = []
        for m in data.get("models", []):
            name = m.get("name", "?")
            vram_b = m.get("size_vram", 0)
            size_b = m.get("size", 0)
            pct = int(round((vram_b / size_b) * 100)) if size_b > 0 else 100
            ctx = m.get("context_length", 0)
            out.append({
                "name": name,
                "size_gib": round((vram_b or size_b) / 1073741824.0, 2),
                "gpu_pct": pct,
                "ctx": ctx,
            })
        return out
    except Exception:
        return []


def _has_nvidia_hw():
    if os.path.isdir("/proc/driver/nvidia") or os.path.exists("/dev/nvidiactl"):
        return True
    drm = "/sys/class/drm"
    if os.path.isdir(drm):
        for card in os.listdir(drm):
            if card.startswith("card") and "-" not in card:
                if _read_first(os.path.join(drm, card, "device", "vendor")).lower() == "0x10de":
                    return True
    return False


def _collect_nvidia_gpus(models):
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    cmds = []
    smi = shutil.which("nvidia-smi") or ("/usr/bin/nvidia-smi" if os.path.exists("/usr/bin/nvidia-smi") else None)
    if smi:
        cmds.append(("nvidia-smi", [smi, "--query-gpu=" + q, "--format=csv,noheader,nounits"]))
    if NVIDIA_CT and os.path.exists("/usr/sbin/pct") and _has_nvidia_hw() and _lxc_running(NVIDIA_CT):
        cmds.append((
            f"nvidia-smi (CT {NVIDIA_CT})",
            ["/usr/sbin/pct", "exec", NVIDIA_CT, "--", "nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"],
        ))

    last_err = ""
    for src, cmd in cmds:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            if r.returncode == 0 and r.stdout.strip():
                gpus = []
                for ln in r.stdout.splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) < 5:
                        continue
                    mu = _fnum(parts[2]) or 0.0
                    mt = _fnum(parts[3]) or 0.0
                    gpus.append({
                        "kind": "nvidia",
                        "name": parts[0],
                        "util": _fnum(parts[1]) or 0.0,
                        "vram_used_gib": round(mu / 1024.0, 2),
                        "vram_total_gib": round(mt / 1024.0, 2),
                        "vram_pct": round((mu / mt) * 100.0, 1) if mt > 0 else 0.0,
                        "temp_c": _fnum(parts[4]),
                        "power_w": _fnum(parts[5]) if len(parts) > 5 else None,
                        "power_lim_w": _fnum(parts[6]) if len(parts) > 6 else None,
                        "models": models,
                        "warmup_configured": bool(OLLAMA_URL and WARMUP_MODELS),
                    })
                if gpus:
                    return gpus, src, ""
            else:
                last_err = (r.stderr or r.stdout or "nvidia-smi error").strip().splitlines()[0]
        except Exception as e:
            last_err = str(e)
    return [], "", last_err


def _amd_gpu_name(dev, dev_id, card):
    known = {
        "0x150e": "AMD Radeon 890M (RADV GFX1150)",
        "0x1586": "AMD Radeon 8060S (RADV GFX1151)",
    }
    if dev_id in known:
        return known[dev_id]
    prod = _read_first(os.path.join(dev, "product_name"))
    if prod:
        return prod
    return f"AMD Radeon Graphics ({dev_id or card})"


def _collect_amd_gpus(models):
    drm = "/sys/class/drm"
    gpus = []
    if not os.path.isdir(drm):
        return gpus
    for card in sorted(os.listdir(drm)):
        if not card.startswith("card") or "-" in card:
            continue
        dev = os.path.join(drm, card, "device")
        vendor = _read_first(os.path.join(dev, "vendor")).lower()
        if vendor != "0x1002":
            continue

        dev_id = _read_first(os.path.join(dev, "device")).lower()
        name = _amd_gpu_name(dev, dev_id, card)

        busy = _read_int(os.path.join(dev, "gpu_busy_percent"), 0) or 0
        vram_used = _read_int(os.path.join(dev, "mem_info_vram_used"), 0) or 0
        vram_tot = _read_int(os.path.join(dev, "mem_info_vram_total"), 0) or 0
        gtt_used = _read_int(os.path.join(dev, "mem_info_gtt_used"), 0) or 0
        gtt_tot = _read_int(os.path.join(dev, "mem_info_gtt_total"), 0) or 0
        sclk = ""
        dpm_sclk = _read_first(os.path.join(dev, "pp_dpm_sclk"))
        for ln in dpm_sclk.splitlines():
            if "*" in ln:
                parts = ln.replace("*", "").split()
                if len(parts) >= 2:
                    sclk = parts[1]
                break

        temp_c = None
        power_w = None
        hwmon_dir = os.path.join(dev, "hwmon")
        if os.path.isdir(hwmon_dir):
            for hm in sorted(os.listdir(hwmon_dir)):
                hpath = os.path.join(hwmon_dir, hm)
                for tf in ("temp1_input", "temp2_input"):
                    t_raw = _read_int(os.path.join(hpath, tf))
                    if t_raw and 5000 < t_raw < 115000:
                        temp_c = round(t_raw / 1000.0, 0)
                        break
                for pf in ("power1_average", "power1_input"):
                    p_raw = _read_int(os.path.join(hpath, pf))
                    if p_raw and p_raw > 0:
                        power_w = round(p_raw / 1000000.0, 1)
                        break
                break

        # On AMD APUs (e.g. Strix Point / Strix Halo), Vulkan allocates across both
        # BIOS-carved UMA (VRAM) and shared system memory (GTT). Report the effective
        # active budget without artificially doubling the total ceiling.
        active_used = vram_used + gtt_used
        vulkan_budget = max(gtt_tot, vram_tot, active_used)

        gpus.append({
            "kind": "amdgpu",
            "name": name,
            "util": float(busy),
            "sclk": sclk,
            "vram_used_gib": round(active_used / 1073741824.0, 2),
            "vram_total_gib": round(vulkan_budget / 1073741824.0, 2),
            "vram_pct": round(min(100.0, (active_used / vulkan_budget) * 100.0), 1) if vulkan_budget > 0 else 0.0,
            "uma_used_gib": round(vram_used / 1073741824.0, 2),
            "uma_total_gib": round(vram_tot / 1073741824.0, 2),
            "gtt_used_gib": round(gtt_used / 1073741824.0, 2),
            "gtt_total_gib": round(gtt_tot / 1073741824.0, 2),
            "temp_c": temp_c,
            "power_w": power_w,
            "models": models,
            "warmup_configured": bool(OLLAMA_URL and WARMUP_MODELS),
        })
    return gpus


def collect_gpu():
    models = _ollama_loaded_models()
    nv_gpus, nv_src, nv_err = _collect_nvidia_gpus(models)
    amd_gpus = _collect_amd_gpus(models)
    gpus = nv_gpus + amd_gpus

    sources = []
    if nv_src:
        sources.append(nv_src)
    if amd_gpus:
        sources.append("amdgpu sysfs")
    if OLLAMA_URL and gpus:
        sources.append("ollama")

    if gpus:
        visible = GPU_PANEL != "hide"
        return {
            "ok": True,
            "visible": visible,
            "source": " + ".join(sources),
            "gpus": gpus,
            "models": models,
            "ollama_configured": bool(OLLAMA_URL),
            "warmup_configured": bool(OLLAMA_URL and WARMUP_MODELS),
        }

    visible = True if GPU_PANEL == "always" else (False if GPU_PANEL == "hide" else bool(OLLAMA_URL))
    err = nv_err or "No NVIDIA (nvidia-smi) or AMD (amdgpu sysfs) GPU detected"
    return {"ok": False, "visible": visible, "source": "gpu", "gpus": [], "models": models, "error": err}


def _default_pbs_url():
    if PBS_URL:
        return PBS_URL
    u = urlparse(PVE_URL)
    host = u.hostname or NODE_NAME
    return f"https://{host}:8007"


def collect_services(gpu):
    ct_up = _lxc_running(INFERENCE_CT) if INFERENCE_CT else True
    any_amd = any(x.get("kind") == "amdgpu" for x in (gpu.get("gpus") or []))

    specs = []
    if OLLAMA_URL:
        ollama_name = OLLAMA_LABEL or ("Ollama (Vulkan iGPU)" if any_amd else "Ollama")
        specs.append((
            ollama_name,
            url_port_label(INFERENCE_CT, OLLAMA_URL),
            "/ollama",
            "ollama_svc",
            "Restart Ollama",
            lambda: ct_up and (api_up(f"{OLLAMA_URL}/api/tags") or url_tcp_up(OLLAMA_URL)),
        ))

    if OPENWEBUI_URL:
        specs.append((
            "Open WebUI",
            url_port_label(INFERENCE_CT, OPENWEBUI_URL),
            OPENWEBUI_URL,
            "ct_infer" if INFERENCE_CT else "",
            f"Reboot CT {INFERENCE_CT}" if INFERENCE_CT else "",
            lambda: api_up(OPENWEBUI_URL) or url_tcp_up(OPENWEBUI_URL),
        ))

    if STRATA_URL:
        specs.append((
            STRATA_LABEL,
            url_port_label(INFERENCE_CT, STRATA_URL),
            "/strata",
            "ct_infer" if INFERENCE_CT else "",
            f"Reboot CT {INFERENCE_CT}" if INFERENCE_CT else "",
            lambda: api_up(f"{STRATA_URL}/v1/models", STRATA_KEY) or url_tcp_up(STRATA_URL),
        ))

    if HERMES_URL:
        specs.append((
            "Hermes Gateway",
            url_port_label(HERMES_CT, HERMES_URL),
            "/hermes",
            "ct_hermes" if HERMES_CT else "",
            f"Reboot CT {HERMES_CT}" if HERMES_CT else "",
            lambda: api_up(f"{HERMES_URL}/v1/models", HERMES_KEY) or url_tcp_up(HERMES_URL),
        ))

    for es in EXTRA_SERVICES:
        es_ct = es["ct_id"]
        es_probe = es["probe_url"]
        specs.append((
            es["name"],
            es["sub"],
            es["url"],
            "",
            "",
            lambda ct=es_ct, pr=es_probe: (not ct or _lxc_running(ct)) and url_probe_up(pr),
        ))

    if svc_up("ttyd-ai-monitor.service") or url_tcp_up(TTYD_URL, timeout=0.25):
        specs.append((
            "ttyd AI Monitor",
            "host :7681",
            TTYD_URL,
            "ttyd",
            "Restart",
            lambda: svc_up("ttyd-ai-monitor.service"),
        ))

    pbs_active = svc_up("proxmox-backup-proxy.service")
    if PBS_URL or pbs_active:
        pbs_target_url = _default_pbs_url()
        specs.append((
            "Proxmox Backup Server",
            "host :8007",
            pbs_target_url,
            "",
            "",
            lambda a=pbs_active, u=pbs_target_url: a or url_probe_up(u),
        ))

    specs.append((
        "Proxmox VE",
        "host :8006",
        PVE_URL,
        "",
        "",
        lambda: svc_up("pveproxy.service"),
    ))

    if not specs:
        return []

    max_w = min(8, len(specs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
        checks = list(pool.map(lambda item: item[5](), specs))

    out = []
    for (name, sub, url, rst_id, rst_lbl, _), is_up in zip(specs, checks):
        out.append({
            "name": name,
            "sub": sub,
            "url": url,
            "up": bool(is_up),
            "restart_id": rst_id,
            "restart_label": rst_lbl,
        })
    return out


def _sample_once():
    h = collect_host()
    g = collect_guests()
    gpu = collect_gpu()
    svcs = collect_services(gpu)
    with _TELEM_LOCK:
        _TELEM_CACHE["host"] = h
        _TELEM_CACHE["services"] = svcs
        _TELEM_CACHE["guests"] = g
        _TELEM_CACHE["gpu"] = gpu
        _TELEM_CACHE["ts"] = time.monotonic()


def _sampler_loop():
    try:
        collect_host()
        collect_guests()
        time.sleep(0.25)
        _sample_once()
    except Exception:
        pass
    while True:
        time.sleep(2.5)
        try:
            _sample_once()
        except Exception:
            pass


def _ensure_sampler():
    global _SAMPLER_STARTED
    with _TELEM_LOCK:
        if _SAMPLER_STARTED:
            return
        _SAMPLER_STARTED = True
    threading.Thread(target=_sampler_loop, daemon=True).start()


def collect_telemetry():
    _ensure_sampler()
    for _ in range(25):
        with _TELEM_LOCK:
            if _TELEM_CACHE["ts"] > 0.0:
                return (
                    _TELEM_CACHE["host"],
                    _TELEM_CACHE["services"],
                    _TELEM_CACHE["guests"],
                    _TELEM_CACHE["gpu"],
                )
        time.sleep(0.1)
    with _TELEM_LOCK:
        return (
            _TELEM_CACHE["host"],
            _TELEM_CACHE["services"],
            _TELEM_CACHE["guests"],
            _TELEM_CACHE["gpu"],
        )


def ollama_inspect_page():
    combined = {}
    ok = False
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as r:
            combined["running_in_vram"] = json.loads(r.read().decode("utf-8", errors="replace")).get("models", [])
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            combined["installed_models"] = json.loads(r.read().decode("utf-8", errors="replace")).get("models", [])
        pretty = json.dumps(combined, indent=2)
        ok = True
    except Exception as e:
        pretty = str(e)
        ok = False
    return (
        INSPECT_TPL
        .replace("__NODE__", html.escape(NODE_NAME))
        .replace("__SLUG__", "ollama")
        .replace("__VER__", html.escape(APP_VERSION))
        .replace("__STATE_CLS__", "up" if ok else "down")
        .replace("__STATE_TXT__", "online" if ok else "error")
        .replace("__ENDPOINT__", html.escape(f"{OLLAMA_URL} (/api/ps + /api/tags)"))
        .replace("__BODY__", html.escape(pretty))
    )


def auth_inspect_page(slug, base_url, api_key):
    try:
        req = urllib.request.Request(f"{base_url}/v1/models")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=4) as r:
            raw = r.read().decode("utf-8", errors="replace")
        try:
            pretty = json.dumps(json.loads(raw), indent=2)
        except Exception:
            pretty = raw
        ok = True
    except Exception as e:
        pretty = str(e)
        ok = False
    return (
        INSPECT_TPL
        .replace("__NODE__", html.escape(NODE_NAME))
        .replace("__SLUG__", html.escape(slug))
        .replace("__VER__", html.escape(APP_VERSION))
        .replace("__STATE_CLS__", "up" if ok else "down")
        .replace("__STATE_TXT__", "online" if ok else "error")
        .replace("__ENDPOINT__", html.escape(f"{base_url}/v1/models"))
        .replace("__BODY__", html.escape(pretty))
    )


def _warmup_models_worker():
    if not OLLAMA_URL:
        return
    for model in WARMUP_MODELS:
        try:
            payload = json.dumps({"model": model, "prompt": "", "keep_alive": -1}).encode("utf-8")
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                r.read()
        except Exception:
            pass
    try:
        _sample_once()
    except Exception:
        pass


RESTART_TARGETS = {
    "ttyd": (["systemctl", "restart", "ttyd-ai-monitor.service"], True),
}
if OLLAMA_URL:
    if INFERENCE_CT:
        RESTART_TARGETS["ollama_svc"] = (
            ["/usr/sbin/pct", "exec", INFERENCE_CT, "--", "systemctl", "restart", "ollama"],
            True,
        )
    else:
        RESTART_TARGETS["ollama_svc"] = (["systemctl", "restart", "ollama"], True)
if INFERENCE_CT:
    RESTART_TARGETS["ct_infer"] = (
        ["/bin/sh", "-c", f"/usr/sbin/pct reboot {INFERENCE_CT} || /usr/sbin/pct start {INFERENCE_CT}"],
        False,
    )
if HERMES_CT:
    RESTART_TARGETS["ct_hermes"] = (
        ["/bin/sh", "-c", f"/usr/sbin/pct reboot {HERMES_CT} || /usr/sbin/pct start {HERMES_CT}"],
        False,
    )


def collect_status():
    host_info, services, guests, gpu = collect_telemetry()
    return {
        "version": APP_VERSION,
        "node": NODE_NAME,
        "host": host_info,
        "services": services,
        "guests": guests,
        "gpu": gpu,
    }


HTML = (
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__NODE__ — console</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 28px 20px; background: #111214; color: #d8dde6; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid #262930; }
  .brand { font: 600 15px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #eceff4; }
  .brand span { color: #7d8590; font-weight: 400; }
  .hw-sub { font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #8b949e; margin-top: 4px; }
  .meta { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #7d8590; }
  .host-strip { display: grid; grid-template-columns: repeat(4, 1fr); background: #181a1f; border: 1px solid #262930; border-radius: 4px; margin-bottom: 16px; }
  .h-cell { padding: 10px 14px; border-right: 1px solid #262930; display: flex; flex-direction: column; gap: 5px; }
  .h-cell:last-child { border-right: 0; }
  @media (max-width: 820px) {
    .host-strip { grid-template-columns: repeat(2, 1fr); }
    .h-cell:nth-child(2) { border-right: 0; }
    .h-cell:nth-child(1), .h-cell:nth-child(2) { border-bottom: 1px solid #262930; }
  }
  @media (max-width: 480px) {
    .host-strip { grid-template-columns: 1fr; }
    .h-cell { border-right: 0; border-bottom: 1px solid #262930; }
    .h-cell:last-child { border-bottom: 0; }
  }
  .h-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; text-transform: uppercase; letter-spacing: .04em; color: #7d8590; }
  .h-top small { text-transform: none; font-weight: 400; font-size: 11px; color: #7d8590; }
  .panel { background: #181a1f; border: 1px solid #262930; border-radius: 4px; overflow-x: auto; margin-bottom: 16px; }
  .panel-hd { display: flex; justify-content: space-between; align-items: center; padding: 9px 14px; border-bottom: 1px solid #262930; font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; text-transform: uppercase; letter-spacing: .05em; color: #8b949e; }
  .panel-hd span { text-transform: none; font-weight: 400; color: #7d8590; }
  table { width: 100%; border-collapse: collapse; }
  th { text-align: left; padding: 9px 14px; font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; text-transform: uppercase; letter-spacing: .05em; color: #7d8590; border-bottom: 1px solid #262930; }
  td { padding: 10px 14px; border-bottom: 1px solid #20232a; vertical-align: middle; }
  tr:last-child td { border-bottom: 0; }
  tbody tr:hover { background: #1d2027; }
  .st { display: inline-flex; align-items: center; gap: 7px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  .up { color: #8ddb8c; } .up .dot { background: #3fb950; }
  .down { color: #f47067; } .down .dot { background: #e5534b; }
  .svc { font-weight: 600; color: #eceff4; }
  .mono { font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #8b949e; }
  .tag { display: inline-block; font: 600 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; text-transform: uppercase; padding: 1px 5px; border-radius: 3px; border: 1px solid #323640; color: #8b949e; background: #14161a; }
  .act { text-align: right; white-space: nowrap; }
  .btn { display: inline-block; font: 500 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #d8dde6; background: #21242b; border: 1px solid #323640; border-radius: 4px; padding: 5px 10px; cursor: pointer; text-decoration: none; margin-left: 6px; }
  .btn:hover { background: #2a2e37; border-color: #464c59; color: #ffffff; }
  .btn:disabled { opacity: .5; cursor: wait; }
  .btn-stop { color: #f47067; border-color: #3d2628; }
  .btn-stop:hover { background: #2d1b1d; border-color: #6e363a; color: #ff938a; }
  .m-col { min-width: 132px; }
  .m-row { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #d8dde6; }
  .m-row small { color: #7d8590; font-size: 11px; }
  .bar-bg { height: 5px; background: #262930; border-radius: 2px; overflow: hidden; margin-top: 3px; }
  .bar-fill { height: 100%; border-radius: 2px; }
  .ok { background: #3fb950; }
  .warn { background: #d29922; }
  .crit { background: #e5534b; }
  .gpu-body { padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }
  .gpu-row { display: grid; grid-template-columns: minmax(220px, 1.3fr) repeat(2, minmax(180px, 1fr)); gap: 16px; align-items: center; }
  @media (max-width: 720px) { .gpu-row { grid-template-columns: 1fr; } }
  .gpu-name { font: 600 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #eceff4; }
  .gpu-spec { font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #8b949e; margin-top: 3px; }
  .models-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; padding-top: 9px; border-top: 1px solid #20232a; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #8b949e; }
  .models-list { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .m-pill { background: #14161a; border: 1px solid #2c313a; border-radius: 3px; padding: 2px 8px; color: #8ddb8c; }
  .empty { padding: 14px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #7d8590; }
  footer { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-top: 4px; font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #7d8590; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">__NODE__ <span>/ console</span> <span>v__VER__</span></div>
      <div class="hw-sub" id="hw-line">loading system hardware...</div>
    </div>
    <div class="meta">
      <span id="summary">--</span>
      <span id="clock">UTC --:--:-- / __TZ_LBL__ --:--:--</span>
      <button class="btn" onclick="refresh()">Refresh</button>
    </div>
  </header>

  <div class="host-strip">
    <div class="h-cell">
      <div class="h-top"><span>Host CPU</span><small id="h-cpu-temp">--</small></div>
      <div class="m-row"><span id="h-cpu-val">--</span><small id="h-cpu-topo">--</small></div>
      <div class="bar-bg"><div id="h-cpu-bar" class="bar-fill ok" style="width:0%"></div></div>
    </div>
    <div class="h-cell">
      <div class="h-top"><span>Load Avg</span><small>1m / 5m / 15m</small></div>
      <div class="m-row"><span id="h-load-val">--</span><small id="h-up-val">--</small></div>
      <div class="bar-bg"><div id="h-load-bar" class="bar-fill ok" style="width:0%"></div></div>
    </div>
    <div class="h-cell">
      <div class="h-top"><span>Host RAM</span><small id="h-swap-val">--</small></div>
      <div class="m-row"><span id="h-ram-val">--</span><small id="h-ram-pct">--</small></div>
      <div class="bar-bg"><div id="h-ram-bar" class="bar-fill ok" style="width:0%"></div></div>
    </div>
    <div class="h-cell">
      <div class="h-top"><span>Rootfs (/)</span><small id="h-disk-free">--</small></div>
      <div class="m-row"><span id="h-disk-val">--</span><small id="h-disk-pct">--</small></div>
      <div class="bar-bg"><div id="h-disk-bar" class="bar-fill ok" style="width:0%"></div></div>
    </div>
  </div>

  <div class="panel">
    <table>
      <thead>
        <tr>
          <th>State</th>
          <th>Service</th>
          <th>Target</th>
          <th>Endpoint</th>
          <th style="text-align:right">Actions</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>

  <div class="panel" id="gpu-panel">
    <div class="panel-hd"><b id="gpu-title" style="font-weight:600">GPU / VRAM</b> <span id="gpu-src">--</span></div>
    <div id="gpu-box" class="empty">loading...</div>
  </div>

  <div class="panel">
    <div class="panel-hd">LXC &amp; QEMU Guests <span id="guest-summary">--</span></div>
    <table>
      <thead>
        <tr>
          <th>Guest</th>
          <th>Type</th>
          <th>State</th>
          <th>CPU</th>
          <th>RAM</th>
          <th>Disk</th>
          <th style="text-align:right">Actions</th>
        </tr>
      </thead>
      <tbody id="guest-rows"></tbody>
    </table>
  </div>

  <footer>
    <span id="log">ready</span>
    <span>poll: 5s</span>
  </footer>
</div>
<script>
const LOCAL_TZ = "__TZ__";
const LOCAL_TZ_LBL = "__TZ_LBL__";

function esc(v){
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function barCls(pct){
  if (pct >= 90) return "crit";
  if (pct >= 75) return "warn";
  return "ok";
}
function clamp(v){
  return Math.max(0, Math.min(100, Number(v) || 0));
}
function fmtGib(v){
  const n = Number(v) || 0;
  return n < 10 ? n.toFixed(2) : n.toFixed(1);
}
function fmtCapGib(v){
  const n = Number(v) || 0;
  if (n <= 0) return "0";
  if (n >= 10 && Math.abs(n - Math.round(n)) < 0.05) return n.toFixed(0);
  return n.toFixed(1);
}
async function refresh(){
  const d = await (await fetch("/api/status", {cache: "no-store"})).json();

  if (d.host && d.host.sys_model) {
    const h = d.host;
    document.getElementById("hw-line").textContent = `${h.sys_model} · ${h.cpu_model} (${h.topo}) · kernel ${h.kernel}`;

    const hCpu = clamp(h.cpu_pct);
    document.getElementById("h-cpu-val").textContent = `${hCpu.toFixed(1)}%`;
    document.getElementById("h-cpu-temp").innerHTML = h.temp_c !== null ? `${h.temp_c.toFixed(0)}&deg;C` : "pkg";
    document.getElementById("h-cpu-topo").textContent = h.topo;
    const cBar = document.getElementById("h-cpu-bar");
    cBar.style.width = `${hCpu}%`;
    cBar.className = `bar-fill ${barCls(hCpu)}`;

    const ld = h.load || [0, 0, 0];
    const lPct = clamp(h.load_pct);
    document.getElementById("h-load-val").textContent = `${ld[0].toFixed(2)} ${ld[1].toFixed(2)} ${ld[2].toFixed(2)}`;
    document.getElementById("h-up-val").textContent = `up ${h.uptime}`;
    const lBar = document.getElementById("h-load-bar");
    lBar.style.width = `${lPct}%`;
    lBar.className = `bar-fill ${barCls(lPct)}`;

    const rPct = clamp(h.ram_pct);
    document.getElementById("h-ram-val").textContent = `${h.ram_used_gib.toFixed(1)} / ${h.ram_total_gib.toFixed(1)}G`;
    document.getElementById("h-ram-pct").textContent = `${rPct.toFixed(0)}%`;
    const arcTxt = h.zfs_arc_gib !== null && h.zfs_arc_gib !== undefined ? `ARC ${h.zfs_arc_gib}G` : (h.swap_total_gib > 0 ? `swap ${h.swap_used_gib.toFixed(1)}G` : "no swap");
    document.getElementById("h-swap-val").textContent = arcTxt;
    const rBar = document.getElementById("h-ram-bar");
    rBar.style.width = `${rPct}%`;
    rBar.className = `bar-fill ${barCls(rPct)}`;

    const dPct = clamp(h.disk_pct);
    document.getElementById("h-disk-val").textContent = `${h.disk_used_gib.toFixed(1)} / ${h.disk_total_gib.toFixed(0)}G`;
    document.getElementById("h-disk-pct").textContent = `${dPct.toFixed(0)}%`;
    document.getElementById("h-disk-free").textContent = `${h.disk_free_gib.toFixed(0)}G free`;
    const dBar = document.getElementById("h-disk-bar");
    dBar.style.width = `${dPct}%`;
    dBar.className = `bar-fill ${barCls(dPct)}`;
  }

  const tb = document.getElementById("rows");
  tb.innerHTML = "";
  let upCount = 0;
  for (const s of d.services) {
    if (s.up) upCount++;
    const tr = document.createElement("tr");
    const ext = s.url.startsWith("http");
    const targetAttr = ext ? ` target="_blank" rel="noopener"` : "";
    const openLbl = ext ? "Open &#8599;" : "Inspect";
    const rst = s.restart_id ? `<button class="btn" data-id="${esc(s.restart_id)}" data-label="${esc(s.restart_label)}" onclick="rstSvc(this)">${esc(s.restart_label)}</button>` : "";
    tr.innerHTML = `<td><span class="st ${s.up ? "up" : "down"}"><span class="dot"></span>${s.up ? "up" : "down"}</span></td><td class="svc">${esc(s.name)}</td><td class="mono">${esc(s.sub)}</td><td class="mono">${esc(s.url)}</td><td class="act"><a class="btn" href="${esc(s.url)}"${targetAttr}>${openLbl}</a>${rst}</td>`;
    tb.appendChild(tr);
  }

  const gpanel = document.getElementById("gpu-panel");
  const gbox = document.getElementById("gpu-box");
  const gsrc = document.getElementById("gpu-src");
  const gtitle = document.getElementById("gpu-title");
  const g = d.gpu || {};
  gpanel.style.display = (g.visible === false) ? "none" : "";
  gsrc.textContent = g.source || "gpu";
  if (g.ok && g.gpus && g.gpus.length) {
    const hasAmd = g.gpus.some(x => x.kind === "amdgpu");
    const hasOllama = Boolean(g.ollama_configured);
    if (hasAmd && hasOllama) {
      gtitle.textContent = "iGPU / Unified Memory & Resident Models";
    } else if (hasAmd) {
      gtitle.textContent = "iGPU / Unified Memory";
    } else if (hasOllama) {
      gtitle.textContent = "GPU / VRAM & Resident Models";
    } else {
      gtitle.textContent = "GPU / VRAM";
    }
    gbox.className = "gpu-body";
    const rowsHtml = g.gpus.map(x => {
      const u = clamp(x.util);
      const vp = clamp(x.vram_pct);
      const tempTxt = x.temp_c !== null && x.temp_c !== undefined ? `${x.temp_c.toFixed(0)}&deg;C` : "--";
      let pwrTxt = "";
      if (x.power_w !== null && x.power_w !== undefined) {
        pwrTxt = (x.power_lim_w !== null && x.power_lim_w !== undefined)
          ? ` &middot; ${x.power_w.toFixed(0)}/${x.power_lim_w.toFixed(0)}W`
          : ` &middot; ${x.power_w.toFixed(1)}W`;
      }
      const clkTxt = x.sclk ? ` &middot; ${esc(x.sclk)}` : "";
      const splitHtml = x.kind === "amdgpu"
        ? `<div class="gpu-spec">UMA ${x.uma_used_gib.toFixed(2)}/${x.uma_total_gib.toFixed(1)}G &middot; GTT ${x.gtt_used_gib.toFixed(2)}/${x.gtt_total_gib.toFixed(1)}G</div>`
        : "";
      const vramTxt = `${x.vram_used_gib.toFixed(2)} / ${x.vram_total_gib.toFixed(1)} GiB`;
      const memLbl = x.kind === "amdgpu" ? `Active GPU Mem (${vramTxt})` : `VRAM (${vramTxt})`;
      return `<div class="gpu-row"><div><div class="gpu-name">${esc(x.name)}</div><div class="gpu-spec">${tempTxt}${pwrTxt}${clkTxt}</div>${splitHtml}</div><div><div class="m-row"><span>GPU Core</span><small>${u.toFixed(0)}%</small></div><div class="bar-bg"><div class="bar-fill ${barCls(u)}" style="width:${u}%"></div></div></div><div><div class="m-row"><span>${memLbl}</span><small>${vp.toFixed(0)}%</small></div><div class="bar-bg"><div class="bar-fill ${barCls(vp)}" style="width:${vp}%"></div></div></div></div>`;
    }).join("");
    let modelsHtml = "";
    if (hasOllama) {
      const models = g.models || [];
      const pills = models.length
        ? models.map(m => `<span class="m-pill">${esc(m.name)} (${m.size_gib}G &middot; ${m.gpu_pct}% GPU &middot; ctx ${m.ctx})</span>`).join("")
        : `<span>none resident in VRAM</span>`;
      const warmBtn = g.warmup_configured
        ? `<button class="btn" onclick="warmupGpu(this)">Warmup GPU</button>`
        : "";
      modelsHtml = `<div class="models-bar"><div class="models-list"><span>Ollama resident:</span>${pills}</div><div>${warmBtn}</div></div>`;
    }
    gbox.innerHTML = rowsHtml + modelsHtml;
  } else {
    gtitle.textContent = "GPU / VRAM";
    gbox.className = "empty";
    gbox.textContent = g.error || "GPU telemetry unavailable";
  }

  const gtb = document.getElementById("guest-rows");
  gtb.innerHTML = "";
  const guests = d.guests || [];
  let runCount = 0;
  if (!guests.length) {
    gtb.innerHTML = `<tr><td colspan="7" class="empty">No LXC or QEMU guests found</td></tr>`;
  } else {
    for (const c of guests) {
      const up = c.status === "running";
      if (up) runCount++;
      const kind = c.kind || "lxc";
      const prefix = kind === "qemu" ? "VM" : "CT";
      const cpuPct = up ? clamp(c.cpu_pct) : 0;
      const ramPct = up ? clamp(c.ram_pct) : 0;
      const cores = c.cpus ? `${c.cpus}c` : "--";
      const cpuTxt = up ? `${cpuPct.toFixed(1)}%` : "--";
      const usedG = up ? fmtGib(c.mem_gib) : "0.00";
      const maxG = fmtCapGib(c.maxmem_gib);
      const ramTxt = c.maxmem_gib > 0 ? `${usedG}/${maxG}G` : `${usedG}G`;
      const ramPctTxt = up ? `${ramPct.toFixed(1)}%` : "--";

      const hasDiskUsed = c.disk_used_gib !== null && c.disk_used_gib !== undefined;
      const hasDiskTot = (Number(c.disk_total_gib) || 0) > 0;
      const diskPct = (c.disk_pct !== null && c.disk_pct !== undefined) ? clamp(c.disk_pct) : 0;
      const diskUsedTxt = hasDiskUsed ? fmtGib(c.disk_used_gib) : "--";
      const diskTotTxt = hasDiskTot ? fmtCapGib(c.disk_total_gib) : "--";
      const diskTxt = hasDiskTot ? `${diskUsedTxt}/${diskTotTxt}G` : (hasDiskUsed ? `${diskUsedTxt}G` : "--");
      const diskPctTxt = (c.disk_pct !== null && c.disk_pct !== undefined) ? `${diskPct.toFixed(1)}%` : "--";
      const diskFreeTip = (c.disk_free_gib !== null && c.disk_free_gib !== undefined) ? ` title="${fmtGib(c.disk_free_gib)} GiB free"` : "";

      const targetLbl = `${prefix} ${c.vmid} (${c.name})`;
      const openBtn = (up && c.url)
        ? `<a class="btn" href="${esc(c.url)}" target="_blank" rel="noopener">Open &#8599;</a>`
        : "";
      const btns = up
        ? `${openBtn}<button class="btn" data-kind="${esc(kind)}" data-vmid="${c.vmid}" data-act="reboot" data-label="${esc(targetLbl)}" onclick="guestAct(this)">Reboot</button><button class="btn btn-stop" data-kind="${esc(kind)}" data-vmid="${c.vmid}" data-act="stop" data-label="${esc(targetLbl)}" onclick="guestAct(this)">Stop</button>`
        : `<button class="btn" data-kind="${esc(kind)}" data-vmid="${c.vmid}" data-act="start" data-label="${esc(targetLbl)}" onclick="guestAct(this)">Start</button>`;
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><span class="st ${up ? "up" : "down"}"><span class="dot"></span><span class="svc">${prefix} ${c.vmid}</span></span> <span class="mono">${esc(c.name)}</span></td><td><span class="tag">${esc(kind)}</span></td><td class="mono">${esc(c.status)}</td><td class="m-col"><div class="m-row"><span>${cpuTxt}</span><small>${esc(cores)}</small></div><div class="bar-bg"><div class="bar-fill ${barCls(cpuPct)}" style="width:${cpuPct}%"></div></div></td><td class="m-col"><div class="m-row"><span>${ramTxt}</span><small>${ramPctTxt}</small></div><div class="bar-bg"><div class="bar-fill ${barCls(ramPct)}" style="width:${ramPct}%"></div></div></td><td class="m-col"${diskFreeTip}><div class="m-row"><span>${diskTxt}</span><small>${diskPctTxt}</small></div><div class="bar-bg"><div class="bar-fill ${barCls(diskPct)}" style="width:${diskPct}%"></div></div></td><td class="act">${btns}</td>`;
      gtb.appendChild(tr);
    }
  }

  document.getElementById("summary").textContent = `${upCount}/${d.services.length} svc · ${runCount}/${guests.length} guests`;
  document.getElementById("guest-summary").textContent = `${runCount} running / ${guests.length} total`;
  updateClock();
}
function stampNow(){
  const now = new Date();
  return `${fmtTz(now, "UTC")} UTC / ${fmtTz(now, LOCAL_TZ)} ${LOCAL_TZ_LBL}`;
}
async function warmupGpu(btn){
  btn.disabled = true;
  btn.textContent = "loading models...";
  document.getElementById("log").textContent = `[${stampNow()}] sent: Warmup GPU models`;
  await fetch("/api/warmup", {method: "POST"});
  setTimeout(refresh, 2000);
  setTimeout(refresh, 6000);
}
async function rstSvc(btn){
  const id = btn.dataset.id;
  const label = btn.dataset.label;
  if (!confirm("Confirm: " + label + "?")) return;
  btn.disabled = true;
  btn.textContent = "working...";
  document.getElementById("log").textContent = `[${stampNow()}] sent: ${label}`;
  await fetch("/api/restart/" + id, {method: "POST"});
  setTimeout(refresh, 1500);
  setTimeout(refresh, 3500);
}
async function guestAct(btn){
  const kind = btn.dataset.kind;
  const vmid = btn.dataset.vmid;
  const act = btn.dataset.act;
  const label = btn.dataset.label;
  if (!confirm(`Confirm ${act.toUpperCase()} on ${label}?`)) return;
  btn.disabled = true;
  btn.textContent = "working...";
  document.getElementById("log").textContent = `[${stampNow()}] sent: ${act} ${label}`;
  await fetch(`/api/guest/${kind}/${vmid}/${act}`, {method: "POST"});
  setTimeout(refresh, 1500);
  setTimeout(refresh, 3500);
}
function fmtTz(d, tz){
  return new Intl.DateTimeFormat("en-GB", {timeZone: tz, hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23"}).format(d);
}
function updateClock(){
  const now = new Date();
  document.getElementById("clock").textContent = `UTC ${fmtTz(now, "UTC")} / ${LOCAL_TZ_LBL} ${fmtTz(now, LOCAL_TZ)}`;
}
updateClock();
setInterval(updateClock, 1000);
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""
    .replace("__NODE__", html.escape(NODE_NAME))
    .replace("__VER__", html.escape(APP_VERSION))
    .replace("__TZ__", html.escape(LOCAL_TZ))
    .replace("__TZ_LBL__", html.escape(LOCAL_TZ_LABEL))
)


class H(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
        elif self.path == "/ollama" and OLLAMA_URL:
            b = ollama_inspect_page().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
        elif self.path == "/hermes" and HERMES_URL:
            b = auth_inspect_page("hermes", HERMES_URL, HERMES_KEY).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
        elif self.path == "/strata" and STRATA_URL:
            b = auth_inspect_page("strata", STRATA_URL, STRATA_KEY).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
        elif self.path == "/api/status":
            b = json.dumps(collect_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/warmup":
            threading.Thread(target=_warmup_models_worker, daemon=True).start()
            b = json.dumps({"ok": True, "models": WARMUP_MODELS}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return

        target = None
        if self.path == "/api/restart-ttyd":
            target = "ttyd"
        elif self.path.startswith("/api/restart/"):
            target = self.path.split("/api/restart/", 1)[1]
        if target in RESTART_TARGETS:
            cmd, blocking = RESTART_TARGETS[target]
            if blocking:
                subprocess.run(cmd, check=False, timeout=15)
                threading.Thread(target=_sample_once, daemon=True).start()
            else:
                def _run_rst():
                    subprocess.run(cmd, check=False, timeout=60)
                    try:
                        _sample_once()
                    except Exception:
                        pass

                threading.Thread(target=_run_rst, daemon=True).start()
            b = json.dumps({"ok": True, "target": target}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return

        if self.path.startswith("/api/guest/"):
            parts = self.path.split("/")
            if len(parts) == 6:
                _, _, _, kind, vmid, act = parts
                if kind in ("lxc", "qemu") and vmid.isdigit() and act in ("start", "reboot", "stop", "shutdown"):
                    bin_cmd = "/usr/sbin/pct" if kind == "lxc" else "/usr/sbin/qm"

                    def _run_guest_act():
                        subprocess.run([bin_cmd, act, vmid], check=False, timeout=60)
                        try:
                            _sample_once()
                        except Exception:
                            pass

                    threading.Thread(target=_run_guest_act, daemon=True).start()
                    b = json.dumps({"ok": True, "kind": kind, "vmid": int(vmid), "action": act}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return

        self.send_response(404)
        self.end_headers()

    def log_message(self, *args):
        return


if __name__ == "__main__":
    if "--version" in sys.argv:
        print(f"ai-console-web v{APP_VERSION}")
        sys.exit(0)
    print(f"ai-console-web v{APP_VERSION} listening on {HOST}:{PORT}", flush=True)
    _ensure_sampler()
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
