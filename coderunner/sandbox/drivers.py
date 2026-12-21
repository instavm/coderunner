"""Drivers for the platform's isolation tool: Apple `container` on macOS, Docker elsewhere (optionally with
gVisor's runsc). Each starts, stops and locates the sandbox VM."""

from __future__ import annotations

import ipaddress
import json
import os
import pathlib
import platform
import shutil
import subprocess
import time
from typing import Any

from ..core.config import Config

# The daemon checks the browser mode synchronously before serving the app.
STATUS_TIMEOUT = 3


def _run(args: list[str], timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def _find_ipv4(node: Any, keys=("gateway",)) -> str | None:
    """Search inspect JSON for a gateway address; formats differ across versions."""
    if isinstance(node, dict):
        for key, value in node.items():
            if any(k in key.lower() for k in keys) and isinstance(value, str):
                candidate = value.split("/")[0]
                try:
                    if ipaddress.ip_address(candidate).version == 4:
                        return candidate
                except ValueError:
                    pass
        for value in node.values():
            found = _find_ipv4(value, keys)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_ipv4(value, keys)
            if found:
                return found
    return None


class Driver:
    name = "none"

    def __init__(self, config: Config):
        self.config = config
        self.container = config.get("sandbox.name", "coderunner")

    def available(self) -> bool:
        return False

    def status(self) -> str:
        return "unavailable"

    def start(self) -> bool:
        return False

    def stop(self) -> bool:
        return False

    def delete(self) -> bool:
        """Remove the sandbox and its filesystem; the installer creates it again."""
        return False

    def exec_argv(self, command: list[str], tty: bool) -> list[str] | None:
        """The command line that runs `command` inside the sandbox, or None without one."""
        return None

    def run_in(self, command: list[str], timeout: float = 30, stdin: bytes | None = None) -> tuple[int | None, str]:
        """`command` run inside the sandbox: its exit status and output, or None and why it could not be run."""
        argv = self.exec_argv(command, tty=False)
        if argv is None:
            return None, "no sandbox"
        try:
            done = subprocess.run(argv, input=stdin or b"", capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return None, str(exc)
        return done.returncode, (done.stdout + done.stderr).decode(errors="replace")

    def disk_bytes(self) -> int | None:
        """What the VM's disk takes on this computer's disk, or None where that is not measured here."""
        return None

    def image_bytes(self, image: str) -> int | None:
        """About what a new VM's disk from `image` takes when created, or None when unknown."""
        return None

    def restart_service(self) -> bool:
        """Restart the platform's container service itself, for a VM that is listed as running but takes no
        commands. Only where that is ours to do (Apple `container`); False elsewhere."""
        return False

    def logs_argv(self, follow: bool) -> list[str] | None:
        return None

    def settings(self) -> dict:
        """What the installer was given when it created the sandbox, so a reset can keep it: cpus, memory,
        profile, network, mounts under /workspace, the image, and the CodeRunner home whose assets are mounted."""
        return {}

    def gateway_address(self) -> str:
        """Host address the sandbox uses to reach the gateway."""
        return "127.0.0.1"

    def default_url(self) -> str:
        return "http://127.0.0.1:8222"


def _allocated(path: pathlib.Path) -> int:
    """Bytes a file really takes on disk: the VM's disk file is sparse, hundreds of GB on paper."""
    return os.stat(path).st_blocks * 512


class AppleDriver(Driver):
    name = "apple"
    # Where Apple's container service keeps VMs (containers/<name>/rootfs.ext4) and unpacked images (snapshots/).
    root = pathlib.Path.home() / "Library" / "Application Support" / "com.apple.container"
    UNPACKED = 3                    # an image's compressed layers unpack to about three times their size

    def available(self) -> bool:
        return platform.system() == "Darwin" and shutil.which("container") is not None

    def _inspect(self, *, timeout: float = 60) -> dict | None:
        result = _run(["container", "inspect", self.container], timeout=timeout)
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            return None
        return data[0] if isinstance(data, list) and data else None

    def status(self) -> str:
        deadline = time.monotonic() + STATUS_TIMEOUT
        try:
            info = self._inspect(timeout=STATUS_TIMEOUT)
            if info is None:
                # A stopped service also makes inspect fail. Share the startup deadline
                # across both probes so a slow service never looks like a missing VM.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "unknown"
                return "missing" if self._service_running(timeout=remaining) else "service-stopped"
        except subprocess.TimeoutExpired:
            return "unknown"
        status = info.get("status", "unknown")
        # container 1.5 reports {"state": "running", "networks": [...]}, earlier versions a plain string.
        return str(status.get("state", "unknown") if isinstance(status, dict) else status)

    def _service_running(self, *, timeout: float = 20) -> bool:
        return _run(["container", "system", "status"], timeout=timeout).returncode == 0

    def _ensure_service(self) -> bool:
        return self._service_running() or _run(
            ["container", "system", "start", "--disable-kernel-install", "--timeout", "60"],
            timeout=90).returncode == 0

    def start(self) -> bool:
        if not self._ensure_service():
            return False
        return _run(["container", "start", self.container], timeout=180).returncode == 0

    def stop(self) -> bool:
        return _run(["container", "stop", self.container], timeout=120).returncode == 0

    def restart_service(self) -> bool:
        # After the Mac's disk filled, `container list` said running while exec, stop and kill all answered "container
        # is not running"; stopping and starting the service brought the VM back with its disk intact.
        # The service is the owner's too: with any other container running it is left alone.
        if self._others_running():
            return False
        try:
            _run(["container", "system", "stop"], timeout=120)
        except subprocess.SubprocessError:
            pass
        return _run(["container", "system", "start", "--disable-kernel-install", "--timeout", "60"],
                    timeout=90).returncode == 0

    def _others_running(self) -> bool:
        """Whether a container other than ours is running (or the list cannot be read, which counts as yes)."""
        try:
            listed = _run(["container", "list", "--format", "json"], timeout=30)
            running = json.loads(listed.stdout or "[]") if listed.returncode == 0 else None
        except (subprocess.SubprocessError, ValueError):
            running = None
        if not isinstance(running, list):
            return True
        return any((c.get("configuration") or {}).get("id") != self.container for c in running)

    def delete(self) -> bool:
        # With the service stopped (after a restart) nothing can be deleted, nor told apart from missing.
        if not self._ensure_service():
            return False
        if _run(["container", "inspect", self.container]).returncode != 0:
            return True
        return _run(["container", "delete", "--force", self.container], timeout=120).returncode == 0

    def exec_argv(self, command: list[str], tty: bool) -> list[str]:
        return ["container", "exec", "-it" if tty else "-i", self.container, *command]

    def logs_argv(self, follow: bool) -> list[str]:
        return ["container", "logs", *(["--follow"] if follow else []), self.container]

    def disk_bytes(self) -> int | None:
        # The VM's root disk only grows on the Mac: blocks freed inside are not given back (fstrim is refused).
        try:
            return _allocated(self.root / "containers" / self.container / "rootfs.ext4")
        except OSError:
            return None

    def image_bytes(self, image: str) -> int | None:
        try:
            listed = _run(["container", "image", "list", "--format", "json"], timeout=30)
            images = json.loads(listed.stdout or "[]") if listed.returncode == 0 else []
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        want = image.removeprefix("docker.io/library/")
        arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
        for entry in images if isinstance(images, list) else []:
            name = str((entry.get("configuration") or {}).get("name") or "").removeprefix("docker.io/library/")
            if name != want:
                continue
            for variant in entry.get("variants") or []:
                found = variant.get("platform") or {}
                if found.get("os") != "linux" or found.get("architecture") != arch:
                    continue
                snapshot = self.root / "snapshots" / str(variant.get("digest", "")).split(":")[-1]
                if snapshot.is_dir():
                    return sum(_allocated(pathlib.Path(top) / file) for top, _, files in os.walk(snapshot)
                               for file in files)
                return int(variant.get("size") or 0) * self.UNPACKED or None
        return None

    def settings(self) -> dict:
        info = self._inspect()
        if not info:
            return {}
        conf = info.get("configuration") or {}
        res = conf.get("resources") or {}
        env = dict(e.split("=", 1) for e in (conf.get("initProcess") or {}).get("environment", []) if "=" in e)
        networks = {"coderunner-offline": "none", "coderunner-egress": "proxy"}
        mounts = [(m.get("source", ""), m.get("destination", ""), "ro" not in (m.get("options") or []))
                  for m in conf.get("mounts") or []]
        image = ((conf.get("image") or {}).get("reference") or "").removeprefix("docker.io/library/")
        return _settings(res.get("cpus"), res.get("memoryInBytes"), env.get("CODERUNNER_PROFILE"),
                         networks.get(((conf.get("networks") or [{}])[0]).get("network"), "default"), mounts, image)

    def network(self) -> str:
        info = self._inspect() or {}
        networks = (info.get("configuration") or {}).get("networks") or []
        return networks[0].get("network", "default") if networks else "default"

    def gateway_address(self) -> str:
        result = _run(["container", "network", "inspect", self.network()])
        if result.returncode == 0:
            try:
                found = _find_ipv4(json.loads(result.stdout))
            except json.JSONDecodeError:
                found = None
            if found:
                return found
        return "192.168.64.1"

    def default_url(self) -> str:
        if self.config.get("sandbox.network") in ("none", "proxy"):
            return "http://127.0.0.1:8222"
        return "http://coderunner.local:8222"


class DockerDriver(Driver):
    name = "docker"

    def available(self) -> bool:
        return shutil.which("docker") is not None and _run(["docker", "info"], timeout=20).returncode == 0

    def status(self) -> str:
        # This runs synchronously during app startup. A stopped or wedged Docker
        # service must not consume the full command timeout or look like a missing VM.
        try:
            result = _run(["docker", "inspect", "-f", "{{.State.Status}}", self.container], timeout=STATUS_TIMEOUT)
        except subprocess.TimeoutExpired:
            return "unknown"
        return result.stdout.strip() if result.returncode == 0 else "missing"

    def start(self) -> bool:
        return _run(["docker", "start", self.container], timeout=180).returncode == 0

    def stop(self) -> bool:
        return _run(["docker", "stop", self.container], timeout=120).returncode == 0

    def delete(self) -> bool:
        return _run(["docker", "rm", "--force", self.container], timeout=120).returncode == 0

    def exec_argv(self, command: list[str], tty: bool) -> list[str]:
        return ["docker", "exec", "-it" if tty else "-i", self.container, *command]

    def logs_argv(self, follow: bool) -> list[str]:
        return ["docker", "logs", *(["--follow"] if follow else []), self.container]

    def settings(self) -> dict:
        result = _run(["docker", "inspect", self.container])
        try:
            info = json.loads(result.stdout)[0] if result.returncode == 0 else None
        except (json.JSONDecodeError, IndexError):
            info = None
        if not info:
            return {}
        host = info.get("HostConfig") or {}
        env = dict(e.split("=", 1) for e in (info.get("Config") or {}).get("Env") or [] if "=" in e)
        mounts = [(m.get("Source", ""), m.get("Destination", ""), bool(m.get("RW"))) for m in info.get("Mounts") or []]
        cpus = host.get("NanoCpus") and host["NanoCpus"] // 1_000_000_000
        return _settings(cpus, host.get("Memory"), env.get("CODERUNNER_PROFILE"), "default", mounts,
                         (info.get("Config") or {}).get("Image"))

    def gateway_address(self) -> str:
        # Docker Desktop (macOS/Windows) routes host.docker.internal to host
        # loopback, so the gateway listens there. On Linux the container reaches
        # the host through its bridge gateway.
        if platform.system() != "Linux":
            return "127.0.0.1"
        result = _run(["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.Gateway}} {{end}}",
                       self.container])
        for value in result.stdout.split():
            try:
                if ipaddress.ip_address(value).version == 4:
                    return value
            except ValueError:
                continue
        return "172.17.0.1"


def _settings(cpus, memory_bytes, profile, network, mounts, image=None) -> dict:
    out: dict = {"network": network, "mounts": [], "home": None}
    if image:
        out["image"] = image
    if cpus:
        out["cpus"] = str(cpus)
    if memory_bytes:
        gib, mib = divmod(int(memory_bytes), 1 << 30)
        out["memory"] = f"{gib}g" if not mib else f"{int(memory_bytes) >> 20}m"
    if profile in ("lite", "full"):
        out["profile"] = profile
    for source, dest, rw in mounts:
        if dest == "/workspace" or dest.startswith("/workspace/"):
            out["mounts"].append(f"{source}:{dest}" + (":rw" if rw else ""))
        elif dest == "/app/uploads/outputs" and source.endswith("/assets/outputs"):
            out["home"] = source[:-len("/assets/outputs")]
    return out


def driver_for(config: Config) -> Driver:
    choice = config.get("sandbox.driver", "auto")
    candidates = {"apple": AppleDriver, "docker": DockerDriver}
    if choice in candidates:
        return candidates[choice](config)
    if choice == "none":                      # search mode: no sandbox was installed
        return Driver(config)
    for cls in (AppleDriver, DockerDriver):
        driver = cls(config)
        if driver.available():
            return driver
    return Driver(config)
