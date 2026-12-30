#!/usr/bin/env python3
"""Targeted AMD GPU sysfs VRAM reader and continuous peak sampler."""
import glob
import os
import threading
import time
from pathlib import Path


def list_amd_vram_cards(sysfs_root: Path | None = None) -> list[tuple[str, Path, int]]:
    """Return [(card_name, mem_info_vram_used_path, vram_total_bytes), ...] for discrete (>1 GiB) GPUs."""
    pattern = (
        str(sysfs_root / "card*" / "device" / "mem_info_vram_used")
        if sysfs_root is not None
        else "/sys/class/drm/card*/device/mem_info_vram_used"
    )
    cards: list[tuple[str, Path, int]] = []
    for raw in sorted(glob.glob(pattern)):
        p = Path(raw)
        dev = p.parent
        card_name = dev.parent.name
        try:
            tot = int((dev / "mem_info_vram_total").read_text().strip())
        except (OSError, ValueError):
            continue
        if tot <= (1 << 30):
            continue
        vendor_p = dev / "vendor"
        if vendor_p.is_file():
            try:
                vendor = vendor_p.read_text().strip().lower()
                if vendor and vendor != "0x1002":
                    continue
            except OSError:
                pass
        cards.append((card_name, p, tot))
    return cards


def select_gpu_card(card_spec: str | None = None, sysfs_root: Path | None = None) -> tuple[str, Path] | None:
    """Resolve the single target GPU's (card_name, mem_info_vram_used_path).

    Precedence:
      1. Explicit `card_spec` or `GPU_CARD` env var (e.g. `card1` or `1`, or index into AMD cards).
      2. First visible index from `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.
      3. First discrete (>1 GiB) AMD GPU card found in sysfs.
    Returns None if no matching sysfs VRAM counter is readable.
    """
    cards = list_amd_vram_cards(sysfs_root=sysfs_root)
    if not cards:
        return None
    spec = (card_spec if card_spec is not None else os.environ.get("GPU_CARD", "")).strip()
    if spec:
        for name, path, _ in cards:
            if spec == name or (spec.isdigit() and f"card{spec}" == name):
                return name, path
        if spec.isdigit():
            idx = int(spec)
            if 0 <= idx < len(cards):
                return cards[idx][0], cards[idx][1]
        return None

    vis = os.environ.get("ROCR_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES") or ""
    first_vis = vis.split(",")[0].strip()
    if first_vis.isdigit():
        idx = int(first_vis)
        if 0 <= idx < len(cards):
            return cards[idx][0], cards[idx][1]

    return cards[0][0], cards[0][1]


def read_vram_gib(
    card: tuple[str, Path] | None = None,
    *,
    card_spec: str | None = None,
    require: bool = False,
    sysfs_root: Path | None = None,
) -> float | None:
    """Read current VRAM usage (GiB) of the target GPU.

    Returns None when sysfs is unavailable unless `require=True`, in which case RuntimeError is raised.
    """
    resolved = card if card is not None else select_gpu_card(card_spec, sysfs_root=sysfs_root)
    if resolved is None:
        if require:
            raise RuntimeError("Target GPU sysfs VRAM counter not found (set GPU_CARD=cardN)")
        return None
    name, path = resolved
    try:
        used = int(path.read_text().strip()) / (1024 ** 3)
        return round(used, 3)
    except (OSError, ValueError) as e:
        if require:
            raise RuntimeError(f"Failed to read sysfs VRAM counter for {name} ({path}): {e}") from e
        return None


class VramSampler:
    """Continuously samples a single target GPU's sysfs VRAM counter on a background thread."""

    def __init__(
        self,
        card_spec: str | None = None,
        *,
        interval_s: float = 0.1,
        require: bool = False,
        sysfs_root: Path | None = None,
    ) -> None:
        self.card = select_gpu_card(card_spec, sysfs_root=sysfs_root)
        self.interval_s = interval_s
        self.require = require
        self.card_name: str | None = self.card[0] if self.card else None
        self.before_gib: float | None = None
        self.peak_gib: float | None = None
        self.after_gib: float | None = None
        self.samples: int = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_now(self) -> float | None:
        val = read_vram_gib(self.card, require=self.require)
        if val is not None:
            with self._lock:
                self.samples += 1
                if self.peak_gib is None or val > self.peak_gib:
                    self.peak_gib = val
        return val

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                val = read_vram_gib(self.card, require=False)
            except RuntimeError:
                val = None
            if val is not None:
                with self._lock:
                    self.samples += 1
                    if self.peak_gib is None or val > self.peak_gib:
                        self.peak_gib = val

    def start(self) -> "VramSampler":
        self.before_gib = self.sample_now()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vram-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "VramSampler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.after_gib = self.sample_now()
        return self

    def __enter__(self) -> "VramSampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _selftest() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="vram-mon-test-") as td:
        root = Path(td)
        # Missing sysfs must return None when optional, and raise when require=True.
        assert read_vram_gib(sysfs_root=root, require=False) is None
        raised = False
        try:
            read_vram_gib(sysfs_root=root, require=True)
        except RuntimeError:
            raised = True
        assert raised, "require=True must fail closed when sysfs is absent"

        # Two mock AMD GPUs: card0 (5 GiB used) and card1 (13 GiB used).
        for cname, used_g, tot_g in (("card0", 5, 16), ("card1", 13, 32)):
            dev = root / cname / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text("0x1002\n")
            (dev / "mem_info_vram_total").write_text(str(tot_g * (1024 ** 3)) + "\n")
            (dev / "mem_info_vram_used").write_text(str(used_g * (1024 ** 3)) + "\n")

        assert select_gpu_card("card0", sysfs_root=root)[0] == "card0"
        assert select_gpu_card("card1", sysfs_root=root)[0] == "card1"
        assert select_gpu_card("card99", sysfs_root=root) is None
        assert read_vram_gib(card_spec="card0", sysfs_root=root, require=True) == 5.0
        assert read_vram_gib(card_spec="card1", sysfs_root=root, require=True) == 13.0

        # Verify continuous sampler captures transient spike higher than final after_gib.
        used_p = root / "card1" / "device" / "mem_info_vram_used"
        with VramSampler("card1", interval_s=0.02, require=True, sysfs_root=root) as mon:
            used_p.write_text(str(15 * (1024 ** 3)) + "\n")
            time.sleep(0.08)
            used_p.write_text(str(12 * (1024 ** 3)) + "\n")
        assert mon.before_gib == 13.0
        assert mon.peak_gib == 15.0
        assert mon.after_gib == 12.0
        assert mon.samples >= 3
    print("VRAM_MONITOR SELFTEST OK")


if __name__ == "__main__":
    _selftest()
