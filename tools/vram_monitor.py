#!/usr/bin/env python3
"""Targeted AMD GPU sysfs VRAM reader and continuous byte-exact peak sampler."""
from decimal import Decimal
import glob
import os
import threading
import time
from pathlib import Path

GIB_BYTES = 1024 ** 3


def gib_to_bytes(gib: float) -> int:
    return int(Decimal(str(gib)) * GIB_BYTES)


def bytes_to_gib(nbytes: int | None) -> float | None:
    if nbytes is None:
        return None
    return round(nbytes / GIB_BYTES, 3)


def exceeds_vram_limit(used_bytes: int, max_vram_gib: float) -> bool:
    """Byte-exact comparison so e.g. (14 GiB + 1 byte) fails a 14.0 GiB ceiling."""
    return used_bytes > gib_to_bytes(max_vram_gib)


def list_amd_vram_cards(sysfs_root: Path | None = None) -> list[tuple[str, Path, int]]:
    """Return [(card_name, mem_info_vram_used_path, vram_total_bytes), ...] for discrete (>1 GiB) AMD GPUs."""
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
        if tot <= GIB_BYTES:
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


def select_gpu_card(
    card_spec: str | None = None,
    *,
    require: bool = False,
    sysfs_root: Path | None = None,
) -> tuple[str, Path] | None:
    """Resolve the single target GPU's (card_name, mem_info_vram_used_path).

    - If `card_spec` or `GPU_CARD` is explicitly given, it must match a real DRM card name (e.g. `card1` or `1`);
      an unknown card never falls back to another GPU.
    - If no explicit card is given and exactly one discrete AMD GPU is present, it is selected automatically.
    - If multiple discrete AMD GPUs are present without an explicit card specification, mapping between
      ROCR_VISIBLE_DEVICES and DRM cardN is ambiguous, so explicit `--gpu-card` / `GPU_CARD` is required
      (raises when `require=True`, returns None when `require=False`).
    """
    cards = list_amd_vram_cards(sysfs_root=sysfs_root)
    spec = (card_spec if card_spec is not None else os.environ.get("GPU_CARD", "")).strip()
    if not cards:
        if require:
            raise RuntimeError("No AMD GPU sysfs VRAM counter found under /sys/class/drm")
        return None
    if spec:
        for name, path, _ in cards:
            if spec == name or (spec.isdigit() and f"card{spec}" == name):
                return name, path
        if require:
            avail = ", ".join(c[0] for c in cards)
            raise RuntimeError(f"Requested GPU card {spec!r} not found (available: {avail})")
        return None

    if len(cards) == 1:
        return cards[0][0], cards[0][1]

    avail = ", ".join(c[0] for c in cards)
    if require:
        raise RuntimeError(
            f"Multiple AMD GPUs detected ({avail}); specify --gpu-card / GPU_CARD explicitly"
        )
    return None


def _read_path_bytes(name: str, path: Path) -> int:
    val = int(path.read_text().strip())
    if val < 0:
        raise ValueError(f"negative VRAM counter ({val}) for {name}")
    return val


def read_vram_bytes(
    card: tuple[str, Path] | None = None,
    *,
    card_spec: str | None = None,
    require: bool = False,
    sysfs_root: Path | None = None,
) -> int | None:
    """Read current VRAM usage in exact bytes for the target GPU."""
    resolved = card if card is not None else select_gpu_card(card_spec, require=require, sysfs_root=sysfs_root)
    if resolved is None:
        if require:
            raise RuntimeError("Target GPU sysfs VRAM counter unavailable")
        return None
    name, path = resolved
    try:
        return _read_path_bytes(name, path)
    except (OSError, ValueError) as e:
        if require:
            raise RuntimeError(f"Failed to read sysfs VRAM counter for {name} ({path}): {e}") from e
        return None


def read_vram_gib(
    card: tuple[str, Path] | None = None,
    *,
    card_spec: str | None = None,
    require: bool = False,
    sysfs_root: Path | None = None,
) -> float | None:
    return bytes_to_gib(
        read_vram_bytes(card, card_spec=card_spec, require=require, sysfs_root=sysfs_root)
    )


class VramSampler:
    """Continuously samples a single target GPU's sysfs VRAM counter in exact bytes."""

    def __init__(
        self,
        card_spec: str | None = None,
        *,
        interval_s: float = 0.1,
        require: bool = False,
        sysfs_root: Path | None = None,
    ) -> None:
        self.interval_s = interval_s
        self.require = require
        self.card = select_gpu_card(card_spec, require=require, sysfs_root=sysfs_root)
        self.card_name: str | None = self.card[0] if self.card else None
        self.before_bytes: int | None = None
        self.peak_bytes: int | None = None
        self.after_bytes: int | None = None
        self.samples: int = 0
        self.read_errors: int = 0
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def before_gib(self) -> float | None:
        return bytes_to_gib(self.before_bytes)

    @property
    def peak_gib(self) -> float | None:
        return bytes_to_gib(self.peak_bytes)

    @property
    def after_gib(self) -> float | None:
        return bytes_to_gib(self.after_bytes)

    def _read_fixed_card(self) -> int | None:
        # Never re-resolve self.card here: an unresolved card stays unresolved.
        if self.card is None:
            return None
        name, path = self.card
        try:
            val = _read_path_bytes(name, path)
        except (OSError, ValueError) as e:
            with self._lock:
                self.read_errors += 1
                self.last_error = f"{name} ({path}): {e}"
            return None
        with self._lock:
            self.samples += 1
            if self.peak_bytes is None or val > self.peak_bytes:
                self.peak_bytes = val
        return val

    def sample_now_bytes(self) -> int | None:
        if self.card is None:
            if self.require:
                raise RuntimeError("Target GPU sysfs VRAM counter unavailable")
            return None
        val = self._read_fixed_card()
        if val is None and self.require:
            raise RuntimeError(f"Failed to read sysfs VRAM counter: {self.last_error}")
        return val

    def sample_now(self) -> float | None:
        return bytes_to_gib(self.sample_now_bytes())

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._read_fixed_card()

    def start(self) -> "VramSampler":
        if self.card is None:
            if self.require:
                raise RuntimeError("Target GPU sysfs VRAM counter unavailable")
            return self
        self.before_bytes = self.sample_now_bytes()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vram-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "VramSampler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.card is not None:
            self.after_bytes = self._read_fixed_card()
        if self.require:
            if self.card is None or self.peak_bytes is None or self.after_bytes is None:
                raise RuntimeError(f"VRAM sampling incomplete ({self.last_error or 'no samples'})")
            if self.read_errors > 0:
                raise RuntimeError(
                    f"VRAM counter read failed {self.read_errors} time(s) during sampling ({self.last_error})"
                )
        return self

    def __enter__(self) -> "VramSampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _selftest() -> None:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="vram-mon-test-") as td:
        root = Path(td)
        # 1) Missing sysfs: optional -> None, required -> raises.
        assert read_vram_bytes(sysfs_root=root, require=False) is None
        raised = False
        try:
            read_vram_bytes(sysfs_root=root, require=True)
        except RuntimeError:
            raised = True
        assert raised, "require=True must fail closed when sysfs is absent"

        # 2) Two mock AMD GPUs: card0 (5 GiB used) and card1 (13 GiB used).
        for cname, used_g, tot_g in (("card0", 5, 16), ("card1", 13, 32)):
            dev = root / cname / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text("0x1002\n")
            (dev / "mem_info_vram_total").write_text(str(tot_g * GIB_BYTES) + "\n")
            (dev / "mem_info_vram_used").write_text(str(used_g * GIB_BYTES) + "\n")

        # Ambiguous multi-GPU without explicit card must not silently guess when require=True.
        ambig_raised = False
        try:
            VramSampler(None, require=True, sysfs_root=root)
        except RuntimeError:
            ambig_raised = True
        assert ambig_raised, "Multi-GPU without explicit card must raise when require=True"
        assert VramSampler(None, require=False, sysfs_root=root).card is None

        # Unknown explicit card must NEVER fall back to default GPU.
        bad_raised = False
        try:
            VramSampler("card99", require=True, sysfs_root=root)
        except RuntimeError:
            bad_raised = True
        assert bad_raised, "Unknown card99 must raise when require=True"
        opt_bad = VramSampler("card99", require=False, sysfs_root=root)
        assert opt_bad.card is None and opt_bad.card_name is None
        opt_bad.start()
        assert opt_bad.sample_now_bytes() is None and opt_bad.peak_bytes is None
        opt_bad.stop()
        assert opt_bad.after_bytes is None

        # Explicit card selection works cleanly.
        assert read_vram_gib(card_spec="card0", sysfs_root=root, require=True) == 5.0
        assert read_vram_gib(card_spec="card1", sysfs_root=root, require=True) == 13.0

        # 3) Byte-exact ceiling check: 14 GiB + 1 byte must EXCEED 14.0 GiB even though rounded GiB == 14.0.
        just_over = 14 * GIB_BYTES + 1
        assert bytes_to_gib(just_over) == 14.0
        assert exceeds_vram_limit(just_over, 14.0) is True
        assert exceeds_vram_limit(14 * GIB_BYTES, 14.0) is False

        # 4) Continuous sampler captures transient spike higher than final after_bytes.
        used_p = root / "card1" / "device" / "mem_info_vram_used"
        with VramSampler("card1", interval_s=0.02, require=True, sysfs_root=root) as mon:
            used_p.write_text(str(15 * GIB_BYTES) + "\n")
            time.sleep(0.08)
            used_p.write_text(str(12 * GIB_BYTES) + "\n")
        assert mon.before_bytes == 13 * GIB_BYTES
        assert mon.peak_bytes == 15 * GIB_BYTES
        assert mon.after_bytes == 12 * GIB_BYTES
        assert mon.samples >= 3 and mon.read_errors == 0

        # 5) Mid-run background read failure must surface as error in stop() when require=True.
        mon_err = VramSampler("card1", interval_s=0.02, require=True, sysfs_root=root)
        mon_err.start()
        used_p.unlink()
        time.sleep(0.06)
        used_p.write_text(str(12 * GIB_BYTES) + "\n")
        err_raised = False
        try:
            mon_err.stop()
        except RuntimeError:
            err_raised = True
        assert err_raised and mon_err.read_errors > 0, "Background read failure must fail stop() when require=True"
    print("VRAM_MONITOR SELFTEST OK")


if __name__ == "__main__":
    _selftest()
