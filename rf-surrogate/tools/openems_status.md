# openEMS / CSXCAD status (this host)

- `import CSXCAD, openEMS` → **ModuleNotFoundError**
- No `openEMS` binary on PATH
- `apt-cache search openems` → no usable package (only unrelated pcb-rnd sim export)
- PyPI `openEMS==0.0.0` is a stub, not the FDTD solver

**Pilot labels** use `tools/label_proxy.py` (`solver: proxy-cascade-v0`).

**Before any openEMS batch:** install CSXCAD + openEMS on the DL730 (or point this tree at an existing install), time **one** excitation, then ask before any run projected > 2 hours.
