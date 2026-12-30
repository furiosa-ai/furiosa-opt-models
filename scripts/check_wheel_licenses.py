"""Assert that all built Python wheels carry their license notices."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    products = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("products")
    package_files = {
        "furiosa_opt_models": (
            ROOT / "crates/furiosa-opt-python",
            {"LICENSE", "NOTICE", "THIRD-PARTY-LICENSES.md"},
        ),
        "furiosa_opt_vllm": (ROOT / "integrations/furiosa-opt-vllm", {"LICENSE", "NOTICE"}),
        "furiosa_opt_sglang": (ROOT / "integrations/furiosa-opt-sglang", {"LICENSE", "NOTICE"}),
    }
    root_notice = (ROOT / "NOTICE").read_bytes()

    for package, (source_dir, required) in package_files.items():
        package_notice = (source_dir / "NOTICE").read_bytes()
        if package_notice != root_notice:
            raise SystemExit(f"{source_dir / 'NOTICE'} differs from repository-root NOTICE")

        wheels = sorted(products.glob(f"{package}-*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"expected one {package} wheel in {products}, found {len(wheels)}")

        with zipfile.ZipFile(wheels[0]) as wheel:
            names = wheel.namelist()
            notice_files = {
                Path(name).name: name for name in names if ".dist-info/licenses/" in name
            }
            missing = required - notice_files.keys()
            if missing:
                raise SystemExit(
                    f"{wheels[0]} is missing dist-info/licenses files: {sorted(missing)}"
                )

            for name in required:
                packaged = wheel.read(notice_files[name])
                expected = root_notice if name == "NOTICE" else (source_dir / name).read_bytes()
                if packaged != expected:
                    raise SystemExit(f"{wheels[0]} contains a stale or modified {name}")

            if package == "furiosa_opt_models":
                third_party = wheel.read(notice_files["THIRD-PARTY-LICENSES.md"]).decode("utf-8")
                for expected in (
                    "generational-arena 0.2.9",
                    "https://crates.io/crates/generational-arena/0.2.9",
                    "MPL-2.0",
                    "Mozilla Public License 2.0",
                ):
                    if expected not in third_party:
                        raise SystemExit(
                            f"{wheels[0]} third-party inventory is missing {expected!r}"
                        )

        print(f"{wheels[0]} contains {', '.join(sorted(required))}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
