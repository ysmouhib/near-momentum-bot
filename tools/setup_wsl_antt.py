"""Bootstrap Anthropic's AnTT (from anthropics/rattle) inside WSL2 ext4 cache."""

from __future__ import annotations

import subprocess
import sys

BASH_SCRIPT = r"""#!/bin/bash
set -euo pipefail
mkdir -p "$HOME/.cache/near-rattle-toolchain"
cd "$HOME/.cache/near-rattle-toolchain"

if ! command -v rustup >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/rustup" ]; then
  echo "=== Installing rustup ==="
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none
fi
export PATH="$HOME/.cargo/bin:$PATH"

if [ ! -d "$HOME/.cache/near-rattle-toolchain/rattle/.git" ]; then
  echo "=== Shallow-cloning anthropics/rattle ==="
  git clone --depth 1 https://github.com/anthropics/rattle.git "$HOME/.cache/near-rattle-toolchain/rattle"
fi

cd "$HOME/.cache/near-rattle-toolchain/rattle/antt"
echo "=== Checking rust toolchain (rust-toolchain.toml) ==="
rustup show
echo "=== Building antt release (low-RAM config) ==="
cargo build --release -p antt \
  --config profile.release.lto=false \
  --config profile.release.codegen-units=16 \
  -j 8

echo "=== Smoke-testing antt on docs/primer/src/Toy.antt ==="
cd "$HOME/.cache/near-rattle-toolchain/rattle/antt/docs/primer"
"$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt" check src/Toy.antt
echo "ANTT_BUILD_AND_SMOKE_OK"
"""


def main() -> int:
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash", "-s"],
        input=BASH_SCRIPT.encode("utf-8"),
        check=False,
    )
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
