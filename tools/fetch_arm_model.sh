#!/usr/bin/env bash
# アームのモデルをメーカーの公開リポジトリから取ってきて、シミュレータ用に取り込む。
# モデルはこのリポジトリに入れていない（ライセンスの記載が無いため、再配布しない）。最初に一度だけ実行する。
# Windows では Git Bash から実行するか、代わりに `uv run robosim setup` を使う。
set -euo pipefail
cd "$(dirname "$0")/.."
uv run robosim setup "$@"
