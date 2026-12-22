#!/bin/bash
# Put Python with the backend packages, FFmpeg and Tesseract on a GitHub Mac.
# ~/mac-tools comes from the cache (see checks.yml). When it is missing or not whole, everything is installed again.
set -euo pipefail

tools="$HOME/mac-tools"
brew="$(brew --prefix)"

files_and_sizes() {
  (cd "$tools" && find . ! -type d ! -name whole.txt -exec stat -f '%z %N' {} + | LC_ALL=C sort)
}

use_tools() {
  tar -xf "$tools/brew.tar" -C "$brew"
  export PATH="$tools/venv/bin:$PATH"
  ffmpeg -version | head -1
  ffprobe -version | head -1
  tesseract --list-langs | grep -x eng
  python --version
}

if [ -f "$tools/whole.txt" ] && files_and_sizes | cmp -s - "$tools/whole.txt" && (use_tools); then
  echo "The tools came from the cache."
else
  if [ -e "$tools" ]; then
    echo "::warning::The cached tools are damaged, so they were installed again. Delete the cache named mac-tools to repair it."
    rm -rf "$tools"
  fi
  mkdir "$tools"
  touch "$RUNNER_TEMP/before-brew"
  HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install ffmpeg tesseract uv
  export UV_PYTHON_INSTALL_DIR="$tools/python" UV_LINK_MODE=copy
  uv venv --managed-python --python 3.12 "$tools/venv"
  uv pip install --python "$tools/venv/bin/python" --compile-bytecode -r backend/requirements.txt
  (
    cd "$brew"
    {
      for name in ffmpeg tesseract $(brew deps --union ffmpeg tesseract); do
        echo "Cellar/$name"
        echo "opt/$name"
      done
      # The links and settings that brew made outside the packages.
      find bin etc lib share ! -type d -cnewer "$RUNNER_TEMP/before-brew"
    } > "$RUNNER_TEMP/brew-files"
    tar -cf "$tools/brew.tar" -T "$RUNNER_TEMP/brew-files"
  )
  files_and_sizes > "$tools/whole.txt"
  (use_tools)
fi
echo "$tools/venv/bin" >> "$GITHUB_PATH"
