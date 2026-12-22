#!/bin/bash
# Put Python with the backend packages, FFmpeg and Tesseract on a GitHub Mac.
# ~/mac-tools comes from the cache (see checks.yml). When it is missing or not whole, everything is installed again.
set -euo pipefail
export LC_ALL=C

tools="$HOME/mac-tools"
brew="$(brew --prefix)"
packages=(ffmpeg)
packages+=(tesseract) # To drop Tesseract, delete this line and the one that asks for its languages.

files_and_sizes() {
  (cd "$tools" && find . ! -type d ! -name whole.txt -exec stat -f '%z %N' {} + | sort)
}

# Python may have added files since the list was made, but nothing on it may be missing or have another size.
is_whole() {
  [ -s "$tools/whole.txt" ] && [ -z "$(files_and_sizes | comm -13 - "$tools/whole.txt")" ]
}

# Joined with && because bash ignores "set -e" for a function that an if statement calls.
use_tools() {
  tar -xf "$tools/brew.tar" -C "$brew" &&
    ffmpeg -version | head -1 &&
    ffprobe -version | head -1 &&
    tesseract --list-langs | grep -x eng &&
    "$tools/venv/bin/python" -c "import cv2, numpy, sqlalchemy, torch, Vision; print('Python packages load')"
}

if is_whole && use_tools; then
  echo "The tools came from the cache."
else
  if [ -e "$tools" ]; then
    echo "::warning::The cached tools are damaged, so they were installed again. Delete the cache named mac-tools to repair it."
    rm -rf "$tools"
  fi
  mkdir "$tools"
  touch "$RUNNER_TEMP/before-brew"
  HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install "${packages[@]}" uv
  export UV_PYTHON_INSTALL_DIR="$tools/python" UV_LINK_MODE=copy
  uv venv --managed-python --python 3.12 "$tools/venv"
  uv pip install --python "$tools/venv/bin/python" --compile-bytecode -r backend/requirements.txt
  (
    cd "$brew"
    {
      for name in "${packages[@]}" $(brew deps --union "${packages[@]}"); do
        echo "Cellar/$name"
        echo "opt/$name"
      done
      # The links and settings that brew made outside the packages.
      find bin etc lib share ! -type d -cnewer "$RUNNER_TEMP/before-brew"
    } > "$RUNNER_TEMP/brew-files"
    tar -cf "$tools/brew.tar" -T "$RUNNER_TEMP/brew-files"
  )
  files_and_sizes > "$tools/whole.txt"
  use_tools
fi
echo "$tools/venv/bin" >> "$GITHUB_PATH"
