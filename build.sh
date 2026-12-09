#!/usr/bin/env bash
# Build and release Poros.
#
#   ./build.sh            build the sdist and wheel, then verify them
#   ./build.sh publish    the same, from a clean origin/main, then sign and push the
#                         release tag v<version> with your hardware key. CI publishes it
#                         to PyPI after you approve. No PyPI token is involved.
#
# To cut a release:
#   python scripts/release.py bump patch   ->  PR  ->  merge  ->  ./build.sh publish
set -euo pipefail
cd "$(dirname "$0")"

PYPI_NAME="poros-train"

die() { echo "error: $*" >&2; exit 1; }

publish=false
case "${1:-}" in
  "") ;;
  publish) publish=true ;;
  *) die "usage: ./build.sh [publish]" ;;
esac

# A Python with tomllib (3.11+): $PYTHON if set, else the checkout's .venv, else one on PATH.
# macOS's own /usr/bin/python3 is 3.9.
pythons=(.venv/bin/python python3 python3.13 python3.12 python3.11 python)
if [[ -n "${PYTHON:-}" ]]; then pythons=("$PYTHON"); fi
py=""
for c in "${pythons[@]}"; do
  if "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then py="$c"; break; fi
done
[[ -n "$py" ]] || die "no Python 3.11 or newer${PYTHON:+ at PYTHON=$PYTHON}; install one (brew install python@3.13) or set PYTHON=/path/to/python3"
"$py" -c "import build, twine" 2>/dev/null || die "install the build tools: $py -m pip install build twine"

version="$("$py" scripts/release.py version)"
tag="v$version"

if $publish; then
  git fetch --quiet origin main --tags
  [[ "$(git branch --show-current)" == "main" ]] || die "check out main first"
  [[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "working tree has changes; commit them first"
  [[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || die "local main differs from origin/main; run: git pull --ff-only"
  if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    die "$tag already exists; bump first: $py scripts/release.py bump patch"
  fi
  # CI checks the tag against main's allowed_signers; a placeholder there fails it after the push.
  "$py" scripts/release.py check-signers .github/allowed_signers
  "$py" scripts/release.py check-unpublished "$PYPI_NAME" "$version"
  # A value a run on the release commit has still to give (PENDING in the catalog, the plan's
  # tables or tests/data/pending_values.json), or a record the catalog requires that the tree
  # lacks, never ships: refused before anything is built or signed. It reads the tree alone; the
  # evidence behind the values is checked by tests/test_catalog.py and the certification session.
  "$py" scripts/release.py check-pending
  # The tag is signed with the key .github/allowed_signers lists, which an ssh agent must hold:
  # the one in SSH_AUTH_SOCK, else Secretive's (the Mac's Secure Enclave key, Touch ID).
  listed="$(awk '!/^#/ && NF {print $3, $4}' .github/allowed_signers)"
  held() { SSH_AUTH_SOCK="$1" ssh-add -L 2>/dev/null | awk '{print $1, $2}' | grep -Fx -f <(echo "$listed") | awk 'NR==1'; }  # no early exit: no SIGPIPE
  secretive="$HOME/Library/Containers/com.maxgoedjen.Secretive.SecretAgent/Data/socket.ssh"
  key="$(held "${SSH_AUTH_SOCK:-}")" || { key="$(held "$secretive")" && export SSH_AUTH_SOCK="$secretive"; } ||
    die "no key in .github/allowed_signers is in your ssh agent (${SSH_AUTH_SOCK:-SSH_AUTH_SOCK unset}) or in Secretive's ($secretive); open Secretive, or ssh-add the release key"
fi

rm -rf dist
# The commit's time stamps the files, so the same commit builds the same wheel here and in CI.
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}" "$py" -m build
"$py" scripts/release.py verify-dist dist --expected "$version" --name "$PYPI_NAME"
"$py" -m twine check --strict dist/*
# The release job prints the same sums for the files it builds from the tag: compare them.
if command -v sha256sum >/dev/null; then sha256sum dist/*; else shasum -a 256 dist/*; fi

if $publish; then
  echo "Signing $tag. Approve with Touch ID or your key."
  # ssh, whatever git config says: allowed_signers holds ssh keys, and CI checks the tag with it.
  git -c gpg.format=ssh -c user.signingkey="key::$key" tag -s "$tag" -m "Poros $version"
  # verify-tag picks its checker from the signature it finds, so an OpenPGP or X.509 signature
  # would be checked against your own keyring, not allowed_signers: only an ssh one goes on.
  if ! grep -qx -- '-----BEGIN SSH SIGNATURE-----' <<<"$(git cat-file tag "$tag")"; then
    git tag -d "$tag" >/dev/null
    die "$tag does not carry an ssh signature, so nothing was pushed"
  fi
  # The check CI runs after the push, run here before it: a tag that this key signed and
  # allowed_signers does not list never leaves this machine.
  if ! git -c gpg.format=ssh -c gpg.ssh.allowedSignersFile=.github/allowed_signers verify-tag "$tag"; then
    git tag -d "$tag" >/dev/null
    die "$tag is not signed by a key in .github/allowed_signers, so nothing was pushed"
  fi
  git push origin "$tag"
  echo "Pushed $tag. Approve the pypi deployment in GitHub Actions to publish it."
fi
