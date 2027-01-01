# Development

To use siren in an app, you don't need to build it: see [Getting Started](GETTING_STARTED.md).

## What you need

| For | Tools |
| --- | --- |
| Rust code and tests | Rust (the version is in [`third_party/pins.json`](../third_party/pins.json)), a C compiler, Python 3, and the NDK's shader compiler |
| Android libraries | JDK 17, the Android SDK, and NDK 27.1.12297006 |
| The NPU library | An upstream LLVM build with Hexagon support, at the commit in `third_party/pins.json` |

Set `ANDROID_HOME` (or `ANDROID_NDK`) if the Android SDK isn't in `$HOME/Android/Sdk`. siren uses no outside Rust packages and no vendor SDK.

## Run the checks

```sh
scripts/setup-linters.sh         # once: fetches the pinned linter
scripts/check.sh                 # everything: rules, linters, Rust tests, Android tests on the PC
scripts/check.sh --policy-only   # only the repository rules, in seconds
scripts/test.sh [filter]         # Rust tests
```

GitHub runs the full check on every push and pull request.

## Build

```sh
# The library for the PC (target/release/libsiren.so) and the command-line tool
cargo build --release -p siren-abi

# The Android library, arm64-v8a
scripts/build-android.sh

# The NPU library
SIREN_HEXAGON_LLVM=/path/to/llvm/build scripts/build-hexagon.sh

# Both Android packages, into build/aar/
SIREN_HEXAGON_LLVM=/path/to/llvm/build scripts/build-aar.sh
scripts/verify-aar.sh --self-test
```

Without the Hexagon toolchain, `scripts/build-aar.sh --no-hexagon` builds the packages without NPU support.

## Repository rules

[`AGENTS.md`](../AGENTS.md) lists the rules the check enforces, such as no outside packages, permissive licenses only, and no spoken text in logs. To add a model family, follow [Adding a model family](adding-a-family.md).

## Release (maintainers)

1. Set the version in `Cargo.toml`, merge, and wait for the check on `main` to pass.
2. On a clean checkout of `main`, run `scripts/check.sh`, then build and verify both packages as above.
3. Test those exact files on a phone.
4. Tag the commit `v<version>` and push the tag.
5. Create a GitHub release from the tag with both `.aar` files. List their SHA-256 and the known limits in the notes.
6. Download the files again without logging in, and compare the SHA-256.
