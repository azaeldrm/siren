<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/siren-logo-dark.svg">
    <img src="docs/assets/siren-logo-light.svg" alt="siren logo" width="120" height="120">
  </picture>
</p>

<h1 align="center">siren</h1>

<p align="center">
  Natural, private text-to-speech that runs entirely on the phone.<br>
  <a href="docs/GETTING_STARTED.md">Getting Started</a> ·
  <a href="https://github.com/azaeldrm/siren/releases/latest">Latest Release</a>
</p>

siren turns text into speech on Android without a server. Your text never leaves the device and is never written to logs.

- **Fast on phone hardware:** speaks on the phone's NPU, GPU or CPU, and picks the best one available on its own.
- **Starts speaking right away:** audio arrives in pieces while the rest is still being made, with the position of each sentence in your text.
- **Made for books and assistants:** keeps going with the screen off, and shares the phone with speech recognition and language models.
- **Small and self-contained:** one Android library of about 2 MB, no outside code packages, and no permissions of its own.

---

## Voices

| Model ID | Model | Languages | Voices | License | Download | Best for |
| --- | --- | --- | ---: | --- | ---: | --- |
| **`kokoro-82m`** | Kokoro 82M | English (US, UK), Spanish | 31 | Apache-2.0 | 254 MB | The most natural speech; runs on the NPU, GPU or CPU |
| **`phonon-31m-en`** | Phonon 31M | English (US, UK) | 43 | Apache-2.0 | 76 MB | The quickest start and smallest download, with character voices |
| **`soprano-1.1-80m`** | Soprano 1.1 80M | English (US) | 1 | Apache-2.0 | 146 MB | A single, clear 32 kHz voice |

Models are separate downloads, checked by SHA-256. Kokoro and Soprano come from [`azaeldrm/siren-models`](https://huggingface.co/azaeldrm/siren-models), converted from the original releases. Phonon comes from its maker, [Gradium](https://huggingface.co/gradium). Sources and licenses are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).

---

## Documentation

| Guide | What it covers |
| --- | --- |
| **[Getting Started](docs/GETTING_STARTED.md)** | Adding siren to an Android app, downloading voices, speaking, screen-off playback, and the C library |
| **[Hardware & Coexistence](docs/HARDWARE.md)** | Choosing the NPU, GPU or CPU, what happens when one is busy, sharing with other engines, known limits, and reference speeds |
| **[Development](docs/DEVELOPMENT.md)** | Building from source, running the checks, and releasing |
| **[Architecture](docs/ARCHITECTURE.md)** | How the code is organized, and how a speech request runs |
| **[Adding a model family](docs/adding-a-family.md)** | What a new kind of voice model needs |

Supported platform: Android 12 or newer on `arm64-v8a`. Linux x86-64 builds are for development.

---

## License

MIT ([`LICENSE`](LICENSE)). Third-party notices and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
