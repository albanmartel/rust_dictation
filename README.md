# rust_dictation

A continuous speech dictation application written in Rust for Unix/Linux systems. It captures audio from the microphone via `cpal`, resamples the signal to 16 kHz using `rubato`, detects silences to split the audio segments and write them to WAV files in `/tmp` using `hound`, transcribes each segment using `whisper-cli`, converts pauses into punctuation, and saves the result to a text file.

## Supported systems

* **OS:** Linux / Unix (automatic detection of **Wayland** or **X11** sessions via `XDG_SESSION_TYPE`, `WAYLAND_DISPLAY` and `DISPLAY`).
* **Language & toolchain:** Rust (`cargo`, `rustc`) version 2021.

## System dependencies

### 1. Transcription tool (`whisper-cli`)

The programme invokes `whisper-cli` (derived from **whisper.cpp**) via the command line. Ensure that the `whisper-cli` binary is installed and accessible in your `PATH`:

```bash
which whisper-cli
whisper-cli --help
```

### 2. GGML model directory and model download

By default, the programme uses the model defined by the `DEFAULT_MODEL_PATH` constant:

```text
/usr/local/share/whisper-models/ggml-large-v3-turbo-q8_0.bin
```

Create the model directory and download your GGML models (from the official Hugging Face repository for `whisper.cpp`, `ggerganov/whisper.cpp`):

```bash
sudo mkdir -p /usr/local/share/whisper-models
sudo chmod 755 /usr/local/share/whisper-models

# Exemple : téléchargement du modèle par défaut (ggml-large-v3-turbo-q8_0.bin)
sudo curl -L -o /usr/local/share/whisper-models/ggml-large-v3-turbo-q8_0.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin"

# Exemple optionnel : téléchargement d'un modèle plus léger pour des tests rapides
sudo curl -L -o /usr/local/share/whisper-models/ggml-base.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
```

You can then check the contents of the directory:

```bash
ls -lh /usr/local/share/whisper-models/

```

## Compiling and installing in `/usr/local/bin`

### Compiling in release mode

From the root of the Rust project:

```bash
cargo build --release

```

The optimised executable is generated in `./target/release/rust_dictation`.

### Install in `/usr/local/bin`

Copy the compiled binary to `/usr/local/bin` with the appropriate execution permissions (`0755`):

```bash
sudo install -Dm755 target/release/rust_dictation /usr/local/bin/rust_dictation
```

Check that the installation works from any directory:

```bash
rust_dictation --help
```

## Usage

```bash
# Use the default model and write to ~/Documents/YYYY-MM-DD_transcription.txt
rust_dictation

# Specify an output file and a different GGML model
rust_dictation -o ~/Notes/meeting.txt -c /usr/local/share/whisper-models/ggml-base.bin
```

Press `Ctrl+C` in the terminal to cleanly stop the transcription, delete the temporary file in `/tmp` and exit the programme.

## Uninstallation

To remove the binary installed in `/usr/local/bin`:

```bash
sudo rm -f /usr/local/bin/rust_dictation
```
