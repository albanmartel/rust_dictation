use chrono::Local;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use hound::{SampleFormat, WavSpec, WavWriter};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// target sampling rate
const TARGET_SAMPLE_RATE: u32 = 16_000;
// default audio recording path
const TMP_WAV_PATH: &str = "/tmp/dictee_rust_segment.wav";
// default GGML template path
const DEFAULT_MODEL_PATH: &str = "/usr/local/share/whisper-models/ggml-large-v3-turbo-q8_0.bin";

/// Represents the active Linux display server protocol.
#[derive(Debug, Clone, Copy)]
enum DisplayServer {
    Wayland,
    X11,
}

/// Holds runtime configuration parsed from command-line arguments.
#[derive(Debug)]
struct Config {
    output_path: PathBuf,
    model_path: PathBuf,
}

/// Prints command-line usage instructions and available options to standard output.
fn print_help() {
    println!(
        "\
Usage: dictee_rust [OPTIONS]

Options:
  -o, --output <FILE>      Path to the output transcription file
                           (default: ~/Documents/YYYY-MM-DD_transcription.txt)
  -c, --config <MODEL>     Path to the GGML model file for Whisper
                           (default: {DEFAULT_MODEL_PATH})
  -h, --help               Display this help message and exit"
    );
}

/// Builds the default output file path inside `~/Documents/` using the current local date
/// formatted as `YYYY-MM-DD_transcription.txt`.
///
/// # Returns
///
/// A [`PathBuf`] pointing to the default transcription file.
fn default_output_path() -> PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let filename = Local::now().format("%Y-%m-%d_transcription.txt").to_string();
    PathBuf::from(home).join("Documents").join(filename)
}

/// Parses command-line arguments into a [`Config`] instance.
///
/// Supports `-h`/`--help`, `-o`/`--output`, and `-c`/`--config`.
/// Falls back to [`DEFAULT_MODEL_PATH`] when no model option is provided.
/// Exits the process with status code `0` when help is requested.
///
/// # Returns
///
/// A [`Result`] containing the validated [`Config`] or a descriptive error message.
///
/// # Errors
///
/// Returns an `Err(String)` if an unknown flag is provided or a required option value is missing.
fn parse_args() -> Result<Config, String> {
    let mut args = env::args().skip(1);
    let mut output_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-o" | "--output" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Error: -o / --output requires a file path.".to_string())?;
                output_path = Some(PathBuf::from(val));
            }
            "-c" | "--config" => {
                let val = args.next().ok_or_else(|| {
                    "Error: -c / --config requires a path to the GGML model.".to_string()
                })?;
                model_path = Some(PathBuf::from(val));
            }
            other if other.starts_with("--output=") => {
                output_path = Some(PathBuf::from(other.trim_start_matches("--output=")));
            }
            other if other.starts_with("--config=") => {
                model_path = Some(PathBuf::from(other.trim_start_matches("--config=")));
            }
            other => {
                return Err(format!(
                    "Unknown option: '{}'. Use -h or --help for usage.",
                    other
                ));
            }
        }
    }

    Ok(Config {
        output_path: output_path.unwrap_or_else(default_output_path),
        model_path: model_path.unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH)),
    })
}

/// Detects whether the current desktop session is running under Wayland or X11.
///
/// Inspects `XDG_SESSION_TYPE` first, falling back to `WAYLAND_DISPLAY` and defaulting to X11.
///
/// # Returns
///
/// The detected [`DisplayServer`] variant.
fn detect_display_server() -> DisplayServer {
    if let Ok(session) = env::var("XDG_SESSION_TYPE") {
        if session.eq_ignore_ascii_case("wayland") {
            return DisplayServer::Wayland;
        }
        if session.eq_ignore_ascii_case("x11") {
            return DisplayServer::X11;
        }
    }

    if env::var("WAYLAND_DISPLAY").is_ok() {
        DisplayServer::Wayland
    } else {
        DisplayServer::X11
    }
}

/// Initializes a high-quality sinc audio resampler converting from the input device's
/// native sample rate to [`TARGET_SAMPLE_RATE`] (16 kHz).
///
/// # Arguments
///
/// * `in_rate` - Native sample rate of the audio input device in Hz.
/// * `chunk_size` - Number of mono frames processed per resampling step.
///
/// # Returns
///
/// A configured [`SincFixedIn<f32>`] resampler instance.
///
/// # Errors
///
/// Returns an `Err(String)` if the resampler parameters or ratio are invalid.
fn build_resampler(in_rate: u32, chunk_size: usize) -> Result<SincFixedIn<f32>, String> {
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Cubic,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let ratio = TARGET_SAMPLE_RATE as f64 / in_rate as f64;
    SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)
        .map_err(|e| format!("Failed to initialize rubato resampler: {}", e))
}

/// Encodes normalized `f32` mono audio samples into a 16-bit PCM WAV file at 16 kHz.
///
/// # Arguments
///
/// * `path` - Destination file path for the generated WAV audio.
/// * `samples` - Slice of mono floating-point samples in the `[-1.0, 1.0]` range.
///
/// # Errors
///
/// Returns an `Err(String)` if the WAV file cannot be created, written, or finalized.
fn write_wav_16k_mono(path: &str, samples: &[f32]) -> Result<(), String> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer =
        WavWriter::create(path, spec).map_err(|e| format!("Failed to create WAV file: {}", e))?;

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let pcm = (clamped * i16::MAX as f32) as i16;
        writer
            .write_sample(pcm)
            .map_err(|e| format!("Failed to write WAV sample: {}", e))?;
    }

    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize WAV file: {}", e))?;
    Ok(())
}

/// Invokes `whisper-cli` on a WAV audio segment using the configured GGML model
/// and returns the transcribed French text.
///
/// # Arguments
///
/// * `wav_path` - Path to the 16 kHz mono WAV file to transcribe.
/// * `model_path` - Path to the GGML model file passed via `-m`.
///
/// # Returns
///
/// Trimmed transcription text on success.
///
/// # Errors
///
/// Returns an `Err(String)` if `whisper-cli` fails to spawn or exits with a non-zero status.
fn transcribe_with_whisper(wav_path: &str, model_path: &PathBuf) -> Result<String, String> {
    let out = Command::new("whisper-cli")
        .args([
            "-m",
            &model_path.to_string_lossy(),
            "-l",
            "fr",
            "-nt",
            "--no-speech-thold",
            "0.6",
            "-f",
            wav_path,
        ])
        .output()
        .map_err(|e| format!("Failed to execute whisper-cli: {}", e))?;

    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }

    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();

    // Ignore common Whisper non-speech artifacts enclosed in brackets or parentheses
    if (text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('(') && text.ends_with(')'))
    {
        return Ok(String::new());
    }

    Ok(text)
}

/// Appends punctuation inferred from trailing silence duration and formats segment spacing.
///
/// Adds a period followed by a newline (`.`) 
/// for pauses >= 1200 ms 
//  or a comma (`,`) for pauses >= 650 ms
/// when the transcribed segment does not already end with terminal punctuation.
///
/// # Arguments
///
/// * `raw_text` - Raw transcription text produced by Whisper.
/// * `pause_before_cut` - Duration of trailing silence that triggered the segment cut.
/// * `first_segment` - Whether this is the first non-empty segment written in the session.
///
/// # Returns
///
/// The formatted text ready to be appended to the output file.
fn format_with_silence_punctuation(
    raw_text: &str,
    pause_before_cut: Duration,
    first_segment: bool,
    after_newline: bool,
) -> String {
    let mut text = raw_text.trim().to_string();
    if text.is_empty() {
        return String::new();
    }

    let ends_with_punct = text.ends_with('.')
        || text.ends_with('!')
        || text.ends_with('?')
        || text.ends_with(',')
        || text.ends_with(';');

    let mut added_newline = false;

    if pause_before_cut >= Duration::from_millis(1200) {
        if !ends_with_punct {
            text.push('.');
        }
        text.push('\n');
        added_newline = true;
    } else if pause_before_cut >= Duration::from_millis(650) && !ends_with_punct {
        text.push(',');
    }

    if first_segment || after_newline {
        text
    } else if added_newline {
        format!(" {}", text)
    } else {
        format!(" {}", text)
    }
}

/// Appends transcribed text to the target output file, creating parent directories if needed.
///
/// # Arguments
///
/// * `path` - Destination file path.
/// * `content` - Text slice to append to the file.
///
/// # Errors
///
/// Returns an `Err(String)` if directory creation, file opening, or writing fails.
fn append_to_output_file(path: &PathBuf, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create parent directory: {}", e))?;
        }
    }

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Failed to open {:?}: {}", path, e))?;

    file.write_all(content.as_bytes())
        .map_err(|e| format!("Failed to write to {:?}: {}", path, e))?;
    Ok(())
}

/// Entry point: initializes CLI configuration, audio capture, silence-based segmentation,
/// Whisper transcription, and graceful `Ctrl+C` shutdown.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = match parse_args() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("{}", err);
            std::process::exit(1);
        }
    };

    let display = detect_display_server();
    println!("Detected display server: {:?}", display);
    println!("Output file: {}", config.output_path.display());
    println!("GGML model: {}", config.model_path.display());
    println!("Speak into the microphone. Press Ctrl+C in this terminal to stop.");

    let running = Arc::new(AtomicBool::new(true));
    let r = Arc::clone(&running);
    ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
        eprintln!("\nShutdown signal received (Ctrl+C)...");
    })?;

    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or("No audio input device (microphone) found.")?;
    let supported_cfg = device.default_input_config()?;

    let channels = supported_cfg.channels() as usize;
    let sample_rate = supported_cfg.sample_rate().0;

    let buffer_16k: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let buf_writer = Arc::clone(&buffer_16k);

    let chunk_size: usize = 1024;
    let mut mono_accum: Vec<f32> = Vec::new();
    let mut resampler = if sample_rate != TARGET_SAMPLE_RATE {
        Some(build_resampler(sample_rate, chunk_size)?)
    } else {
        None
    };

    let running_cb = Arc::clone(&running);
    let stream = device.build_input_stream(
        &supported_cfg.into(),
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            if !running_cb.load(Ordering::Relaxed) {
                return;
            }

            // Downmix multi-channel frames to mono
            for frame in data.chunks(channels) {
                let sum: f32 = frame.iter().sum();
                mono_accum.push(sum / channels as f32);
            }

            if let Some(ref mut rs) = resampler {
                while mono_accum.len() >= chunk_size {
                    let block: Vec<f32> = mono_accum.drain(..chunk_size).collect();
                    if let Ok(mut out) = rs.process(&[block], None) {
                        if let Some(ch0) = out.pop() {
                            if let Ok(mut guard) = buf_writer.try_lock() {
                                guard.extend_from_slice(&ch0);
                            }
                        }
                    }
                }
            } else if !mono_accum.is_empty() {
                if let Ok(mut guard) = buf_writer.try_lock() {
                    guard.append(&mut mono_accum);
                }
            }
        },
        |err| eprintln!("cpal audio stream error: {}", err),
        None,
    )?;

    stream.play()?;

    let silence_rms_threshold: f32 = 0.012;
    let cut_silence_duration = Duration::from_millis(1200);
    let min_speech_samples = (TARGET_SAMPLE_RATE as usize) / 2; // At least 0.5s of audio

    let mut segment_samples: Vec<f32> = Vec::new();
    let mut has_speech = false;
    let mut silence_start: Option<Instant> = None;
    let mut last_rms: f32 = 0.0;
    let mut first_segment = true;
    let mut after_newline = false;

    while running.load(Ordering::SeqCst) {
        let new_samples: Vec<f32> = {
            let mut guard = buffer_16k.lock().unwrap();
            std::mem::take(&mut *guard)
        };

        if new_samples.is_empty() {
            if last_rms == 0.0 {
                std::thread::sleep(Duration::from_millis(50));
            } else {
                std::thread::sleep(Duration::from_millis(20));
            }
            continue;
        }

        let sum_sq: f32 = new_samples.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / new_samples.len() as f32).sqrt();
        last_rms = rms;

        let is_silent = rms < silence_rms_threshold;

        if !is_silent {
            has_speech = true;
            silence_start = None;
            segment_samples.extend_from_slice(&new_samples);
        } else if has_speech {
            segment_samples.extend_from_slice(&new_samples);
            let now = Instant::now();
            let start = *silence_start.get_or_insert(now);
            let elapsed_silence = now.duration_since(start);

            if elapsed_silence >= cut_silence_duration {
                if segment_samples.len() >= min_speech_samples {
                    write_wav_16k_mono(TMP_WAV_PATH, &segment_samples)?;

                    match transcribe_with_whisper(TMP_WAV_PATH, &config.model_path) {
                        Ok(raw_text) => {
                            let formatted = format_with_silence_punctuation(
                                &raw_text,
                                elapsed_silence,
                                first_segment,
                                after_newline,
                            );
                            if !formatted.is_empty() {
                                println!("Transcribed:{}", formatted);
                                append_to_output_file(&config.output_path, &formatted)?;
                                after_newline = formatted.ends_with('\n');
                                first_segment = false;
                            }
                        }
                        Err(e) => eprintln!("Transcription error: {}", e),
                    }

                    let _ = fs::remove_file(TMP_WAV_PATH);
                }

                // Reset segment state and resume recording
                segment_samples.clear();
                has_speech = false;
                silence_start = None;
            }
        }

        if last_rms == 0.0 {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    drop(stream);
    let _ = fs::remove_file(TMP_WAV_PATH);
    println!("Program stopped cleanly.");
    Ok(())
}