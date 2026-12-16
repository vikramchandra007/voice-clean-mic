//! Minimal file logger: %APPDATA%\Voice\voice.log (restarted when it grows past 1 MB).
//!
//! Lines are handed to a background writer thread, so the real-time audio threads never wait for
//! the disk (a busy disk during a game could otherwise stall them and turn one dropout into
//! several). `flush()` waits (up to 2 s) until everything queued so far is on disk.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::Mutex;
use std::time::Duration;

use log::{Level, LevelFilter, Metadata, Record};

enum Msg {
    Line(String),
    Flush(SyncSender<()>),
}

struct FileLogger {
    tx: Mutex<Sender<Msg>>,
    echo: bool,
}

impl log::Log for FileLogger {
    fn enabled(&self, m: &Metadata) -> bool {
        let t = m.target();
        // DeepFilterNet/tract are chatty (e.g. a clipping warning per frame); keep only errors.
        if t.starts_with("df") || t.starts_with("tract") {
            return m.level() <= Level::Error;
        }
        m.level() <= Level::Info
    }

    fn log(&self, r: &Record) {
        if !self.enabled(r.metadata()) {
            return;
        }
        let now = local_time();
        let line = format!("{now} {:<5} {}\n", r.level(), r.args());
        if self.echo {
            eprint!("{line}");
        }
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Msg::Line(line));
        }
    }

    fn flush(&self) {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let sent = self.tx.lock().map(|tx| tx.send(Msg::Flush(ack_tx)).is_ok()).unwrap_or(false);
        if sent {
            let _ = ack_rx.recv_timeout(Duration::from_secs(2));
        }
    }
}

fn writer(mut file: Option<File>, rx: Receiver<Msg>) {
    for msg in rx {
        match msg {
            Msg::Line(line) => {
                if let Some(f) = file.as_mut() {
                    let _ = f.write_all(line.as_bytes());
                }
            }
            Msg::Flush(ack) => {
                if let Some(f) = file.as_mut() {
                    let _ = f.flush();
                }
                let _ = ack.send(());
            }
        }
    }
}

fn local_time() -> String {
    let t = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds
    )
}

pub fn init(echo: bool) {
    let path = crate::settings::app_dir().join("voice.log");
    let append = std::fs::metadata(&path).map(|m| m.len() < 1_000_000).unwrap_or(false);
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&path)
        .ok();
    let (tx, rx) = mpsc::channel();
    if std::thread::Builder::new().name("voice-log".into()).spawn(move || writer(file, rx)).is_err() {
        return;
    }
    let logger = Box::new(FileLogger { tx: Mutex::new(tx), echo });
    if log::set_boxed_logger(logger).is_ok() {
        log::set_max_level(LevelFilter::Info);
    }
}
