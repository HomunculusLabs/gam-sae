//! Forwards the engine's `log` records to the Python logger `gam_sae`.
//!
//! Records come from worker threads that must not wait for the interpreter, so
//! they go through a channel to one thread that hands them to `logging`.

use std::sync::OnceLock;
use std::sync::mpsc::{Sender, channel};

use log::{Level, LevelFilter, Log, Metadata, Record};
use pyo3::prelude::*;

static SENDER: OnceLock<Sender<(Level, String)>> = OnceLock::new();

struct Forwarder;

impl Log for Forwarder {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record<'_>) {
        if let (true, Some(sender)) = (self.enabled(record.metadata()), SENDER.get()) {
            // The receiver stops only when the interpreter does.
            drop(sender.send((record.level(), record.args().to_string())));
        }
    }

    fn flush(&self) {}
}

fn logger(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("logging")?.call_method1("getLogger", ("gam_sae",))
}

fn start() -> Sender<(Level, String)> {
    let (sender, receiver) = channel::<(Level, String)>();
    std::thread::spawn(move || {
        for (level, message) in receiver {
            let level = match level {
                Level::Error => 40,
                Level::Warn => 30,
                Level::Info => 20,
                Level::Debug => 10,
                Level::Trace => 5,
            };
            let delivered = Python::try_attach(|py| {
                if let Err(error) =
                    logger(py).and_then(|to| to.call_method1("log", (level, "%s", message)))
                {
                    error.write_unraisable(py, None);
                }
            });
            if delivered.is_none() {
                return;
            }
        }
    });
    sender
}

/// Match the engine's log level to the Python logger's. Called at the start of a fit.
pub(crate) fn follow_python_level(py: Python<'_>) -> PyResult<()> {
    let level: i32 = logger(py)?.call_method0("getEffectiveLevel")?.extract()?;
    let filter = match level {
        ..=5 => LevelFilter::Trace,
        ..=10 => LevelFilter::Debug,
        ..=20 => LevelFilter::Info,
        ..=30 => LevelFilter::Warn,
        ..=40 => LevelFilter::Error,
        _ => LevelFilter::Off,
    };
    SENDER.get_or_init(|| {
        drop(log::set_logger(&Forwarder));
        start()
    });
    log::set_max_level(filter);
    Ok(())
}
