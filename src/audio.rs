//! Thin, safe-ish wrapper around WASAPI (Windows Audio Session API), shared mode.
//!
//! * Capture streams are event driven with a generous buffer (robust against hiccups; the buffer
//!   size does not add latency because we read as soon as each 10 ms packet arrives).
//! * Render streams try IAudioClient3's low-latency shared mode first (small engine period, e.g.
//!   2.7-5 ms instead of 10 ms) and fall back to the classic IAudioClient path.
//! * Shared mode never takes a device away from other apps (Discord, games keep working).

use anyhow::{anyhow, bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::Arc;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
use windows::Win32::System::Com::StructuredStorage::{
    PropVariantClear, PropVariantToStringAlloc, PROPVARIANT, PROPVARIANT_0, PROPVARIANT_0_0,
    PROPVARIANT_0_0_0,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, IAgileObject,
    IAgileObject_Impl, BLOB, CLSCTX_ALL, COINIT_MULTITHREADED, STGM_READ,
};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW, SetEvent,
    WaitForSingleObject,
};
use windows::Win32::System::Variant::VT_BLOB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Capture,
    Render,
}

impl Dir {
    fn flow(self) -> EDataFlow {
        match self {
            Dir::Capture => eCapture,
            Dir::Render => eRender,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
}

/// Initialises COM (multi-threaded) for the current thread; uninitialises on drop.
/// If the thread already uses COM in another mode (e.g. the GUI thread) that is kept.
pub struct ComGuard(bool);

impl ComGuard {
    pub fn new() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        ComGuard(hr.is_ok())
    }

    /// Single-threaded apartment, for the GUI thread (the window system needs OLE/STA there).
    pub fn new_sta() -> Self {
        let hr = unsafe { CoInitializeEx(None, windows::Win32::System::Com::COINIT_APARTMENTTHREADED) };
        ComGuard(hr.is_ok())
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

/// Raises the current thread to the Windows "Pro Audio" scheduling class (MMCSS).
pub struct ProAudioThread(Option<HANDLE>);

impl ProAudioThread {
    pub fn enter() -> Self {
        let mut idx = 0u32;
        match unsafe { AvSetMmThreadCharacteristicsW(windows::core::w!("Pro Audio"), &mut idx) } {
            Ok(h) => {
                use windows::Win32::System::Threading::{
                    AvSetMmThreadPriority, GetCurrentThread, GetThreadPriority, AVRT_PRIORITY_HIGH,
                };
                unsafe {
                    if let Err(e) = AvSetMmThreadPriority(h, AVRT_PRIORITY_HIGH) {
                        log::warn!("MMCSS priority: {e}");
                    }
                    log::info!(
                        "audio thread '{}' runs at Windows priority {}",
                        std::thread::current().name().unwrap_or("?"),
                        GetThreadPriority(GetCurrentThread())
                    );
                }
                ProAudioThread(Some(h))
            }
            Err(e) => {
                log::warn!("MMCSS Pro Audio unavailable: {e}");
                ProAudioThread(None)
            }
        }
    }
}

impl Drop for ProAudioThread {
    fn drop(&mut self) {
        if let Some(h) = self.0 {
            unsafe {
                let _ = AvRevertMmThreadCharacteristics(h);
            }
        }
    }
}

fn enumerator() -> Result<IMMDeviceEnumerator> {
    unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
        .context("creating MMDeviceEnumerator")
}

fn pwstr_to_string_free(p: windows::core::PWSTR) -> String {
    let s = unsafe { p.to_string() }.unwrap_or_default();
    unsafe { CoTaskMemFree(Some(p.0 as *const _)) };
    s
}

fn device_id(dev: &IMMDevice) -> Result<String> {
    Ok(pwstr_to_string_free(unsafe { dev.GetId()? }))
}

fn device_name(dev: &IMMDevice) -> Result<String> {
    unsafe {
        let store = dev.OpenPropertyStore(STGM_READ)?;
        let mut pv = store.GetValue(&PKEY_Device_FriendlyName)?;
        let s = PropVariantToStringAlloc(&pv);
        let _ = PropVariantClear(&mut pv);
        Ok(pwstr_to_string_free(s?))
    }
}

/// Active endpoints for a direction, sorted by name.
pub fn list_devices(dir: Dir) -> Result<Vec<DeviceInfo>> {
    let e = enumerator()?;
    let coll = unsafe { e.EnumAudioEndpoints(dir.flow(), DEVICE_STATE_ACTIVE)? };
    let n = unsafe { coll.GetCount()? };
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let dev = unsafe { coll.Item(i)? };
        if let (Ok(id), Ok(name)) = (device_id(&dev), device_name(&dev)) {
            out.push(DeviceInfo { id, name });
        }
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(out)
}

/// The Windows default device ("Default Device" in Sound settings) for a direction.
pub fn default_device(dir: Dir) -> Result<Option<DeviceInfo>> {
    let e = enumerator()?;
    match unsafe { e.GetDefaultAudioEndpoint(dir.flow(), eConsole) } {
        Ok(dev) => Ok(Some(DeviceInfo { id: device_id(&dev)?, name: device_name(&dev)? })),
        Err(_) => Ok(None), // no device of this kind at all
    }
}

fn get_device(dir: Dir, id: Option<&str>) -> Result<(IMMDevice, DeviceInfo)> {
    let e = enumerator()?;
    let dev = match id {
        Some(id) => {
            let w: Vec<u16> = id.encode_utf16().chain(Some(0)).collect();
            unsafe { e.GetDevice(PCWSTR(w.as_ptr())) }.context("device not found (unplugged?)")?
        }
        None => unsafe { e.GetDefaultAudioEndpoint(dir.flow(), eConsole) }
            .context("no default device")?,
    };
    let state = unsafe { dev.GetState()? };
    if state != DEVICE_STATE_ACTIVE {
        bail!("device is disabled or unplugged");
    }
    let info = DeviceInfo { id: device_id(&dev)?, name: device_name(&dev)? };
    Ok((dev, info))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleKind {
    F32,
    I16,
    I24,
    I32,
}

/// Owned copy of the device's shared-mode mix format.
pub struct Format {
    raw: Vec<u8>, // WAVEFORMATEX (+ extension), 8-byte aligned storage below
    pub rate: u32,
    pub channels: usize,
    pub kind: SampleKind,
    pub block_align: usize,
}

impl Format {
    unsafe fn from_ptr(p: *const WAVEFORMATEX) -> Result<Self> {
        let wf = ptr::read_unaligned(p);
        let total = std::mem::size_of::<WAVEFORMATEX>() + wf.cbSize as usize;
        let mut raw = vec![0u8; total.max(std::mem::size_of::<WAVEFORMATEXTENSIBLE>())];
        ptr::copy_nonoverlapping(p as *const u8, raw.as_mut_ptr(), total);
        let tag = wf.wFormatTag as u32;
        let bits = wf.wBitsPerSample;
        let kind = if tag == WAVE_FORMAT_IEEE_FLOAT && bits == 32 {
            SampleKind::F32
        } else if tag == WAVE_FORMAT_EXTENSIBLE && wf.cbSize >= 22 {
            let ext = ptr::read_unaligned(p as *const WAVEFORMATEXTENSIBLE);
            let sub = ext.SubFormat;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                SampleKind::F32
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM {
                match bits {
                    16 => SampleKind::I16,
                    24 => SampleKind::I24,
                    32 => SampleKind::I32,
                    b => bail!("unsupported PCM bit depth {b}"),
                }
            } else {
                bail!("unsupported sample format")
            }
        } else if tag == WAVE_FORMAT_PCM {
            match bits {
                16 => SampleKind::I16,
                24 => SampleKind::I24,
                32 => SampleKind::I32,
                b => bail!("unsupported PCM bit depth {b}"),
            }
        } else {
            bail!("unsupported format tag {tag:#x}")
        };
        let rate = wf.nSamplesPerSec;
        let channels = wf.nChannels as usize;
        let block_align = wf.nBlockAlign as usize;
        if rate == 0 || channels == 0 || block_align == 0 {
            bail!("invalid audio format reported by WASAPI: rate={rate} ch={channels} block_align={block_align}");
        }
        Ok(Self {
            raw,
            rate,
            channels,
            kind,
            block_align,
        })
    }

    fn as_ptr(&self) -> *const WAVEFORMATEX {
        self.raw.as_ptr() as *const WAVEFORMATEX
    }

    /// Standard 48 kHz stereo 32-bit IEEE float format for Windows 11 Process Loopback capture.
    fn f32_48k_stereo() -> Self {
        let wf = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
            nChannels: 2,
            nSamplesPerSec: 48_000,
            nAvgBytesPerSec: 48_000 * 2 * 4,
            nBlockAlign: 8,
            wBitsPerSample: 32,
            cbSize: 0,
        };
        let mut raw = vec![0u8; std::mem::size_of::<WAVEFORMATEX>()];
        unsafe {
            ptr::copy_nonoverlapping(
                &wf as *const WAVEFORMATEX as *const u8,
                raw.as_mut_ptr(),
                raw.len(),
            );
        }
        Self {
            raw,
            rate: 48_000,
            channels: 2,
            kind: SampleKind::F32,
            block_align: 8,
        }
    }
}

#[windows::core::implement(IActivateAudioInterfaceCompletionHandler, IAgileObject)]
struct ProcessLoopbackHandler {
    done: Arc<Event>,
}

impl IAgileObject_Impl for ProcessLoopbackHandler_Impl {}

impl IActivateAudioInterfaceCompletionHandler_Impl for ProcessLoopbackHandler_Impl {
    fn ActivateCompleted(
        &self,
        _op: windows::core::Ref<'_, IActivateAudioInterfaceAsyncOperation>,
    ) -> windows::core::Result<()> {
        unsafe {
            let _ = SetEvent(self.done.0);
        }
        Ok(())
    }
}

fn mix_format(client: &IAudioClient) -> Result<Format> {
    unsafe {
        let p = client.GetMixFormat()?;
        let f = Format::from_ptr(p);
        CoTaskMemFree(Some(p as *const _));
        f
    }
}

struct Event(HANDLE);
// SAFETY: Win32 Event HANDLEs are thread-safe kernel objects valid across threads until CloseHandle.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
impl Event {
    fn new() -> Result<Self> {
        Ok(Event(unsafe { CreateEventW(None, false, false, None)? }))
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// Decodes interleaved device samples to f32.
fn decode(kind: SampleKind, data: *const u8, samples: usize, out: &mut Vec<f32>) {
    unsafe {
        match kind {
            SampleKind::F32 => {
                out.extend_from_slice(std::slice::from_raw_parts(data as *const f32, samples))
            }
            SampleKind::I16 => out.extend(
                std::slice::from_raw_parts(data as *const i16, samples)
                    .iter()
                    .map(|&v| v as f32 / 32768.0),
            ),
            SampleKind::I32 => out.extend(
                std::slice::from_raw_parts(data as *const i32, samples)
                    .iter()
                    .map(|&v| v as f32 / 2147483648.0),
            ),
            SampleKind::I24 => {
                let b = std::slice::from_raw_parts(data, samples * 3);
                out.extend(b.chunks_exact(3).map(|c| {
                    let v = ((c[0] as i32) << 8 | (c[1] as i32) << 16 | (c[2] as i32) << 24) >> 8;
                    v as f32 / 8388608.0
                }));
            }
        }
    }
}

/// Encodes f32 samples to the device format.
fn encode(kind: SampleKind, src: &[f32], data: *mut u8) {
    unsafe {
        match kind {
            SampleKind::F32 => {
                std::slice::from_raw_parts_mut(data as *mut f32, src.len()).copy_from_slice(src)
            }
            SampleKind::I16 => {
                let d = std::slice::from_raw_parts_mut(data as *mut i16, src.len());
                for (o, &s) in d.iter_mut().zip(src) {
                    *o = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                }
            }
            SampleKind::I32 => {
                let d = std::slice::from_raw_parts_mut(data as *mut i32, src.len());
                for (o, &s) in d.iter_mut().zip(src) {
                    *o = (s.clamp(-1.0, 1.0) as f64 * 2147483647.0).round() as i32;
                }
            }
            SampleKind::I24 => {
                let d = std::slice::from_raw_parts_mut(data, src.len() * 3);
                for (o, &s) in d.chunks_exact_mut(3).zip(src) {
                    let v = (s.clamp(-1.0, 1.0) * 8388607.0).round() as i32;
                    o[0] = v as u8;
                    o[1] = (v >> 8) as u8;
                    o[2] = (v >> 16) as u8;
                }
            }
        }
    }
}

pub struct CapturePacketInfo {
    /// Frames appended by this read.
    pub frames: usize,
    /// The driver reported a gap (we were too slow, or the device glitched).
    pub discontinuity: bool,
    /// QPC time (100 ns units) of the first frame of the first packet read, if any.
    pub first_qpc: Option<u64>,
}

/// A shared-mode capture stream (microphone, or loopback of an output device for testing).
pub struct Capture {
    client: IAudioClient,
    cap: IAudioCaptureClient,
    event: Option<Event>,
    pub format: Format,
    pub device: DeviceInfo,
    pub period_frames: u32,
    pub buffer_frames: u32,
}

impl Capture {
    /// Opens `id` (None = Windows default). `loopback` = record what an output device plays
    /// (`id` must then be a render device). `event` = event-driven (else poll with `read`).
    pub fn open(id: Option<&str>, loopback: bool, event: bool) -> Result<Self> {
        let dir = if loopback { Dir::Render } else { Dir::Capture };
        let (dev, device) = get_device(dir, id)?;
        unsafe {
            let client: IAudioClient = dev.Activate(CLSCTX_ALL, None)?;
            let format = mix_format(&client)?;
            let mut flags = 0u32;
            if event {
                flags |= AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
            }
            if loopback {
                flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
            }
            // 100 ms buffer: headroom only, does not add latency.
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 1_000_000, 0, format.as_ptr(), None)
                .context("initialising capture stream")?;
            let ev = if event {
                let ev = Event::new()?;
                client.SetEventHandle(ev.0)?;
                Some(ev)
            } else {
                None
            };
            let mut def = 0i64;
            client.GetDevicePeriod(Some(&mut def), None)?;
            let period_frames = (def as u64 * format.rate as u64 / 10_000_000) as u32;
            let buffer_frames = client.GetBufferSize()?;
            let cap: IAudioCaptureClient = client.GetService()?;
            Ok(Self { client, cap, event: ev, format, device, period_frames, buffer_frames })
        }
    }

    /// Windows 10 (20348+) / Windows 11 native WASAPI Process Loopback capture:
    /// - `include == true`: capture ONLY audio from `target_pid` and its entire process tree
    ///   (e.g. `Discord.exe`, `opera.exe`, `Spotify.exe`) — 0% bleed from games/music/Voice!
    /// - `include == false`: capture ALL desktop audio EXCEPT `target_pid`'s process tree
    ///   (pass `std::process::id()` so Voice can NEVER self-loop its own Hear myself / preview!).
    pub fn open_process_loopback(target_pid: u32, include: bool, label: &str) -> Result<Self> {
        let mode = if include {
            PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
        } else {
            PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE
        };
        let mut params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: target_pid,
                    ProcessLoopbackMode: mode,
                },
            },
        };
        let pv = ManuallyDrop::new(PROPVARIANT {
            Anonymous: PROPVARIANT_0 {
                Anonymous: ManuallyDrop::new(PROPVARIANT_0_0 {
                    vt: VT_BLOB,
                    wReserved1: 0,
                    wReserved2: 0,
                    wReserved3: 0,
                    Anonymous: PROPVARIANT_0_0_0 {
                        blob: BLOB {
                            cbSize: std::mem::size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
                            pBlobData: (&mut params as *mut AUDIOCLIENT_ACTIVATION_PARAMS) as *mut u8,
                        },
                    },
                }),
            },
        });

        let done = Arc::new(Event::new()?);
        let handler: IActivateAudioInterfaceCompletionHandler =
            ProcessLoopbackHandler { done: Arc::clone(&done) }.into();

        unsafe {
            let op = ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                &IAudioClient::IID,
                Some(&*pv as *const PROPVARIANT),
                &handler,
            )
            .context("ActivateAudioInterfaceAsync(PROCESS_LOOPBACK) requires Windows 10 20348+ / Windows 11")?;

            let waited = WaitForSingleObject(done.0, 5_000);
            if waited != WAIT_OBJECT_0 {
                bail!("Process loopback activation timed out");
            }

            let mut hr = windows::core::HRESULT(0);
            let mut unk: Option<windows::core::IUnknown> = None;
            op.GetActivateResult(&mut hr, &mut unk)?;
            hr.ok().context("Process loopback activation returned error")?;
            let client: IAudioClient = unk
                .ok_or_else(|| anyhow!("Process loopback returned null interface"))?
                .cast()?;

            // GetMixFormat() returns E_NOTIMPL on process loopback; request 48 kHz stereo f32 directly!
            let format = Format::f32_48k_stereo();
            let flags = AUDCLNT_STREAMFLAGS_LOOPBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 1_000_000, 0, format.as_ptr(), None)
                .context("initialising process loopback capture stream")?;

            let mut def = 0i64;
            let period_frames = if client.GetDevicePeriod(Some(&mut def), None).is_ok() && def > 0 {
                (def as u64 * format.rate as u64 / 10_000_000) as u32
            } else {
                480
            };
            let buffer_frames = client.GetBufferSize().unwrap_or(4800);
            let cap: IAudioCaptureClient = client.GetService()?;
            let device = DeviceInfo {
                id: format!("proc:{}:{target_pid}", if include { "inc" } else { "exc" }),
                name: label.to_string(),
            };
            Ok(Self { client, cap, event: None, format, device, period_frames, buffer_frames })
        }
    }

    pub fn start(&self) -> Result<()> {
        unsafe { self.client.Start()? };
        Ok(())
    }

    pub fn stop(&self) {
        unsafe {
            let _ = self.client.Stop();
        }
    }

    /// Waits for the next packet event. Returns false on timeout.
    pub fn wait(&self, timeout_ms: u32) -> bool {
        match &self.event {
            Some(ev) => unsafe { WaitForSingleObject(ev.0, timeout_ms) == WAIT_OBJECT_0 },
            None => {
                std::thread::sleep(std::time::Duration::from_millis(timeout_ms.min(5) as u64));
                true
            }
        }
    }

    /// Stream latency reported by the driver (100 ns units).
    pub fn stream_latency_hns(&self) -> i64 {
        unsafe { self.client.GetStreamLatency().unwrap_or(0) }
    }

    /// Reads every available packet, appending interleaved f32 samples to `out`.
    pub fn read(&mut self, out: &mut Vec<f32>) -> Result<CapturePacketInfo> {
        let mut info = CapturePacketInfo { frames: 0, discontinuity: false, first_qpc: None };
        unsafe {
            loop {
                let n = self.cap.GetNextPacketSize()?;
                if n == 0 {
                    break;
                }
                let mut data: *mut u8 = ptr::null_mut();
                let mut frames = 0u32;
                let mut flags = 0u32;
                let mut qpc = 0u64;
                self.cap.GetBuffer(&mut data, &mut frames, &mut flags, None, Some(&mut qpc))?;
                if info.first_qpc.is_none() {
                    info.first_qpc = Some(qpc);
                }
                let samples = frames as usize * self.format.channels;
                if flags & (AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32) != 0 {
                    info.discontinuity = true;
                }
                if flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 || data.is_null() {
                    out.resize(out.len() + samples, 0.0);
                } else {
                    decode(self.format.kind, data, samples, out);
                }
                self.cap.ReleaseBuffer(frames)?;
                info.frames += frames as usize;
            }
        }
        Ok(info)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A shared-mode, event-driven render stream.
pub struct Render {
    client: IAudioClient,
    render: IAudioRenderClient,
    clock: Option<(IAudioClock, u64)>,
    event: Event,
    pub format: Format,
    pub device: DeviceInfo,
    /// Engine period in frames (how often we are woken up).
    pub period_frames: u32,
    pub buffer_frames: u32,
    pub low_latency: bool,
    scratch: Vec<f32>,
}

impl Render {
    pub fn open(id: Option<&str>, want_low_latency: bool) -> Result<Self> {
        let (dev, device) = get_device(Dir::Render, id)?;
        unsafe {
            // 1) IAudioClient3 low-latency shared mode.
            if want_low_latency {
                match Self::try_low_latency(&dev) {
                    Ok((client, format, period)) => {
                        return Self::finish(client, format, device, period, true);
                    }
                    Err(e) => log::info!("low-latency mode unavailable on {}: {e:#}", device.name),
                }
            }
            // 2) Classic shared mode. 30 ms buffer; we only keep ~2 periods queued.
            let client: IAudioClient = dev.Activate(CLSCTX_ALL, None)?;
            let format = mix_format(&client)?;
            client
                .Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    300_000,
                    0,
                    format.as_ptr(),
                    None,
                )
                .context("initialising render stream")?;
            let mut def = 0i64;
            client.GetDevicePeriod(Some(&mut def), None)?;
            let period = ((def as u64 * format.rate as u64 + 9_999_999) / 10_000_000) as u32;
            Self::finish(client, format, device, period, false)
        }
    }

    unsafe fn try_low_latency(dev: &IMMDevice) -> Result<(IAudioClient, Format, u32)> {
        let c3: IAudioClient3 = dev.Activate(CLSCTX_ALL, None)?;
        let client: IAudioClient = c3.cast()?;
        let format = mix_format(&client)?;
        let (mut def, mut fund, mut minp, mut maxp) = (0u32, 0u32, 0u32, 0u32);
        c3.GetSharedModeEnginePeriod(format.as_ptr(), &mut def, &mut fund, &mut minp, &mut maxp)?;
        if minp == 0 || minp >= def {
            bail!("driver offers no period below the default ({def} frames)");
        }
        // Smallest period that is still >= ~2.5 ms: tiny periods only burn CPU for no audible gain.
        let floor = format.rate / 400;
        let mut period = minp;
        while period < floor && period + fund <= maxp {
            period += fund;
        }
        c3.InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK, period, format.as_ptr(), None)?;
        Ok((client, format, period))
    }

    unsafe fn finish(client: IAudioClient, format: Format, device: DeviceInfo, period: u32, low: bool) -> Result<Self> {
        let event = Event::new()?;
        client.SetEventHandle(event.0)?;
        let buffer_frames = client.GetBufferSize()?;
        let render: IAudioRenderClient = client.GetService()?;
        let clock = client
            .GetService::<IAudioClock>()
            .ok()
            .and_then(|c| c.GetFrequency().ok().filter(|f| *f > 0).map(|f| (c, f)));
        Ok(Self {
            client,
            render,
            clock,
            event,
            format,
            device,
            period_frames: period.max(1),
            buffer_frames,
            low_latency: low,
            scratch: Vec::new(),
        })
    }

    pub fn start(&self) -> Result<()> {
        unsafe { self.client.Start()? };
        Ok(())
    }

    pub fn stop(&self) {
        unsafe {
            let _ = self.client.Stop();
        }
    }

    pub fn wait(&self, timeout_ms: u32) -> bool {
        unsafe { WaitForSingleObject(self.event.0, timeout_ms) == WAIT_OBJECT_0 }
    }

    /// Frames queued in the device buffer that have not been played yet.
    pub fn padding(&self) -> Result<u32> {
        Ok(unsafe { self.client.GetCurrentPadding()? })
    }

    pub fn stream_latency_hns(&self) -> i64 {
        unsafe { self.client.GetStreamLatency().unwrap_or(0) }
    }

    /// (frames played so far "at the speaker", QPC time of that reading in 100 ns), from
    /// IAudioClock. Used by the test tool to calibrate timestamps.
    pub fn clock_position(&self) -> Result<(f64, u64)> {
        let (clock, freq) = self.clock.as_ref().ok_or_else(|| anyhow!("no audio clock"))?;
        unsafe {
            let (mut pos, mut qpc) = (0u64, 0u64);
            clock.GetPosition(&mut pos, Some(&mut qpc))?;
            Ok((pos as f64 * self.format.rate as f64 / *freq as f64, qpc))
        }
    }

    /// Writes `mono.len()` frames, duplicating the mono signal onto every device channel.
    pub fn write_mono(&mut self, mono: &[f32]) -> Result<()> {
        if mono.is_empty() {
            return Ok(());
        }
        let frames = mono.len() as u32;
        let ch = self.format.channels;
        self.scratch.clear();
        self.scratch.reserve(mono.len() * ch);
        for &s in mono {
            for _ in 0..ch {
                self.scratch.push(s);
            }
        }
        unsafe {
            let data = self.render.GetBuffer(frames)?;
            if data.is_null() {
                return Err(anyhow!("render buffer is null"));
            }
            encode(self.format.kind, &self.scratch, data);
            self.render.ReleaseBuffer(frames, 0)?;
        }
        Ok(())
    }
}

impl Drop for Render {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Shared-mode engine periods a device supports (default, fundamental, min, max) in frames,
/// via IAudioClient3. min < default means the driver supports low-latency shared mode.
pub fn engine_periods(dir: Dir, id: &str) -> Result<(u32, u32, u32, u32)> {
    let (dev, _) = get_device(dir, Some(id))?;
    unsafe {
        let c3: IAudioClient3 = dev.Activate(CLSCTX_ALL, None)?;
        let client: IAudioClient = c3.cast()?;
        let format = mix_format(&client)?;
        let (mut a, mut b, mut c, mut d) = (0u32, 0u32, 0u32, 0u32);
        c3.GetSharedModeEnginePeriod(format.as_ptr(), &mut a, &mut b, &mut c, &mut d)?;
        Ok((a, b, c, d))
    }
}

/// QueryPerformanceCounter in 100 ns units (same clock as WASAPI packet timestamps).
pub fn qpc_now_hns() -> u64 {
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let (mut c, mut f) = (0i64, 0i64);
    unsafe {
        let _ = QueryPerformanceCounter(&mut c);
        let _ = QueryPerformanceFrequency(&mut f);
    }
    (c as u128 * 10_000_000 / f.max(1) as u128) as u64
}

/// Names that identify a VB-Audio Virtual Cable playback endpoint (the cable's "input" side).
pub fn is_vb_cable_render(name: &str) -> bool {
    let n = name.to_lowercase();
    n.contains("vb-audio virtual cable") || n.starts_with("cable input")
}

/// Information about a running desktop app eligible for Windows 11 Per-App Process Loopback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioAppInfo {
    pub exe: String,
    pub display_name: String,
    pub root_pid: u32,
    pub is_playing: bool,
    pub has_audio_session: bool,
}

fn friendly_app_name(exe: &str) -> String {
    let stem = exe
        .strip_suffix(".exe")
        .or_else(|| exe.strip_suffix(".EXE"))
        .unwrap_or(exe);
    match stem.to_lowercase().as_str() {
        "discord" | "discordptb" | "discordcanary" => "Discord".to_string(),
        "opera" => "Opera GX".to_string(),
        "zen" => "Zen Browser".to_string(),
        "chrome" => "Google Chrome".to_string(),
        "msedge" => "Microsoft Edge".to_string(),
        "firefox" => "Firefox".to_string(),
        "brave" => "Brave".to_string(),
        "spotify" => "Spotify".to_string(),
        "vlc" => "VLC Media Player".to_string(),
        "zoom" => "Zoom".to_string(),
        "ms-teams" | "teams" => "Microsoft Teams".to_string(),
        "whatsapp" => "WhatsApp".to_string(),
        "telegram" => "Telegram".to_string(),
        "robloxplayerbeta" => "Roblox".to_string(),
        "valorant-win64-shipping" => "VALORANT".to_string(),
        "cs2" => "Counter-Strike 2".to_string(),
        "league of legends" => "League of Legends".to_string(),
        "obs64" => "OBS Studio".to_string(),
        _ => {
            let mut chs = stem.chars();
            match chs.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chs.as_str(),
                None => exe.to_string(),
            }
        }
    }
}

fn is_ignored_system_exe(exe_low: &str) -> bool {
    matches!(
        exe_low,
        "system"
            | "registry"
            | "smss.exe"
            | "csrss.exe"
            | "wininit.exe"
            | "services.exe"
            | "lsass.exe"
            | "svchost.exe"
            | "fontdrvhost.exe"
            | "dwm.exe"
            | "winlogon.exe"
            | "sihost.exe"
            | "taskhostw.exe"
            | "explorer.exe"
            | "searchhost.exe"
            | "startmenuexperiencehost.exe"
            | "runtimebroker.exe"
            | "shellexperiencehost.exe"
            | "textinputhost.exe"
            | "ctfmon.exe"
            | "conhost.exe"
            | "audiodg.exe"
            | "spoolsv.exe"
            | "wmiprvse.exe"
            | "dllhost.exe"
            | "applicationframehost.exe"
            | "securityhealthsystray.exe"
            | "securityhealthservice.exe"
            | "msmpeng.exe"
            | "voice.exe"
            | "voice-probe.exe"
            | "python.exe"
            | "pythonw.exe"
    )
}

fn snapshot_processes() -> Vec<(u32, u32, String)> {
    let mut out = Vec::new();
    unsafe {
        let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
            return out;
        };
        let mut entry = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if Process32FirstW(snap, &mut entry).is_ok() {
            loop {
                let end = entry
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExeFile.len());
                let exe = String::from_utf16_lossy(&entry.szExeFile[..end]);
                if entry.th32ProcessID != 0 && !exe.is_empty() {
                    out.push((entry.th32ProcessID, entry.th32ParentProcessID, exe));
                }
                if Process32NextW(snap, &mut entry).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }
    out
}

/// Inspects active Windows audio sessions across all active render devices.
/// Returns `(all_session_pids, actively_playing_pids)`.
fn active_audio_session_pids() -> (HashSet<u32>, HashSet<u32>) {
    let mut sessions = HashSet::new();
    let mut playing = HashSet::new();
    unsafe {
        let Ok(enumerator): windows::core::Result<IMMDeviceEnumerator> =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
        else {
            return (sessions, playing);
        };
        let Ok(coll) = enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) else {
            return (sessions, playing);
        };
        let dev_count = coll.GetCount().unwrap_or(0);
        for d in 0..dev_count {
            let Ok(dev) = coll.Item(d) else { continue };
            let Ok(mgr) = dev.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) else {
                continue;
            };
            let Ok(en) = mgr.GetSessionEnumerator() else {
                continue;
            };
            let count = en.GetCount().unwrap_or(0);
            for i in 0..count {
                let Ok(ctrl) = en.GetSession(i) else { continue };
                let Ok(ctrl2) = ctrl.cast::<IAudioSessionControl2>() else { continue };
                if ctrl2.IsSystemSoundsSession() == windows::Win32::Foundation::S_OK {
                    continue;
                }
                if let Ok(pid) = ctrl2.GetProcessId() {
                    if pid != 0 {
                        sessions.insert(pid);
                        if ctrl.GetState().ok() == Some(AudioSessionStateActive) {
                            playing.insert(pid);
                        }
                    }
                }
            }
        }
    }
    (sessions, playing)
}

fn find_tree_root(pid: u32, by_pid: &HashMap<u32, (u32, String)>) -> u32 {
    let Some((_, exe)) = by_pid.get(&pid) else { return pid };
    let target_low = exe.to_lowercase();
    let mut cur = pid;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        if let Some((ppid, _)) = by_pid.get(&cur) {
            if let Some((_, pexe)) = by_pid.get(ppid) {
                if pexe.to_lowercase() == target_low {
                    cur = *ppid;
                    continue;
                }
            }
        }
        break;
    }
    cur
}

/// Resolves the root process-tree PID for an executable name (e.g. "Discord.exe"),
/// preferring the tree that owns an active Windows audio session.
pub fn resolve_app_root_pid(exe_name: &str) -> Option<u32> {
    let target_low = exe_name.to_lowercase();
    let procs = snapshot_processes();
    let by_pid: HashMap<u32, (u32, String)> = procs
        .iter()
        .map(|(pid, ppid, exe)| (*pid, (*ppid, exe.clone())))
        .collect();
    let (session_pids, playing_pids) = active_audio_session_pids();

    let mut matching: Vec<u32> = procs
        .iter()
        .filter(|(_, _, exe)| exe.to_lowercase() == target_low)
        .map(|(pid, _, _)| *pid)
        .collect();
    if matching.is_empty() {
        return None;
    }

    // 1. Prefer the root of a process currently playing audio
    for &pid in &matching {
        if playing_pids.contains(&pid) {
            return Some(find_tree_root(pid, &by_pid));
        }
    }
    // 2. Otherwise prefer the root of a process with an active audio session
    for &pid in &matching {
        if session_pids.contains(&pid) {
            return Some(find_tree_root(pid, &by_pid));
        }
    }
    // 3. Otherwise pick the topmost root (lowest PID among roots)
    matching.sort_unstable();
    let mut roots: Vec<u32> = matching
        .iter()
        .map(|&pid| find_tree_root(pid, &by_pid))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    roots.first().copied()
}

/// Lists apps eligible for Per-App Direct Audio Loopback (active audio apps first, then well-known chat/media apps).
pub fn list_audio_apps() -> Vec<AudioAppInfo> {
    let procs = snapshot_processes();
    let by_pid: HashMap<u32, (u32, String)> = procs
        .iter()
        .map(|(pid, ppid, exe)| (*pid, (*ppid, exe.clone())))
        .collect();
    let (session_pids, playing_pids) = active_audio_session_pids();
    let self_pid = std::process::id();

    let known_media_chat: HashSet<&str> = [
        "discord.exe",
        "discordptb.exe",
        "discordcanary.exe",
        "opera.exe",
        "zen.exe",
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "spotify.exe",
        "vlc.exe",
        "zoom.exe",
        "ms-teams.exe",
        "teams.exe",
        "whatsapp.exe",
        "telegram.exe",
        "robloxplayerbeta.exe",
        "valorant-win64-shipping.exe",
        "cs2.exe",
        "obs64.exe",
        "comet.exe",
    ]
    .into_iter()
    .collect();

    let mut by_exe: HashMap<String, AudioAppInfo> = HashMap::new();
    for (pid, _, exe) in &procs {
        if *pid == self_pid {
            continue;
        }
        let low = exe.to_lowercase();
        if is_ignored_system_exe(&low) {
            continue;
        }
        let has_sess = session_pids.contains(pid);
        let is_play = playing_pids.contains(pid);
        if !has_sess && !known_media_chat.contains(low.as_str()) {
            continue;
        }
        let root = find_tree_root(*pid, &by_pid);
        let entry = by_exe.entry(low).or_insert_with(|| AudioAppInfo {
            exe: exe.clone(),
            display_name: friendly_app_name(exe),
            root_pid: root,
            is_playing: false,
            has_audio_session: false,
        });
        if is_play {
            entry.is_playing = true;
            entry.has_audio_session = true;
            entry.root_pid = root;
        } else if has_sess && !entry.is_playing {
            entry.has_audio_session = true;
            entry.root_pid = root;
        }
    }

    let mut list: Vec<AudioAppInfo> = by_exe.into_values().collect();
    list.sort_by(|a, b| {
        b.is_playing
            .cmp(&a.is_playing)
            .then_with(|| b.has_audio_session.cmp(&a.has_audio_session))
            .then_with(|| a.display_name.to_lowercase().cmp(&b.display_name.to_lowercase()))
    });
    list
}
