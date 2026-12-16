//! Pure-Rust Zero-Python `AudioVAEV2` (16 kHz -> 64-dim latent encoder & 48 kHz streaming decoder).
//!
//! Loads all 312 tensors directly from `openbmb/VoxCPM2/audiovae.pth` via
//! `voice_ai::pth_reader::PthArchive` (strictly non-executing static pickle parser — ZERO Python,
//! ZERO arbitrary code execution), pre-folds every PyTorch `weight_norm(dim=0)` pair
//! (`weight_g`, `weight_v`) into fused FP32 convolution weights on CPU at load time, and runs
//! end-to-end FP32 GPU inference via [`crate::voxcpm_kernels::VoxCpmKernels`].
//!
//! Public GPU API:
//! - [`AudioVaeV2::encode_16k`]: encodes 16 kHz mono audio into `[T, 64]` FP32 latent features on GPU.
//! - [`AudioVaeV2::encode_16k_patches`]: pads audio to `patch_size * hop_length` (matching VoxCPM2
//!   reference prompt caching) and returns `(DeviceBuffer [T, 64], n_patches)`.
//! - [`AudioVaeV2::decode_48k`]: stateless/offline decode of `[T, 64]` GPU latents into 48 kHz PCM.
//! - [`AudioVaeV2::decode_48k_streaming`]: CUDA-Graphed stateful zero-click streaming chunk decode
//!   carrying all 26 causal conv & transpose-conv history buffers in GPU VRAM (~0.6 MB total).

use std::path::Path;
use std::sync::Arc;

use voice_ai::cuda_driver::{
    CudaDevice, CudaError, CudaGraphExec, CudaStream, DeviceBuffer, NvrtcCompiler,
    StreamCaptureMode,
};
use voice_ai::kernels::f32_slice_as_bytes;

pub use crate::config::{AudioVaeConfig, AudioVaeError};
pub use crate::weights::AudioVaeWeightsCpu;

use crate::voxcpm_kernels::VoxCpmKernels;
use crate::weights::{FoldedConv1dCpu, FoldedConvTranspose1dCpu, ResidualUnitCpu};

// ---------------------------------------------------------------------------
// GPU-Resident Weight & Streaming State Structures

struct Conv1dGpu {
    in_ch: i32,
    out_ch: i32,
    kernel_size: i32,
    stride: i32,
    dilation: i32,
    groups: i32,
    pad_left: i32,
    weight: DeviceBuffer,
    bias: DeviceBuffer,
}

impl Conv1dGpu {
    fn upload(dev: &CudaDevice, cpu: &FoldedConv1dCpu) -> Result<Self, CudaError> {
        Ok(Self {
            in_ch: cpu.in_ch as i32,
            out_ch: cpu.out_ch as i32,
            kernel_size: cpu.kernel_size as i32,
            stride: cpu.stride as i32,
            dilation: cpu.dilation as i32,
            groups: cpu.groups as i32,
            pad_left: cpu.pad_left as i32,
            weight: dev.upload_bytes(f32_slice_as_bytes(&cpu.weight))?,
            bias: dev.upload_bytes(f32_slice_as_bytes(&cpu.bias))?,
        })
    }
}

struct ConvTranspose1dGpu {
    in_ch: i32,
    out_ch: i32,
    kernel_size: i32,
    n_taps: i32,
    stride: i32,
    groups: i32,
    weight_repacked: DeviceBuffer,
    bias: DeviceBuffer,
}

impl ConvTranspose1dGpu {
    fn upload(dev: &CudaDevice, cpu: &FoldedConvTranspose1dCpu) -> Result<Self, CudaError> {
        // Pre-repack PyTorch [in_ch, out_per_group, K] -> [groups, stride, n_taps, out_per_group, in_per_group]
        // so conv_transpose1d_repacked_f32 streams weights with 100% coalesced float4 loads!
        let groups = cpu.groups;
        let stride = cpu.stride;
        let k_size = cpu.kernel_size;
        let n_taps = (k_size + stride - 1) / stride;
        let in_per_g = cpu.in_ch / groups;
        let out_per_g = cpu.out_ch / groups;
        let mut repacked = vec![0.0f32; groups * stride * n_taps * out_per_g * in_per_g];
        for g in 0..groups {
            for phase in 0..stride {
                for tap in 0..n_taps {
                    let k = phase + tap * stride;
                    if k >= k_size {
                        continue;
                    }
                    let dst_tap = (((g * stride + phase) * n_taps + tap) * out_per_g) * in_per_g;
                    for oc in 0..out_per_g {
                        let dst_oc = dst_tap + oc * in_per_g;
                        for ic in 0..in_per_g {
                            let src_idx = (((g * in_per_g + ic) * out_per_g + oc) * k_size) + k;
                            repacked[dst_oc + ic] = cpu.weight[src_idx];
                        }
                    }
                }
            }
        }
        Ok(Self {
            in_ch: cpu.in_ch as i32,
            out_ch: cpu.out_ch as i32,
            kernel_size: k_size as i32,
            n_taps: n_taps as i32,
            stride: stride as i32,
            groups: groups as i32,
            weight_repacked: dev.upload_bytes(f32_slice_as_bytes(&repacked))?,
            bias: dev.upload_bytes(f32_slice_as_bytes(&cpu.bias))?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.weight_repacked.byte_len() + self.bias.byte_len()
    }
}

struct ResidualUnitGpu {
    dim: i32,
    snake0_alpha: DeviceBuffer,
    conv_dw: Conv1dGpu,
    snake1_alpha: DeviceBuffer,
    conv_pw: Conv1dGpu,
}

impl ResidualUnitGpu {
    fn upload(dev: &CudaDevice, cpu: &ResidualUnitCpu) -> Result<Self, CudaError> {
        Ok(Self {
            dim: cpu.dim as i32,
            snake0_alpha: dev.upload_bytes(f32_slice_as_bytes(&cpu.snake0_alpha))?,
            conv_dw: Conv1dGpu::upload(dev, &cpu.conv_dw)?,
            snake1_alpha: dev.upload_bytes(f32_slice_as_bytes(&cpu.snake1_alpha))?,
            conv_pw: Conv1dGpu::upload(dev, &cpu.conv_pw)?,
        })
    }
}

struct EncoderBlockGpu {
    res_units: [ResidualUnitGpu; 3],
    snake_alpha: DeviceBuffer,
    downsample: Conv1dGpu,
}

struct DecoderBlockGpu {
    sr_scale: Option<DeviceBuffer>,
    sr_bias: Option<DeviceBuffer>,
    snake_alpha: DeviceBuffer,
    upsample: ConvTranspose1dGpu,
    res_units: [ResidualUnitGpu; 3],
}

/// GPU-resident causal history buffers for zero-click streaming 48 kHz decoding.
struct StreamingDecoderStates {
    dec_in_dw: Option<DeviceBuffer>,
    /// Per decoder block: `(upsample_ctx [in_ch, 1], [res0_dw, res1_dw, res2_dw])`.
    blocks: Vec<(DeviceBuffer, [DeviceBuffer; 3])>,
    dec_final_conv: DeviceBuffer,
}

impl StreamingDecoderStates {
    fn allocate(
        dev: &CudaDevice,
        dec_in_dw: Option<&Conv1dGpu>,
        dec_blocks: &[DecoderBlockGpu],
        dec_final_conv: &Conv1dGpu,
    ) -> Result<Self, CudaError> {
        let dec_in_dw_st = match dec_in_dw {
            Some(c) if c.pad_left > 0 => {
                Some(dev.alloc_bytes((c.in_ch as usize) * (c.pad_left as usize) * 4)?)
            }
            _ => None,
        };
        let mut blocks = Vec::with_capacity(dec_blocks.len());
        for blk in dec_blocks {
            let ctx = ((blk.upsample.kernel_size - 1) / blk.upsample.stride).max(1) as usize;
            let up_st = dev.alloc_bytes((blk.upsample.in_ch as usize) * ctx * 4)?;
            let r0 = dev.alloc_bytes(
                (blk.res_units[0].conv_dw.in_ch as usize)
                    * (blk.res_units[0].conv_dw.pad_left as usize)
                    * 4,
            )?;
            let r1 = dev.alloc_bytes(
                (blk.res_units[1].conv_dw.in_ch as usize)
                    * (blk.res_units[1].conv_dw.pad_left as usize)
                    * 4,
            )?;
            let r2 = dev.alloc_bytes(
                (blk.res_units[2].conv_dw.in_ch as usize)
                    * (blk.res_units[2].conv_dw.pad_left as usize)
                    * 4,
            )?;
            blocks.push((up_st, [r0, r1, r2]));
        }
        let dec_final_conv_st = dev.alloc_bytes(
            (dec_final_conv.in_ch as usize) * (dec_final_conv.pad_left as usize) * 4,
        )?;
        Ok(Self {
            dec_in_dw: dec_in_dw_st,
            blocks,
            dec_final_conv: dec_final_conv_st,
        })
    }

    fn zero_async(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        if let Some(ref mut st) = self.dec_in_dw {
            st.zero_async(stream)?;
        }
        for (up, res) in &mut self.blocks {
            up.zero_async(stream)?;
            for r in res {
                r.zero_async(stream)?;
            }
        }
        self.dec_final_conv.zero_async(stream)?;
        Ok(())
    }
}

/// Complete Pure-Rust GPU `AudioVAEV2` (16 kHz voice encoder + 48 kHz offline/streaming decoder).
///
/// NOTE: Field order guarantees all CUDA Graph, buffer, stream, and module handles drop BEFORE
/// `device: Arc<CudaDevice>` releases the primary CUDA context.
pub struct AudioVaeV2 {
    pub config: AudioVaeConfig,
    // CUDA Graph for fixed 4-frame (1 patch = 7,680 samples @ 48 kHz) stateful streaming decode
    dec4_graph: Option<CudaGraphExec>,
    dec4_out_is_a: bool,
    stream_in_4: DeviceBuffer,
    // Decoder scratch buffers
    dec_buf_a: DeviceBuffer,
    dec_buf_b: DeviceBuffer,
    dec_buf_c: DeviceBuffer,
    dec_pad_buf: DeviceBuffer,
    // Streaming causal conv states (~0.6 MB)
    stream_states: StreamingDecoderStates,
    // Weights
    enc_in_conv: Conv1dGpu,
    enc_blocks: Vec<EncoderBlockGpu>,
    enc_fc_mu: Conv1dGpu,
    dec_in_dw: Option<Conv1dGpu>,
    dec_in_conv: Conv1dGpu,
    dec_blocks: Vec<DecoderBlockGpu>,
    dec_final_snake: DeviceBuffer,
    dec_final_conv: Conv1dGpu,
    // Stream, kernels, and device (device MUST be last!)
    pub stream: CudaStream,
    pub kernels: Arc<VoxCpmKernels>,
    pub device: Arc<CudaDevice>,
}

impl AudioVaeV2 {
    /// Zero-NVRTC standalone constructor loading the embedded portable `compute_75` PTX directly
    /// via `nvcuda.dll` (falling back to NVRTC only if `VOICE_FORCE_NVRTC=1`) and `audiovae.pth`.
    pub fn load<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        pth_path: P,
        config: AudioVaeConfig,
    ) -> Result<Self, AudioVaeError> {
        device.bind_to_thread()?;
        let kernels = Arc::new(VoxCpmKernels::load_auto(&device, None)?);
        Self::load_with_kernels(device, kernels, pth_path, config)
    }

    /// Zero-NVRTC alias matching `voice_ai` `*_ptx` constructors.
    pub fn load_standalone_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        pth_path: P,
        config: AudioVaeConfig,
    ) -> Result<Self, AudioVaeError> {
        Self::load(device, pth_path, config)
    }

    /// Standalone constructor loading embedded PTX by default (falling back to `nvrtc` only when
    /// `VOICE_FORCE_NVRTC=1`) and loading `audiovae.pth`.
    pub fn load_standalone<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        pth_path: P,
        config: AudioVaeConfig,
    ) -> Result<Self, AudioVaeError> {
        device.bind_to_thread()?;
        let kernels = Arc::new(VoxCpmKernels::load_auto(&device, Some(nvrtc))?);
        Self::load_with_kernels(device, kernels, pth_path, config)
    }

    /// Load `AudioVAEV2` from `audiovae.pth`, pre-folding all 312 tensors and capturing the
    /// 4-frame stateful streaming decode CUDA Graph.
    pub fn load_with_kernels<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        kernels: Arc<VoxCpmKernels>,
        pth_path: P,
        config: AudioVaeConfig,
    ) -> Result<Self, AudioVaeError> {
        device.bind_to_thread()?;
        let cpu = AudioVaeWeightsCpu::load_from_pth(pth_path, config)?;
        let stream = device.create_stream()?;

        let enc_in_conv = Conv1dGpu::upload(&device, &cpu.enc_in_conv)?;
        let mut enc_blocks = Vec::with_capacity(cpu.enc_blocks.len());
        for eb in &cpu.enc_blocks {
            enc_blocks.push(EncoderBlockGpu {
                res_units: [
                    ResidualUnitGpu::upload(&device, &eb.res_units[0])?,
                    ResidualUnitGpu::upload(&device, &eb.res_units[1])?,
                    ResidualUnitGpu::upload(&device, &eb.res_units[2])?,
                ],
                snake_alpha: device.upload_bytes(f32_slice_as_bytes(&eb.snake_alpha))?,
                downsample: Conv1dGpu::upload(&device, &eb.downsample)?,
            });
        }
        let enc_fc_mu = Conv1dGpu::upload(&device, &cpu.enc_fc_mu)?;

        let dec_in_dw = match &cpu.dec_in_dw {
            Some(c) => Some(Conv1dGpu::upload(&device, c)?),
            None => None,
        };
        let dec_in_conv = Conv1dGpu::upload(&device, &cpu.dec_in_conv)?;
        let mut dec_blocks = Vec::with_capacity(cpu.dec_blocks.len());
        for db in &cpu.dec_blocks {
            let sr_scale = match &db.sr_scale {
                Some(v) => Some(device.upload_bytes(f32_slice_as_bytes(v))?),
                None => None,
            };
            let sr_bias = match &db.sr_bias {
                Some(v) => Some(device.upload_bytes(f32_slice_as_bytes(v))?),
                None => None,
            };
            dec_blocks.push(DecoderBlockGpu {
                sr_scale,
                sr_bias,
                snake_alpha: device.upload_bytes(f32_slice_as_bytes(&db.snake_alpha))?,
                upsample: ConvTranspose1dGpu::upload(&device, &db.upsample)?,
                res_units: [
                    ResidualUnitGpu::upload(&device, &db.res_units[0])?,
                    ResidualUnitGpu::upload(&device, &db.res_units[1])?,
                    ResidualUnitGpu::upload(&device, &db.res_units[2])?,
                ],
            });
        }
        let dec_final_snake = device.upload_bytes(f32_slice_as_bytes(&cpu.dec_final_snake))?;
        let dec_final_conv = Conv1dGpu::upload(&device, &cpu.dec_final_conv)?;

        let mut stream_states = StreamingDecoderStates::allocate(
            &device,
            dec_in_dw.as_ref(),
            &dec_blocks,
            &dec_final_conv,
        )?;
        stream_states.zero_async(&stream)?;
        stream.synchronize()?;

        let init_dec_bytes = 5 * 1024 * 1024;
        let dec_buf_a = device.alloc_bytes(init_dec_bytes)?;
        let dec_buf_b = device.alloc_bytes(init_dec_bytes)?;
        let dec_buf_c = device.alloc_bytes(init_dec_bytes)?;
        let dec_pad_buf = device.alloc_bytes(init_dec_bytes)?;
        let mut stream_in_4 = device.alloc_bytes(4 * cpu.config.latent_dim * 4)?;
        stream_in_4.zero_async(&stream)?;
        stream.synchronize()?;

        let mut vae = Self {
            config: cpu.config,
            dec4_graph: None,
            dec4_out_is_a: true,
            stream_in_4,
            dec_buf_a,
            dec_buf_b,
            dec_buf_c,
            dec_pad_buf,
            stream_states,
            enc_in_conv,
            enc_blocks,
            enc_fc_mu,
            dec_in_dw,
            dec_in_conv,
            dec_blocks,
            dec_final_snake,
            dec_final_conv,
            stream,
            kernels,
            device,
        };
        vae.capture_dec4_graph()?;
        Ok(vae)
    }

    /// Capture the fixed 4-frame stateful streaming decoder into a single `CudaGraphExec`.
    pub fn capture_dec4_graph(&mut self) -> Result<(), AudioVaeError> {
        self.device.bind_to_thread()?;
        self.ensure_decoder_scratch(4)?;
        let in_ptr = self.stream_in_4.device_ptr();

        // Warmup once
        let out_is_a = self.enqueue_decode_48k_ops(in_ptr, 4, true)?;
        self.stream.synchronize()?;

        // Capture
        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let cap_res = self.enqueue_decode_48k_ops(in_ptr, 4, true);
        let graph = self.stream.end_capture()?;
        cap_res?;
        self.dec4_graph = Some(graph.instantiate(0)?);
        self.dec4_out_is_a = out_is_a;

        // Reset streaming states after warmup/capture
        self.stream_states.zero_async(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Reset all 26 streaming decoder causal convolution states to zero before a new utterance.
    /// Automatically re-captures the 4-frame CUDA Graph if an oversized offline decode previously
    /// grew the scratch buffers.
    pub fn reset_streaming_state(&mut self) -> Result<(), AudioVaeError> {
        self.device.bind_to_thread()?;
        if self.dec4_graph.is_none() {
            self.capture_dec4_graph()?;
        } else {
            self.stream_states.zero_async(&self.stream)?;
        }
        Ok(())
    }

    /// Total GPU device buffer bytes explicitly allocated by `AudioVaeV2` (weights + states + scratch).
    pub fn allocated_vram_bytes(&self) -> usize {
        let conv_b = |c: &Conv1dGpu| c.weight.byte_len() + c.bias.byte_len();
        let ru_b = |r: &ResidualUnitGpu| {
            r.snake0_alpha.byte_len()
                + conv_b(&r.conv_dw)
                + r.snake1_alpha.byte_len()
                + conv_b(&r.conv_pw)
        };
        let mut total = self.stream_in_4.byte_len()
            + self.dec_buf_a.byte_len()
            + self.dec_buf_b.byte_len()
            + self.dec_buf_c.byte_len()
            + self.dec_pad_buf.byte_len()
            + conv_b(&self.enc_in_conv)
            + conv_b(&self.enc_fc_mu)
            + self.dec_in_dw.as_ref().map_or(0, conv_b)
            + conv_b(&self.dec_in_conv)
            + self.dec_final_snake.byte_len()
            + conv_b(&self.dec_final_conv);
        for eb in &self.enc_blocks {
            total += eb.snake_alpha.byte_len() + conv_b(&eb.downsample);
            for r in &eb.res_units {
                total += ru_b(r);
            }
        }
        for db in &self.dec_blocks {
            total += db.sr_scale.as_ref().map_or(0, DeviceBuffer::byte_len)
                + db.sr_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
                + db.snake_alpha.byte_len()
                + db.upsample.vram_bytes();
            for r in &db.res_units {
                total += ru_b(r);
            }
        }
        total += self.stream_states.dec_in_dw.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.stream_states.dec_final_conv.byte_len();
        for (up, res) in &self.stream_states.blocks {
            total += up.byte_len() + res.iter().map(DeviceBuffer::byte_len).sum::<usize>();
        }
        total
    }

    /// Encode 16 kHz mono audio into GPU FP32 latent features of shape `[T, 64]`
    /// (where `T = ceil(wav_16k.len() / hop_length)` and `hop_length = 640`).
    pub fn encode_16k(&mut self, wav_16k: &[f32]) -> Result<DeviceBuffer, AudioVaeError> {
        let (buf, _t_frames) = self.encode_16k_inner(wav_16k, self.config.hop_length(), false)?;
        Ok(buf)
    }

    /// Encode 16 kHz mono reference audio padded to a multiple of `patch_size * hop_length`
    /// (`4 * 640 = 2560` samples), returning `(DeviceBuffer [n_patches * patch_size, 64], n_patches)`.
    pub fn encode_16k_patches(
        &mut self,
        wav_16k: &[f32],
        patch_size: usize,
        pad_left: bool,
    ) -> Result<(DeviceBuffer, usize), AudioVaeError> {
        let align = patch_size * self.config.hop_length();
        let (buf, t_frames) = self.encode_16k_inner(wav_16k, align, pad_left)?;
        Ok((buf, t_frames / patch_size))
    }

    fn encode_16k_inner(
        &mut self,
        wav_16k: &[f32],
        pad_multiple: usize,
        pad_left: bool,
    ) -> Result<(DeviceBuffer, usize), AudioVaeError> {
        if wav_16k.is_empty() {
            return Err(AudioVaeError::InvalidArgument("empty 16 kHz audio slice".into()));
        }
        self.device.bind_to_thread()?;

        let rem = wav_16k.len() % pad_multiple;
        let padded_len = if rem == 0 {
            wav_16k.len()
        } else {
            wav_16k.len() + (pad_multiple - rem)
        };
        let mut padded = vec![0.0f32; padded_len];
        if pad_left {
            padded[padded_len - wav_16k.len()..].copy_from_slice(wav_16k);
        } else {
            padded[..wav_16k.len()].copy_from_slice(wav_16k);
        }

        let peak_elems = self.config.encoder_dim * padded_len;
        let peak_bytes = peak_elems * 4;
        let mut buf_a = self.device.alloc_bytes(peak_bytes)?;
        let mut buf_b = self.device.alloc_bytes(peak_bytes)?;
        let buf_c = self.device.alloc_bytes(peak_bytes)?;

        buf_a.copy_from_host_async(f32_slice_as_bytes(&padded), &self.stream)?;
        let mut cur_t = padded_len as i32;

        // encoder.block.0
        self.run_conv1d_stateless(&self.enc_in_conv, buf_a.device_ptr(), buf_b.device_ptr(), cur_t, cur_t)?;
        std::mem::swap(&mut buf_a, &mut buf_b);

        // 4 CausalEncoderBlocks
        for blk in &self.enc_blocks {
            for ru in &blk.res_units {
                self.run_res_unit_stateless(
                    ru,
                    buf_a.device_ptr(),
                    buf_b.device_ptr(),
                    buf_c.device_ptr(),
                    cur_t,
                )?;
            }
            self.kernels.launch_snake1d(
                buf_a.device_ptr(),
                blk.snake_alpha.device_ptr(),
                buf_b.device_ptr(),
                blk.downsample.in_ch,
                cur_t,
                &self.stream,
            )?;
            let next_t = cur_t / blk.downsample.stride;
            self.run_conv1d_stateless(
                &blk.downsample,
                buf_b.device_ptr(),
                buf_a.device_ptr(),
                cur_t,
                next_t,
            )?;
            cur_t = next_t;
        }

        // encoder.fc_mu -> [64, T_frames] in buf_b
        self.run_conv1d_stateless(
            &self.enc_fc_mu,
            buf_a.device_ptr(),
            buf_b.device_ptr(),
            cur_t,
            cur_t,
        )?;

        // Transpose [64, T_frames] -> [T_frames, 64]
        let t_frames = cur_t as usize;
        let out_latents = self.device.alloc_bytes(t_frames * self.config.latent_dim * 4)?;
        self.kernels.launch_transpose_ct_to_tc(
            buf_b.device_ptr(),
            out_latents.device_ptr(),
            self.config.latent_dim as i32,
            cur_t,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        Ok((out_latents, t_frames))
    }

    /// Stateless (offline) decode of GPU FP32 latents `[t_frames, 64]` into 48 kHz mono audio
    /// (`t_frames * 1920` samples).
    pub fn decode_48k(
        &mut self,
        latents: &DeviceBuffer,
        t_frames: usize,
    ) -> Result<Vec<f32>, AudioVaeError> {
        self.decode_48k_impl(latents.device_ptr(), t_frames, false)
    }

    /// CUDA-Graphed stateful streaming decode of GPU FP32 latents `[t_frames, 64]`
    /// (e.g. 1 patch = 4 frames -> 7,680 samples @ 48 kHz = 160 ms), carrying all 26 causal
    /// conv states across calls for bit-exact zero-click streaming synthesis.
    pub fn decode_48k_streaming(
        &mut self,
        latents: &DeviceBuffer,
        t_frames: usize,
    ) -> Result<Vec<f32>, AudioVaeError> {
        if t_frames == 4 && self.dec4_graph.is_some() {
            return self.decode_48k_streaming_4_buf(latents);
        }
        self.decode_48k_impl(latents.device_ptr(), t_frames, true)
    }

    /// Fast CUDA-Graphed 4-frame streaming decode from a GPU FP32 buffer (`[4, 64]`).
    pub(crate) fn decode_48k_streaming_4_buf(
        &mut self,
        latents_4: &DeviceBuffer,
    ) -> Result<Vec<f32>, AudioVaeError> {
        self.device.bind_to_thread()?;
        let need_bytes = 4 * self.config.latent_dim * 4;
        self.stream_in_4
            .copy_from_device_async(latents_4, need_bytes, &self.stream)?;
        let out_is_a = if let Some(ref g) = self.dec4_graph {
            g.launch(&self.stream)?;
            self.dec4_out_is_a
        } else {
            self.enqueue_decode_48k_ops(self.stream_in_4.device_ptr(), 4, true)?
        };
        let out_len = 4 * self.config.decode_chunk_size();
        let mut out_pcm = vec![0.0f32; out_len];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(out_pcm.as_mut_ptr() as *mut u8, out_len * 4)
        };
        let dst_buf = if out_is_a {
            &self.dec_buf_a
        } else {
            &self.dec_buf_b
        };
        dst_buf.copy_to_host_async(out_bytes, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out_pcm)
    }

    fn ensure_decoder_scratch(&mut self, t_frames: usize) -> Result<(), AudioVaeError> {
        let mut peak_elems = self.config.decoder_dim * t_frames;
        let mut t = t_frames;
        for (idx, &s) in self.config.decoder_rates.iter().enumerate() {
            let in_c = self.config.decoder_dim >> idx;
            let out_c = in_c / 2;
            peak_elems = peak_elems.max(in_c * (t + 2));
            t *= s;
            peak_elems = peak_elems.max(out_c * (t + 64));
        }
        let need_bytes = (peak_elems * 4).max(1024 * 1024);
        if self.dec_buf_a.byte_len() < need_bytes {
            // Growing scratch invalidates dec4_graph pointers — invalidate so it re-captures if needed
            self.dec4_graph = None;
            self.dec_buf_a = self.device.alloc_bytes(need_bytes)?;
            self.dec_buf_b = self.device.alloc_bytes(need_bytes)?;
            self.dec_buf_c = self.device.alloc_bytes(need_bytes)?;
            self.dec_pad_buf = self.device.alloc_bytes(need_bytes)?;
        }
        Ok(())
    }

    fn enqueue_decode_48k_ops(
        &self,
        latents_ptr: u64,
        t_frames: usize,
        streaming: bool,
    ) -> Result<bool, AudioVaeError> {
        let mut cur_t = t_frames as i32;
        let ptr_a = self.dec_buf_a.device_ptr();
        let ptr_b = self.dec_buf_b.device_ptr();
        let ptr_c = self.dec_buf_c.device_ptr();
        let ptr_pad = self.dec_pad_buf.device_ptr();

        // 1. Transpose [T_frames, 64] -> [64, T_frames] into buf_a
        self.kernels.launch_transpose_tc_to_ct(
            latents_ptr,
            ptr_a,
            cur_t,
            self.config.latent_dim as i32,
            &self.stream,
        )?;

        // 2. Input convs
        let mut active_is_a = true;
        if let Some(ref dw) = self.dec_in_dw {
            let st_ptr = if streaming {
                self.stream_states.dec_in_dw.as_ref().map(DeviceBuffer::device_ptr)
            } else {
                None
            };
            run_conv1d_opt_state(
                &self.kernels,
                dw,
                ptr_a,
                ptr_b,
                ptr_pad,
                st_ptr,
                cur_t,
                cur_t,
                &self.stream,
            )?;
            active_is_a = false;
        }
        {
            let (src, dst) = if active_is_a { (ptr_a, ptr_b) } else { (ptr_b, ptr_a) };
            run_conv1d_opt_state(
                &self.kernels,
                &self.dec_in_conv,
                src,
                dst,
                ptr_pad,
                None,
                cur_t,
                cur_t,
                &self.stream,
            )?;
            active_is_a = !active_is_a;
        }

        // 3. 6 CausalDecoderBlocks
        for (b_idx, blk) in self.dec_blocks.iter().enumerate() {
            let (cur, tmp) = if active_is_a { (ptr_a, ptr_b) } else { (ptr_b, ptr_a) };
            let in_c = blk.upsample.in_ch;

            if let (Some(ref sc), Some(ref bi)) = (&blk.sr_scale, &blk.sr_bias) {
                self.kernels.launch_sr_scale_bias(
                    cur,
                    sc.device_ptr(),
                    bi.device_ptr(),
                    cur,
                    in_c,
                    cur_t,
                    &self.stream,
                )?;
            }

            self.kernels.launch_snake1d(
                cur,
                blk.snake_alpha.device_ptr(),
                tmp,
                in_c,
                cur_t,
                &self.stream,
            )?;

            let next_t = cur_t * blk.upsample.stride;
            if streaming {
                let up_st = self.stream_states.blocks[b_idx].0.device_ptr();
                let ctx = ((blk.upsample.kernel_size - 1) / blk.upsample.stride).max(1);
                self.kernels
                    .launch_causal_pad(tmp, up_st, ptr_pad, in_c, cur_t, ctx, 0, &self.stream)?;
                self.kernels
                    .launch_copy_tail_state(ptr_pad, up_st, in_c, cur_t, ctx, &self.stream)?;
                self.kernels.launch_conv_transpose1d_repacked(
                    ptr_pad,
                    blk.upsample.weight_repacked.device_ptr(),
                    blk.upsample.bias.device_ptr(),
                    cur,
                    blk.upsample.in_ch,
                    blk.upsample.out_ch,
                    cur_t + ctx,
                    next_t,
                    blk.upsample.n_taps,
                    blk.upsample.stride,
                    blk.upsample.groups,
                    ctx * blk.upsample.stride,
                    &self.stream,
                )?;
            } else {
                self.kernels.launch_conv_transpose1d_repacked(
                    tmp,
                    blk.upsample.weight_repacked.device_ptr(),
                    blk.upsample.bias.device_ptr(),
                    cur,
                    blk.upsample.in_ch,
                    blk.upsample.out_ch,
                    cur_t,
                    next_t,
                    blk.upsample.n_taps,
                    blk.upsample.stride,
                    blk.upsample.groups,
                    0,
                    &self.stream,
                )?;
            }
            cur_t = next_t;

            for (r_idx, ru) in blk.res_units.iter().enumerate() {
                let st_ptr = if streaming {
                    Some(self.stream_states.blocks[b_idx].1[r_idx].device_ptr())
                } else {
                    None
                };
                self.kernels.launch_snake1d(
                    cur,
                    ru.snake0_alpha.device_ptr(),
                    tmp,
                    ru.dim,
                    cur_t,
                    &self.stream,
                )?;
                run_conv1d_opt_state(
                    &self.kernels,
                    &ru.conv_dw,
                    tmp,
                    ptr_c,
                    ptr_pad,
                    st_ptr,
                    cur_t,
                    cur_t,
                    &self.stream,
                )?;
                self.kernels.launch_snake1d(
                    ptr_c,
                    ru.snake1_alpha.device_ptr(),
                    tmp,
                    ru.dim,
                    cur_t,
                    &self.stream,
                )?;
                run_conv1d_opt_state(
                    &self.kernels,
                    &ru.conv_pw,
                    tmp,
                    ptr_c,
                    ptr_pad,
                    None,
                    cur_t,
                    cur_t,
                    &self.stream,
                )?;
                self.kernels
                    .launch_add_f32(cur, ptr_c, cur, ru.dim * cur_t, &self.stream)?;
            }
        }

        // 4. Final Snake1d(32) -> Conv1d(32 -> 1, K=7) -> Tanh()
        let (cur, tmp) = if active_is_a { (ptr_a, ptr_b) } else { (ptr_b, ptr_a) };
        self.kernels.launch_snake1d(
            cur,
            self.dec_final_snake.device_ptr(),
            tmp,
            self.dec_final_conv.in_ch,
            cur_t,
            &self.stream,
        )?;
        let final_st = if streaming {
            Some(self.stream_states.dec_final_conv.device_ptr())
        } else {
            None
        };
        run_conv1d_opt_state(
            &self.kernels,
            &self.dec_final_conv,
            tmp,
            cur,
            ptr_pad,
            final_st,
            cur_t,
            cur_t,
            &self.stream,
        )?;
        self.kernels
            .launch_tanh_f32(cur, cur, cur_t, &self.stream)?;
        Ok(active_is_a)
    }

    fn decode_48k_impl(
        &mut self,
        latents_ptr: u64,
        t_frames: usize,
        streaming: bool,
    ) -> Result<Vec<f32>, AudioVaeError> {
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        self.device.bind_to_thread()?;
        self.ensure_decoder_scratch(t_frames)?;
        let active_is_a = self.enqueue_decode_48k_ops(latents_ptr, t_frames, streaming)?;

        let out_len = t_frames * self.config.decode_chunk_size();
        let mut out_pcm = vec![0.0f32; out_len];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(out_pcm.as_mut_ptr() as *mut u8, out_len * 4)
        };
        let dst_buf = if active_is_a {
            &self.dec_buf_a
        } else {
            &self.dec_buf_b
        };
        dst_buf.copy_to_host_async(out_bytes, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out_pcm)
    }

    fn run_conv1d_stateless(
        &self,
        conv: &Conv1dGpu,
        x_ptr: u64,
        y_ptr: u64,
        t_in: i32,
        t_out: i32,
    ) -> Result<(), CudaError> {
        self.kernels.launch_conv1d(
            x_ptr,
            conv.weight.device_ptr(),
            conv.bias.device_ptr(),
            y_ptr,
            conv.in_ch,
            conv.out_ch,
            t_in,
            t_out,
            conv.kernel_size,
            conv.stride,
            conv.dilation,
            conv.groups,
            conv.pad_left,
            0,
            &self.stream,
        )
    }

    fn run_res_unit_stateless(
        &self,
        ru: &ResidualUnitGpu,
        cur_ptr: u64,
        tmp1_ptr: u64,
        tmp2_ptr: u64,
        t: i32,
    ) -> Result<(), CudaError> {
        self.kernels.launch_snake1d(
            cur_ptr,
            ru.snake0_alpha.device_ptr(),
            tmp1_ptr,
            ru.dim,
            t,
            &self.stream,
        )?;
        self.run_conv1d_stateless(&ru.conv_dw, tmp1_ptr, tmp2_ptr, t, t)?;
        self.kernels.launch_snake1d(
            tmp2_ptr,
            ru.snake1_alpha.device_ptr(),
            tmp1_ptr,
            ru.dim,
            t,
            &self.stream,
        )?;
        self.run_conv1d_stateless(&ru.conv_pw, tmp1_ptr, tmp2_ptr, t, t)?;
        self.kernels
            .launch_add_f32(cur_ptr, tmp2_ptr, cur_ptr, ru.dim * t, &self.stream)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv1d_opt_state(
    kernels: &VoxCpmKernels,
    conv: &Conv1dGpu,
    x_ptr: u64,
    y_ptr: u64,
    pad_ptr: u64,
    state_ptr: Option<u64>,
    t_in: i32,
    t_out: i32,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    if let Some(st) = state_ptr {
        if conv.pad_left > 0 {
            kernels.launch_causal_pad(x_ptr, st, pad_ptr, conv.in_ch, t_in, conv.pad_left, 0, stream)?;
            kernels.launch_copy_tail_state(pad_ptr, st, conv.in_ch, t_in, conv.pad_left, stream)?;
            return kernels.launch_conv1d(
                pad_ptr,
                conv.weight.device_ptr(),
                conv.bias.device_ptr(),
                y_ptr,
                conv.in_ch,
                conv.out_ch,
                t_in + conv.pad_left,
                t_out,
                conv.kernel_size,
                conv.stride,
                conv.dilation,
                conv.groups,
                0,
                0,
                stream,
            );
        }
    }
    kernels.launch_conv1d(
        x_ptr,
        conv.weight.device_ptr(),
        conv.bias.device_ptr(),
        y_ptr,
        conv.in_ch,
        conv.out_ch,
        t_in,
        t_out,
        conv.kernel_size,
        conv.stride,
        conv.dilation,
        conv.groups,
        conv.pad_left,
        0,
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_ai::cuda_driver::CudaDriver;
    use voice_ai::safetensors::find_hf_cached_file;

    #[test]
    #[ignore = "GPU AudioVAE round-trip & CUDA-Graph streaming parity test"]
    fn gpu_audiovae_encode_decode_offline_and_streaming_roundtrip() {
        let pth_path = find_hf_cached_file("models--openbmb--VoxCPM2", "audiovae.pth")
            .expect("audiovae.pth not found in HF cache");
        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll");
        let dev = CudaDevice::new(driver, 0).expect("open CUDA device 0");

        let mut vae = AudioVaeV2::load(dev, &pth_path, AudioVaeConfig::default())
            .expect("load AudioVaeV2 on GPU via embedded PTX");

        // Synthesize 0.64s (10,240 samples = 4 patches = 16 latent frames) of 440+880 Hz @ 16 kHz
        let n_in = 16 * 640;
        let wav_16k: Vec<f32> = (0..n_in)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
            })
            .collect();

        let t0 = std::time::Instant::now();
        let (latents, n_patches) = vae
            .encode_16k_patches(&wav_16k, 4, false)
            .expect("GPU encode_16k_patches");
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(n_patches, 4);
        assert_eq!(latents.byte_len(), 16 * 64 * 4);

        // Offline 48 kHz decode
        let t1 = std::time::Instant::now();
        let offline_48k = vae.decode_48k(&latents, 16).expect("GPU offline decode_48k");
        let off_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(offline_48k.len(), 16 * 1920);
        assert!(offline_48k.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        let rms: f32 =
            (offline_48k.iter().map(|&x| x * x).sum::<f32>() / offline_48k.len() as f32).sqrt();
        assert!(rms > 0.05, "decoded AudioVAE signal unexpectedly silent: rms={rms}");

        // Check downsampled-3x correlation against original 16 kHz input waveform
        let ds_16k: Vec<f32> = offline_48k
            .chunks_exact(3)
            .map(|c| (c[0] + c[1] + c[2]) / 3.0)
            .collect();
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in wav_16k.iter().zip(ds_16k.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let corr = dot / (na.sqrt() * nb.sqrt());

        // Stateful CUDA-Graphed streaming decode (4 patches x 4 frames) must match offline decode!
        let mut lat_host = vec![0u8; latents.byte_len()];
        latents.copy_to_host(&mut lat_host).unwrap();
        vae.reset_streaming_state().unwrap();
        let mut streamed_48k = Vec::with_capacity(offline_48k.len());
        let patch_bytes = 4 * 64 * 4;
        let mut chunk_gpu = vae.device.alloc_bytes(patch_bytes).unwrap();
        let t2 = std::time::Instant::now();
        for p in 0..4 {
            chunk_gpu
                .copy_from_host(&lat_host[p * patch_bytes..(p + 1) * patch_bytes])
                .unwrap();
            let pcm = vae
                .decode_48k_streaming(&chunk_gpu, 4)
                .expect("GPU CUDA-Graph streaming decode");
            assert_eq!(pcm.len(), 4 * 1920);
            streamed_48k.extend_from_slice(&pcm);
        }
        let stream_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let max_diff = offline_48k
            .iter()
            .zip(streamed_48k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[AudioVAEV2 GPU] vram={:.1}MB enc={enc_ms:.2}ms off_dec={off_ms:.2}ms stream4_cg={stream_ms:.2}ms ({:.2}ms/patch, graph={}) rms={rms:.4} corr={corr:.4} stream_vs_off_max_diff={max_diff:.2e}",
            vae.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
            stream_ms / 4.0,
            vae.dec4_graph.is_some()
        );
        assert!(
            max_diff < 1e-4,
            "streaming CUDA Graph vs offline AudioVAE decode mismatch: max_diff={max_diff}"
        );

        // Optional exact numerical parity check against PyTorch AudioVAEV2 reference dumps
        if let Ok(parity_dir) = std::env::var("VOXCPM_AUDIOVAE_PARITY_DIR") {
            let pdir = std::path::Path::new(&parity_dir);
            let read_f32s = |p: std::path::PathBuf| -> Vec<f32> {
                let bytes = std::fs::read(&p).expect("read parity ref file");
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            let pt_z = read_f32s(pdir.join("pt_z.f32"));
            let pt_y = read_f32s(pdir.join("pt_y.f32"));
            let rs_z: Vec<f32> = lat_host
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(rs_z.len(), pt_z.len());
            assert_eq!(offline_48k.len(), pt_y.len());

            let stats = |a: &[f32], b: &[f32]| -> (f64, f32, f64) {
                let (mut dot, mut na, mut nb, mut mse) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let mut max_d = 0.0f32;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let d = (x - y).abs();
                    if d > max_d {
                        max_d = d;
                    }
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                    mse += (d as f64) * (d as f64);
                }
                (dot / (na.sqrt() * nb.sqrt()), max_d, (mse / a.len() as f64).sqrt())
            };
            let (z_cos, z_max, z_rmse) = stats(&rs_z, &pt_z);
            let (y_cos, y_max, y_rmse) = stats(&offline_48k, &pt_y);
            eprintln!(
                "[AudioVAEV2 vs PyTorch Parity] encode_z: cos={z_cos:.6} rmse={z_rmse:.2e} max_diff={z_max:.2e} | decode_48k: cos={y_cos:.6} rmse={y_rmse:.2e} max_diff={y_max:.2e}"
            );
            assert!(z_cos > 0.99999, "AudioVAE encode cosine vs PyTorch too low: {z_cos}");
            assert!(y_cos > 0.99999, "AudioVAE decode cosine vs PyTorch too low: {y_cos}");
        }
    }
}
