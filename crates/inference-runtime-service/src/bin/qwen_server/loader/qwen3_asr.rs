use std::path::Path;
use std::sync::Arc;

use inference_executor_metal::model::qwen::v3::executor::Qwen3ASRLoaded;
use inference_executor_metal::model::qwen::v3::executor::Qwen3Executor;
use inference_executor_metal::model::qwen::v3::executor::Qwen3ExecutorConfig;
use inference_executor_metal::model::qwen::v3::executor::init_qwen3_asr_model;
use inference_executor_metal::model::qwen::v3_asr::Qwen3ASRAudioProcessor;
use inference_executor_metal::model::resource_arena::MetalResourceArena;
use inference_runtime_core::Result;
use inference_runtime_core::log_err_internal;

use crate::asr::Qwen3ASRService;

pub struct Model {
    pub service: Arc<Qwen3ASRService>,
    pub executor: Qwen3Executor,
    pub audio_processor: Arc<Qwen3ASRAudioProcessor>,
    /// The resource arena that the executor and the audio processor share. Keep it while serving.
    pub resource_arena: Arc<MetalResourceArena>,
}

pub fn load(hf_model_dir: &Path, executor_config: Qwen3ExecutorConfig) -> Result<Model> {
    tracing::info!("initializing model executor");
    let Qwen3ASRLoaded {
        executor,
        audio_processor,
        resource_arena,
    } = init_qwen3_asr_model(hf_model_dir, executor_config)
        .map_err(|error| log_err_internal!("unable to initialize Qwen3-ASR model from {hf_model_dir:?}: {error}"))?;
    tracing::info!("model executor initialized");
    let service = Arc::new(Qwen3ASRService::load(
        hf_model_dir,
        executor.asr_model_config().clone(),
        Arc::clone(&audio_processor),
    )?);
    Ok(Model {
        service,
        executor,
        audio_processor,
        resource_arena,
    })
}
