use std::path::Path;
use std::sync::Arc;

use inference_executor_metal::model::qwen::v3::executor::Qwen3Executor;
use inference_executor_metal::model::qwen::v3::executor::Qwen3ExecutorConfig;
use inference_executor_metal::model::qwen::v3::executor::init_qwen_3_model;
use inference_runtime_core::Result;
use inference_runtime_core::log_err_internal;
use inference_runtime_core::log_err_unavailable;

use crate::codec::qwen::QwenCodec;

pub struct Model {
    pub codec: Arc<QwenCodec>,
    pub executor: Qwen3Executor,
}

pub fn load(hf_model_dir: &Path, executor_config: Qwen3ExecutorConfig) -> Result<Model> {
    tracing::info!("loading Qwen codec");
    let codec = Arc::new(
        QwenCodec::load(hf_model_dir)
            .map_err(|error| log_err_unavailable!("unable to load Qwen codec from {hf_model_dir:?}: {error}"))?,
    );
    tracing::info!("Qwen codec loaded");

    tracing::info!("initializing model executor");
    let executor = init_qwen_3_model(hf_model_dir, executor_config)
        .map_err(|error| log_err_internal!("unable to initialize qwen3 Main model from {hf_model_dir:?}: {error}"))?;
    tracing::info!("model executor initialized");
    Ok(Model { codec, executor })
}
