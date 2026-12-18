use std::path::Path;
use std::sync::Arc;

use inference_executor_metal::model::qwen::v4_x::Qwen4xExecutor;
use inference_executor_metal::model::qwen::v4_x::Qwen4xExecutorConfig;
use inference_executor_metal::model::qwen::v4_x::init_qwen4x_model;
use inference_executor_metal::model::qwen::v4_x::init_qwen4x_model_with_mtp;
use inference_runtime_core::Result;
use inference_runtime_core::log_err_unavailable;
use inference_runtime_core::log_info_invalid_argument;

use crate::codec::qwen::QwenCodec;
use crate::qwen_server::config::Qwen35ModelMode;

pub struct Model {
    pub codec: Arc<QwenCodec>,
    pub executor: Qwen4xExecutor,
}

pub fn load(hf_model_dir: &Path, model_mode: &Qwen35ModelMode, executor_config: Qwen4xExecutorConfig) -> Result<Model> {
    let codec = Arc::new(
        QwenCodec::load(hf_model_dir).map_err(|error| log_err_unavailable!("unable to load Qwen4x codec: {error}"))?,
    );
    let executor = match model_mode {
        Qwen35ModelMode::Vanilla => init_qwen4x_model(hf_model_dir, executor_config),
        Qwen35ModelMode::MTP {
            model_dir,
            num_spec_tokens,
        } => init_qwen4x_model_with_mtp(hf_model_dir, model_dir, *num_spec_tokens, executor_config),
        Qwen35ModelMode::DFlash2 { .. } => {
            return Err(log_info_invalid_argument!("Qwen4x does not support DFlash2 yet"));
        },
    }
    .map_err(|error| log_err_unavailable!("unable to initialize Qwen4x: {error}"))?;
    Ok(Model { codec, executor })
}
