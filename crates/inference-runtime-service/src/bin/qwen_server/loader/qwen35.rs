use std::path::Path;
use std::sync::Arc;

use inference_executor_core::model::qwen::v3_5::Qwen35ModelConfig;
use inference_executor_core::model::qwen::v3_5::init_qwen35_model_config;
use inference_executor_core::model::qwen::v3_x::dflash2::init_qwen3x_dflash2_config;
use inference_executor_metal::model::qwen::v3_5::executor::Qwen35Executor;
use inference_executor_metal::model::qwen::v3_5::executor::Qwen35ExecutorConfig;
use inference_executor_metal::model::qwen::v3_5::executor::init_qwen_3_5_model;
use inference_executor_metal::model::qwen::v3_5::executor::init_qwen_3_5_model_with_dflash2;
use inference_executor_metal::model::qwen::v3_5::executor::init_qwen_3_5_model_with_mtp;
use inference_runtime_core::Result;
use inference_runtime_core::log_err_internal;
use inference_runtime_core::log_err_unavailable;
use inference_runtime_core::log_info_invalid_argument;

use crate::codec::qwen::QwenCodec;
use crate::qwen_server::config::Qwen35ModelMode;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelKind {
    Dense,
    Sparse,
}

impl ModelKind {
    pub fn label(self) -> &'static str {
        match self {
            ModelKind::Dense => "qwen3.5 dense 27B",
            ModelKind::Sparse => "qwen3.5 sparse 35B-A3B",
        }
    }
}

pub struct Model {
    pub model_config: Qwen35ModelConfig,
    pub codec: Arc<QwenCodec>,
    pub executor: Qwen35Executor,
}

pub fn load(
    kind: ModelKind,
    hf_model_dir: &Path,
    model_mode: &Qwen35ModelMode,
    executor_config: Qwen35ExecutorConfig,
) -> Result<Model> {
    let model_config = init_qwen35_model_config(hf_model_dir)
        .map_err(|error| log_err_unavailable!("unable to read qwen3.5 model config from {hf_model_dir:?}: {error}"))?;
    validate_checkpoint_kind(kind, &model_config)?;
    tracing::info!("loading Qwen codec");
    let codec = Arc::new(
        QwenCodec::load(hf_model_dir)
            .map_err(|error| log_err_unavailable!("unable to load Qwen codec from {hf_model_dir:?}: {error}"))?,
    );
    tracing::info!("Qwen codec loaded");

    tracing::info!("initializing model executor");
    let executor = init_executor(kind, hf_model_dir, model_mode, executor_config)?;
    tracing::info!("model executor initialized");
    Ok(Model {
        model_config,
        codec,
        executor,
    })
}

fn validate_checkpoint_kind(kind: ModelKind, model_config: &Qwen35ModelConfig) -> Result<()> {
    let num_experts = model_config.text_config.num_experts;
    match kind {
        ModelKind::Dense if num_experts != 0 => {
            Err(log_info_invalid_argument!(
                "qwen3_5_dense expects a dense checkpoint, got num_experts={num_experts}"
            ))
        },
        ModelKind::Sparse if num_experts == 0 => {
            Err(log_info_invalid_argument!(
                "qwen3_5_sparse expects a sparse checkpoint, got num_experts=0"
            ))
        },
        _ => Ok(()),
    }
}

fn init_executor(
    kind: ModelKind,
    hf_model_dir: &Path,
    model_mode: &Qwen35ModelMode,
    executor_config: Qwen35ExecutorConfig,
) -> Result<Qwen35Executor> {
    let init_result = (|| {
        match model_mode {
            Qwen35ModelMode::Vanilla => init_qwen_3_5_model(hf_model_dir, executor_config),
            Qwen35ModelMode::MTP {
                model_dir,
                num_spec_tokens,
            } => init_qwen_3_5_model_with_mtp(hf_model_dir, model_dir, *num_spec_tokens, executor_config),
            Qwen35ModelMode::DFlash2 {
                model_dir,
                num_spec_tokens,
            } => {
                let num_spec_tokens = match num_spec_tokens {
                    Some(count) => *count,
                    None => init_qwen3x_dflash2_config(model_dir)?.num_spec_tokens(),
                };
                init_qwen_3_5_model_with_dflash2(hf_model_dir, model_dir, num_spec_tokens, executor_config)
            },
        }
    })();
    init_result.map_err(|error| {
        log_err_internal!(
            "unable to initialize {} model from {hf_model_dir:?} in mode {model_mode:?}: {error}",
            kind.label(),
        )
    })
}
