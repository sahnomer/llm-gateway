//! OpenTelemetry GenAI semantic-convention attribute names.
//!
//! See <https://opentelemetry.io/docs/specs/semconv/gen-ai/>. Kept as constants
//! so span fields, `Span::record` calls and tests agree on spelling.

pub const OPERATION_NAME: &str = "gen_ai.operation.name";
/// Older name for the provider attribute; still the most widely supported by backends.
pub const SYSTEM: &str = "gen_ai.system";
/// Current name for the provider attribute (semconv >= 1.37).
pub const PROVIDER_NAME: &str = "gen_ai.provider.name";
pub const REQUEST_MODEL: &str = "gen_ai.request.model";
pub const REQUEST_MAX_TOKENS: &str = "gen_ai.request.max_tokens";
pub const REQUEST_TEMPERATURE: &str = "gen_ai.request.temperature";
pub const REQUEST_TOP_P: &str = "gen_ai.request.top_p";
pub const RESPONSE_MODEL: &str = "gen_ai.response.model";
pub const RESPONSE_ID: &str = "gen_ai.response.id";
pub const RESPONSE_FINISH_REASONS: &str = "gen_ai.response.finish_reasons";
pub const USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";
pub const USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";
pub const ERROR_TYPE: &str = "error.type";

/// `gen_ai.operation.name` value for chat completions.
pub const OP_CHAT: &str = "chat";
