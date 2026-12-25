"""Response types for the model listing/retrieve endpoints (/v1/models, /models)."""

from typing import Literal

from typing_extensions import NotRequired, ReadOnly, TypedDict


class ModelInfoMetadata(TypedDict):
    fallbacks: list[str]


class ModelInfoResponse(TypedDict):
    """OpenAI-compatible model object. `mode`, `supported_endpoints`,
    `max_input_tokens`, `max_output_tokens`, and modality capabilities are attached when the cost map or deployment config
    knows them; `metadata` is present only with include_metadata=true.
    """

    id: str
    object: Literal["model"]
    created: int
    owned_by: str
    mode: NotRequired[str]
    supported_endpoints: NotRequired[ReadOnly[tuple[str, ...]]]
    max_input_tokens: NotRequired[int]
    max_output_tokens: NotRequired[int]
    supports_vision: NotRequired[ReadOnly[bool]]
    supports_pdf_input: NotRequired[ReadOnly[bool]]
    supported_modalities: NotRequired[ReadOnly[tuple[str, ...]]]
    supported_output_modalities: NotRequired[ReadOnly[tuple[str, ...]]]
    metadata: NotRequired[ModelInfoMetadata]
