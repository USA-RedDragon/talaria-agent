"""Use the compiled SDK schema for ordinary OpenRouter text and reasoning deltas."""


import openai
from openai._models import construct_type
from openai.types.chat import ChatCompletionChunk
from pydantic import ValidationError


class ChatChunkBuilder:
    @staticmethod
    def build(*, response, data):
        if isinstance(data, dict) and data.get("usage") is None and data.get("moderation") is None:
            try:
                chunk = ChatCompletionChunk.model_validate(data, strict=True)
            except ValidationError:
                pass
            else:
                if len(chunk.choices) == 1:
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if choice.logprobs is None and delta.tool_calls is None and delta.function_call is None:
                        for model in (chunk, choice, delta):
                            if model.model_extra:
                                model.model_fields_set.difference_update(model.model_extra)
                        return chunk
        return construct_type(type_=ChatCompletionChunk, value=data)


def specialize_chat_stream(stream):
    if getattr(openai, "__version__", None) != "2.54.0" or type(stream) is not openai.Stream:
        return
    client = stream._client
    if type(client) is not openai.OpenAI or client._strict_response_validation is not False:
        return
    if stream._cast_to is ChatCompletionChunk and hasattr(ChatCompletionChunk, "model_validate"):
        stream._cast_to = ChatChunkBuilder
