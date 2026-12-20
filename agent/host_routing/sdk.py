from .base import HostRuleUnsupported


def seal_chat_client(client, endpoint: str):
    from openai import AsyncOpenAI, OpenAI
    from openai._models import FinalRequestOptions

    if (type(client) not in {OpenAI, AsyncOpenAI}
            or str(client.base_url).rstrip("/") != endpoint
            or "follow_redirects" not in FinalRequestOptions.model_fields
            or client.default_query
            or any(name.lower() == "host" for name in client.default_headers)):
        raise HostRuleUnsupported("The request client cannot enforce the selected host connection. No request was sent.")
    sealed = client.with_options(max_retries=0, base_url=endpoint)
    completions = sealed.chat.completions
    post = completions._post

    def guarded_post(path, *, options, **kwargs):
        if path != "/chat/completions":
            raise HostRuleUnsupported("The request changed API surface. No request was sent.")
        return post(path, options={**options, "follow_redirects": False}, **kwargs)

    completions._post = guarded_post
    return sealed
