"""Generation-bound projection/control of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.
"""
from copy import deepcopy

from gateway.session_prompt_hooks import PromptTable
from persistence.core.errors import AuthorityRefusal
from tools.approval import list_gateway_approvals, resolve_gateway_approval


def _clarify_record(entry, prompt):
    """What a settled question keeps for its card, as ``clarify.settled`` carries it: the question as it was
    asked (so a viewer that never saw it can draw the card), how the wait ended and the answer with its time and
    the client that gave it. ``outcome`` is ``answered`` / ``skipped`` / ``timed_out`` / ``cancelled``; ``answer``
    is the text the user gave, or a JSON array of the picks of a multi-select question."""
    from tools.clarify_gateway import CANCELLED, SKIPPED
    response = getattr(entry, 'response', None)
    if response == CANCELLED:
        outcome = 'cancelled'
    elif response == SKIPPED or (response == '' and getattr(entry, 'answered_at', 0)):
        outcome = 'skipped'  # an empty answer is a skip (clarify.respond)
    elif response in (None, ''):
        outcome = 'timed_out'
    else:
        outcome = 'answered'
    record = {'question': prompt.get('question', ''), 'choices': list(prompt.get('choices') or []),
              'multi_select': bool(prompt.get('multi_select')), 'outcome': outcome}
    if prompt.get('subagent'):
        record['subagent'] = prompt['subagent']
    if prompt.get('timeout_s') is not None:
        record['timeout_s'] = prompt['timeout_s']
    if outcome == 'answered':
        record['answer'] = response
    if getattr(entry, 'ended_at', 0):
        record['ended_at'] = entry.ended_at
    if outcome == 'answered':
        record['answered_at'] = entry.answered_at
        if entry.answered_via:
            record['answered_via'] = entry.answered_via
    return record


# Fields of an announced prompt that may change while it stays the same question.
_ANNOUNCE_VOLATILE = frozenset({'execution_generation', 'timeout_s'})


class PendingControls:
    def __init__(self, events):
        self.events = events
        self.pending = PromptTable()  # a prompt leaving it is settled for observers
        self.remote_responders = {}
        # Prompts of subagents: bound to the session, not to the turn that was running when they were raised, so
        # a background subagent's approval or question outlives its parent's turn.
        self.background = set()
        # What each open prompt was last announced to viewers as (``*.request``), until it settles: a prompt listed
        # again under the same id (a handed-over turn's prompt restored, relayed from the carrier, then asked again
        # by the resumed turn) is announced once.
        self.announced = {}

    def is_background(self, prompt_id):
        with self.events.lock:
            return prompt_id in self.background

    def has_background(self):
        with self.events.lock:
            return any(self._waiting(prompt_id, *self.pending[prompt_id])
                       for prompt_id in self.background & self.pending.keys())

    def has_waiting(self, generation):
        with self.events.lock:
            return any((prompt_id in self.background or prompt['execution_generation'] == generation)
                       and self._waiting(prompt_id, route, prompt)
                       for prompt_id, (route, prompt) in self.pending.items())

    def _waiting(self, prompt_id, route, prompt):
        return prompt_id in self.remote_responders or (
            not route.event.is_set() if prompt['kind'] == 'clarify' else
            any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))

    def bind(self, prompt_id, generation):
        """A handed-over prompt (listed by the restart as the session's, ``turn_boundary.show_record``) that the
        resumed turn's call now waits on: it is that execution's own prompt again. True when it is listed."""
        with self.events.lock:
            entry = self.pending.get(prompt_id)
            if entry is None or entry[1].get('subagent'):
                return False
            entry[1]['execution_generation'] = generation
            self.background.discard(prompt_id)
            return True

    def register(self, session_id, route, generation, data, *, timeout_s=None, background=False):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt_id = data['request_id']
            from tools.approval_scope import offer
            choices = offer({**data, 'pattern_key': data.get('pattern_key') or 'approval'})
            prompt = {'kind': 'approval', 'prompt_id': prompt_id,
                      'execution_generation': generation,
                      'command': _redact_approval_command(data.get('command', '')),
                      'description': _redact_approval_command(data.get('description', '')),
                      'choices': choices}
            if data.get('subagent'):
                prompt['subagent'] = str(data['subagent'])  # the goal of the subagent that asks
            for part in ('rule', 'reason'):  # the card's parts; ``description`` stays for older clients
                if data.get(part):
                    prompt[part] = _redact_approval_command(str(data[part]))
            for part in ('grant_source', 'scope', 'always_exempt'):
                if data.get(part):
                    prompt[part] = _redact_approval_command(str(data[part]))
            if data.get('login_grant') is not None:
                # A device plugin asks to use a saved login: a human-only card. ``device`` approves this one call
                # (nothing is stored here); the hub signs and delivers the grant before it answers.
                from tools.approval import sanitize_login_grant
                prompt['login_grant'] = sanitize_login_grant(data['login_grant'])
            if 'edit' in data:
                prompt['edit'] = deepcopy(data['edit'])
            if timeout_s is not None:
                prompt['timeout_s'] = timeout_s
            self.pending[prompt_id] = (route, prompt)
            if background:
                self.background.add(prompt_id)
            self.announce(session_id, prompt, event_type='approval.request')

    def register_clarify(self, session_id, generation, entry, *, timeout_s=None, background=False):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt = {"kind": "clarify", "prompt_id": entry.clarify_id,
                      "execution_generation": generation,
                      "question": _redact_approval_command(entry.question),
                      "choices": [_redact_approval_command(c) for c in entry.choices or []],
                      "multi_select": entry.multi_select}
            if getattr(entry, "subagent", ""):
                prompt["subagent"] = str(entry.subagent)  # the goal of the subagent that asks
            if timeout_s is not None:
                prompt["timeout_s"] = timeout_s
            self.pending[entry.clarify_id] = (entry, prompt)
            if background:
                self.background.add(entry.clarify_id)
            self.announce(session_id, prompt, event_type="clarify.request")

    def announce(self, session_id, prompt, event_type):
        """Publish *prompt* as *event_type*, unless the same prompt was announced under its id and has not settled
        since (its generation and remaining time may differ: a viewer's card answers it either way)."""
        with self.events.lock:
            key = {k: v for k, v in prompt.items() if k not in _ANNOUNCE_VOLATILE}
            if self.announced.get(prompt['prompt_id']) == key:
                return False
            self.announced[prompt['prompt_id']] = key
            self.events.publish(session_id, prompt, event_type=event_type)
            return True

    def waiting_kinds(self):
        """Kinds of the prompts still parked on the user, without pruning or publishing (the
        teammate-wait strip polls this from another bot's chat; ``snapshot`` stays the viewer's)."""
        with self.events.lock:
            return sorted({prompt['kind'] for prompt_id, (route, prompt) in self.pending.items()
                           if prompt_id in self.remote_responders or (
                               not route.event.is_set() if prompt['kind'] == 'clarify' else
                               any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))})

    def snapshot(self, session_id, generation):
        with self.events.lock:
            for prompt_id, (route, prompt) in list(self.pending.items()):
                active = (prompt_id in self.remote_responders or
                          (not route.event.is_set() if prompt['kind'] == 'clarify' else
                           any(p['request_id'] == prompt_id for p in list_gateway_approvals(route))))
                if not active or (prompt['execution_generation'] != generation and prompt_id not in self.background):
                    del self.pending[prompt_id]
                    self.background.discard(prompt_id)
                    self.remote_responders.pop(prompt_id, None)
                    self.announced.pop(prompt_id, None)
                    settled = {'prompt_id': prompt_id, 'execution_generation': prompt['execution_generation']}
                    if prompt['kind'] == 'clarify':
                        settled.update(_clarify_record(route, prompt))
                    self.events.publish(session_id, settled, event_type=prompt['kind'] + '.settled')
            return tuple(deepcopy(prompt) for _, prompt in self.pending.values())

    def respond(self, session_id, generation, prompt_id, response, *, kind="approval", prune_generation=None):
        """``prune_generation``: the generation whose prompts stay listed (the session's running one);
        ``generation`` (the answer's) when not given."""
        prune = generation if prune_generation is None else prune_generation
        with self.events.lock:
            self.snapshot(session_id, prune)
            entry = self.pending.get(prompt_id)
            if entry is None:
                return {'status': 'already_resolved', 'prompt_id': prompt_id}
            route, prompt = entry
            if prompt['kind'] != kind:
                raise AuthorityRefusal('invalid_params')
            if prompt_id in self.remote_responders:
                field = 'answer' if kind == 'clarify' else 'choice'
                if (not isinstance(response, dict) or set(response) - {'via'} != {field}
                        or not isinstance(response[field], str) or len(response[field]) > 16384
                        or (kind == 'approval' and response[field] not in prompt['choices'])):
                    raise AuthorityRefusal('invalid_params')
                self.remote_responders[prompt_id](kind, prompt_id, response[field])
                del self.remote_responders[prompt_id]
                del self.pending[prompt_id]
                self.background.discard(prompt_id)
                self.events.publish(session_id, {'prompt_id': prompt_id, 'execution_generation': generation},
                                    event_type=kind + '.settled')
                return {'status': 'resolved', 'prompt_id': prompt_id}
            if kind == 'clarify':
                from tools.clarify_gateway import SKIPPED, resolve_gateway_clarify
                if (not isinstance(response, dict) or set(response) - {'via'} != {'answer'}
                        or not isinstance(response['answer'], str)
                        or not isinstance(response.get('via', ''), str)):
                    raise AuthorityRefusal('invalid_params')
                # An empty answer is the documented skip; the waiter reads a bare "" as a timeout.
                resolved = resolve_gateway_clarify(
                    prompt_id, response['answer'] if response['answer'].strip() else SKIPPED, response.get('via', ''))
                self.snapshot(session_id, prune)
                return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
            if not isinstance(response, dict) or set(response) != {'choice'} or response['choice'] not in prompt['choices']:
                raise AuthorityRefusal('invalid_params')
            # The tools lock arbitrates native taps versus attached responders;
            # an exact request ID can never consume the next FIFO approval.
            resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id)
            self.snapshot(session_id, prune)
            return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
