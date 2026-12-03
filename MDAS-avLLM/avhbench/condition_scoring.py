"""Shared question representation and cosine score for Eq. (5)."""

import torch


@torch.no_grad()
def question_states(model, processor, questions, layers):
    texts = [
        processor.apply_chat_template(
            [
                {"role": "system", "content": [
                    {"type": "text", "text": "You are a helpful assistant."}
                ]},
                {"role": "user", "content": [{"type": "text", "text": question}]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        for question in questions
    ]
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(model.device)
    outputs = model.thinker.model(
        **inputs, output_hidden_states=True, return_dict=True, use_cache=False
    )
    # hidden_states[0] is the embedding; [l+1] is the output of block l.
    # The existing tokenizer uses left padding, so -1 is the last prompt token.
    return {
        layer: outputs.hidden_states[layer + 1][:, -1, :].float()
        for layer in layers
    }


def mean_direction(states):
    mean = states.mean(dim=0)
    norm = mean.norm(p=2)
    if not torch.isfinite(norm) or norm.item() == 0.0:
        raise ValueError("Condition states have a zero or non-finite mean direction")
    return mean / norm


def cosine_score(states, direction):
    direction = torch.as_tensor(direction, device=states.device, dtype=states.dtype)
    return torch.nn.functional.cosine_similarity(states, direction, dim=-1)
