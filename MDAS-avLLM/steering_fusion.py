"""Apply weighted audio/visual directions in one CAST steering call."""

from contextlib import contextmanager

import torch
from activation_steering import MalleableModel, SteeringVector


def combine_directions(visual_vector, audio_vector, visual_layers, audio_layers,
                       alpha_v, alpha_a):
    visual_layers, audio_layers = set(visual_layers), set(audio_layers)
    directions = {}
    for layer in sorted(visual_layers | audio_layers):
        visual = (
            torch.as_tensor(visual_vector.directions[layer], dtype=torch.float32)
            if layer in visual_layers else None
        )
        audio = (
            torch.as_tensor(audio_vector.directions[layer], dtype=torch.float32)
            if layer in audio_layers else None
        )
        if visual is None:
            combined = alpha_a * audio
        elif audio is None:
            combined = alpha_v * visual
        else:
            audio = audio.to(device=visual.device, dtype=visual.dtype)
            if audio.shape != visual.shape:
                raise ValueError(f"Audio/visual direction shape mismatch at layer {layer}")
            combined = alpha_v * visual + alpha_a * audio
        # CAST stores NumPy directions; it casts to the model dtype at injection.
        directions[layer] = combined.detach().cpu().numpy()
    return SteeringVector(
        model_type=visual_vector.model_type,
        directions=directions,
        explained_variances={},
    )


@contextmanager
def fused_steering(model, tokenizer, combined_vector):
    malleable_model = MalleableModel(model=model, tokenizer=tokenizer)
    try:
        malleable_model.steer(
            behavior_vector=combined_vector,
            behavior_layer_ids=list(combined_vector.directions),
            behavior_vector_strength=1.0,
        )
        yield malleable_model
    finally:
        # The layers are wrapped in place; the next sample must start clean.
        malleable_model.reset_leash_to_default()
