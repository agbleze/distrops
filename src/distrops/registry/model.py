from sklearn import ensemble
from torchvision import models

from distrops.registry.registry import registry
from distrops.utils.utils import get_expected_arguments


@registry.register(name="huggingface_sequence_classification")
def hf_reflective_factory(config: dict):
    from transformers import AutoModelForSequenceClassification

    args, kwargs = get_expected_arguments(
        AutoModelForSequenceClassification.from_pretrained, config
    )

    model = AutoModelForSequenceClassification.from_pretrained(*args, **kwargs)
    return model


@registry.register(name="torchvision_image_classification")
def torchvision_image_classification_factory(config: dict):
    model_name = config.get("model_name", "resnet18")
    if not hasattr(models, model_name):
        raise AttributeError(
            f"{model_name} is not a valid torchvision model in torchvision.models. Please check the model name."
        )

    model_builder = getattr(models, model_name)
    args, kwargs = get_expected_arguments(model_builder, config)
    model = model_builder(*args, **kwargs)
    return model


@registry.register(name="sklearn_ensemble")
def register_sklearn_ensemble_models(config: dict):
    model_name = config.get("model_name")
    if not model_name:
        raise ValueError(
            "Please provide a model_name in the config for sklearn_ensemble models."
        )

    if not hasattr(ensemble, model_name):
        raise AttributeError(
            f"{model_name} is not a valid sklearn ensemble model in sklearn.ensemble. Please check the model name."
        )

    model_builder = getattr(ensemble, model_name)
    args, kwargs = get_expected_arguments(model_builder, config)
    model = model_builder(*args, **kwargs)
    return model


@registry.register(name="hugginhface_audio_classification")
def register_huggingface_audio_classification(config: dict):
    from transformers import AutoModelForAudioClassification

    args, kwargs = get_expected_arguments(
        AutoModelForAudioClassification.from_pretrained, config
    )

    model = AutoModelForAudioClassification.from_pretrained(*args, **kwargs)
    return model
