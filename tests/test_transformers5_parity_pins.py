"""transformers 5.x parity pins: every load runs the PIL image processor and 4.57.6's eager attention.

No network and no weights: the snapshot is the repository's committed config.json and
preprocessor_config.json, and the model load builds the architecture from that config instead of reading
model.safetensors. The scipy check of Mask2FormerLoss is skipped: only running the loss needs scipy, and the
unit-test environment has none.
"""

import hashlib
import json
import math
import shutil

import numpy as np
import pytest
from PIL import Image

from mask2former_panoptic_pipeline import pipeline as pipeline_module
from mask2former_panoptic_pipeline.pipeline import (
    ARTIFACT_FORMAT,
    ARTIFACT_MANIFEST_NAME,
    DEFAULT_WEIGHTS_DIR,
    MANIFEST_NAME,
    MODEL_ID,
    MODEL_REVISION,
    Mask2FormerPanopticPipeline,
    load_image_processor,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

CONFIG_FILES = ("config.json", "preprocessor_config.json")
TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5
LOAD_ONLY_KWARGS = (
    "ignore_mismatched_sizes",
    "trust_remote_code",
    "local_files_only",
    "revision",
    "dtype",
    "output_loading_info",
)
NAMES = ["sky", "disc"]
needs_5 = pytest.mark.skipif(not TRANSFORMERS_5, reason="4.x runs its own eager attention and PIL processor")


def _copy_configs(root):
    files = []
    for name in CONFIG_FILES:
        shutil.copyfile(DEFAULT_WEIGHTS_DIR / name, root / name)
        data = (root / name).read_bytes()
        files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return files


@pytest.fixture
def config_snapshot(tmp_path):
    files = _copy_configs(tmp_path)
    manifest = {"modelId": MODEL_ID, "revision": MODEL_REVISION, "files": files}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.fixture
def model_from_config(monkeypatch):
    """Replace the checkpoint read with a build from config: the same kwargs, no model.safetensors."""
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    from transformers.models.mask2former import modeling_mask2former

    monkeypatch.setattr(modeling_mask2former, "requires_backends", lambda *args: None)
    seen = []

    def from_pretrained(cls, location, **kwargs):
        seen.append(dict(kwargs))
        with_info = kwargs.get("output_loading_info", False)
        attention = kwargs.pop("attn_implementation", None)
        for key in LOAD_ONLY_KWARGS:
            kwargs.pop(key, None)
        config = Mask2FormerConfig.from_pretrained(location, **kwargs)
        if attention is not None:
            config._attn_implementation = attention
        model = cls(config)
        return (model, {}) if with_info else model

    monkeypatch.setattr(Mask2FormerForUniversalSegmentation, "from_pretrained", classmethod(from_pretrained))
    return seen


def _backbone_attention(model):
    return {
        module.config._attn_implementation
        for name, module in model.named_modules()
        if name.startswith("model.pixel_level_module.encoder") and hasattr(module, "config")
    }


def _expected_backbone():
    return pipeline_module.SWIN_EAGER_457_ATTENTION if TRANSFORMERS_5 else "eager"


@pytest.mark.parametrize("class_names", [None, NAMES], ids=["coco-head", "re-headed"])
def test_every_snapshot_load_pins_attention_and_processor(config_snapshot, model_from_config, class_names):
    pipe = Mask2FormerPanopticPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=class_names
    )
    assert pipe.model.config._attn_implementation == "eager"
    assert _backbone_attention(pipe.model) == {_expected_backbone()}
    suffix = "Pil" if TRANSFORMERS_5 else ""
    assert type(pipe.processor).__name__ == "Mask2FormerImageProcessor" + suffix


def test_the_artifact_load_pins_attention_and_processor(tmp_path, model_from_config):
    _copy_configs(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    config["id2label"] = {str(i): name for i, name in enumerate(NAMES)}
    config["label2id"] = {name: i for i, name in enumerate(NAMES)}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    manifest = {
        "format": ARTIFACT_FORMAT,
        "base": {"modelId": MODEL_ID, "revision": MODEL_REVISION},
        "class_names": NAMES,
        "stuff_names": ["sky"],
        "files": [],
    }
    (tmp_path / ARTIFACT_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    pipe = Mask2FormerPanopticPipeline.load_artifact(tmp_path, device="cpu")
    assert _backbone_attention(pipe.model) == {_expected_backbone()}
    suffix = "Pil" if TRANSFORMERS_5 else ""
    assert type(pipe.processor).__name__ == "Mask2FormerImageProcessor" + suffix


@needs_5
def test_load_image_processor_refuses_a_non_pil_backend(monkeypatch):
    from transformers import AutoImageProcessor

    monkeypatch.setattr(
        AutoImageProcessor, "from_pretrained", classmethod(lambda cls, location, **kwargs: object())
    )
    with pytest.raises(RuntimeError, match="Mask2FormerImageProcessorPil"):
        load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)


def test_pixel_values_are_the_pil_resize():
    # 4.57.6: Pillow bilinear resize on uint8, then rescale and normalise. The torchvision backend is up to
    # 0.0175 away on this image.
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (300, 500, 3), dtype=np.uint8))
    processor = load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)
    got = processor(images=image, return_tensors="pt")["pixel_values"][0].numpy()
    resized = np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    want = (resized - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    assert np.abs(got - want.transpose(2, 0, 1)).max() < 1e-5


@needs_5
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_the_registered_attention_is_4_57_6_order_eager(training):
    from transformers import AttentionInterface

    pipeline_module.model_attn_implementation()
    attention = AttentionInterface()[pipeline_module.SWIN_EAGER_457_ATTENTION]
    module = torch.nn.Module().train(training)
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(4, 3, 49, 32, generator=gen) for _ in range(3))
    bias = torch.randn(1, 3, 49, 49, generator=gen)
    torch.manual_seed(1)
    out, weights = attention(module, q, k, v, bias, scaling=32**-0.5, dropout=0.1)
    torch.manual_seed(1)
    ref = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(32) + bias, dim=-1)
    ref = torch.nn.functional.dropout(ref, p=0.1, training=training)
    assert torch.equal(weights, ref)
    assert torch.equal(out, torch.matmul(ref, v).permute(0, 2, 1, 3))


@needs_5
def test_the_registered_attention_is_known_to_the_mask_interface():
    # Defensive: 5.20.2's Swin passes its window mask directly and never consults AttentionMaskInterface. A
    # model that builds its mask through transformers.masking_utils would get none for an unregistered name.
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    pipeline_module.model_attn_implementation()
    assert AttentionMaskInterface()[pipeline_module.SWIN_EAGER_457_ATTENTION] is eager_mask


@needs_5
def test_a_mixed_size_batch_matches_stock_eager(config_snapshot, model_from_config):
    # A padded two-image batch through the whole model: the registered attention and 5.x "eager" differ only
    # in rounding.
    pipe = Mask2FormerPanopticPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=NAMES
    )
    gen = torch.Generator().manual_seed(0)
    pixel_values = torch.randn(2, 3, 96, 128, generator=gen)
    pixel_mask = torch.ones(2, 96, 128, dtype=torch.long)
    pixel_mask[1, :, 64:] = 0
    pixel_values[1, :, :, 64:] = 0
    with torch.no_grad():
        registered = pipe.model(pixel_values=pixel_values, pixel_mask=pixel_mask).class_queries_logits
        for module in pipe.model.model.pixel_level_module.encoder.modules():
            if hasattr(module, "config"):
                module.config._attn_implementation = "eager"
        assert _backbone_attention(pipe.model) == {"eager"}
        eager = pipe.model(pixel_values=pixel_values, pixel_mask=pixel_mask).class_queries_logits
    assert torch.allclose(registered, eager, atol=1e-4, rtol=0), (registered - eager).abs().max().item()
