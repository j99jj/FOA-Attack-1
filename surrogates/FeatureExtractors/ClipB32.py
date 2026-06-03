import torch
from transformers import CLIPVisionModel, CLIPProcessor, CLIPModel
from .Base import BaseFeatureExtractor, MultiLevelFeatures
from torchvision import transforms


def _load_clip_model(model_name: str) -> CLIPModel:
    try:
        model = CLIPModel.from_pretrained(
            model_name,
            local_files_only=True,
            attn_implementation="eager",
        )
    except TypeError:
        model = CLIPModel.from_pretrained(model_name, local_files_only=True)

    for obj in (
        getattr(model, "config", None),
        getattr(getattr(model, "vision_model", None), "config", None),
        getattr(getattr(model, "config", None), "vision_config", None),
    ):
        if obj is None:
            continue
        try:
            setattr(obj, "_attn_implementation", "eager")
        except Exception:
            pass
    return model


class ClipB32FeatureExtractor(BaseFeatureExtractor):
    def __init__(self):
        super(ClipB32FeatureExtractor, self).__init__()
        self.model = _load_clip_model("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        self.normalizer = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Lambda(lambda img: torch.clamp(img, 0.0, 255.0) / 255.0),
            transforms.CenterCrop(224),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)), # CLIP imgs mean and std.
        ]
    )

    def forward(self, x):
        # x = torch.clamp(x, min=0, max=1)
        inputs = dict(pixel_values=self.normalizer(x))
        image_features = self.model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        return image_features

    def global_local_features(self, x):
        # x = torch.clamp(x, min=0, max=1)
        inputs = dict(pixel_values=self.normalizer(x))
        # image_features = self.model.get_image_features(**inputs)
        # image_features = image_features / image_features.norm(dim=1, keepdim=True)

        inputs["pixel_values"] = inputs["pixel_values"]
        outputs = self.model.vision_model(pixel_values=inputs['pixel_values'])
        features = outputs.last_hidden_state
        global_feature = features[:, 0, :]
        global_feature = global_feature / global_feature.norm(dim=1, keepdim=True)
        local_feature = features[:, 1:, :]
        local_feature = local_feature / local_feature.norm(dim=1, keepdim=True)
        # features = self.model.get_image_embedding(inputs["pixel_values"])
        # global_feature = features[:, 0, :]
        # local_feature = features[:, 1:, :]
        return global_feature, local_feature

    def multilevel_features(self, x, layers=None) -> MultiLevelFeatures:
        inputs = dict(pixel_values=self.normalizer(x))
        outputs = self.model.vision_model(
            pixel_values=inputs["pixel_values"],
            output_hidden_states=True,
            output_attentions=True,
        )
        hidden_states = outputs.hidden_states
        attentions = outputs.attentions
        num_layers = len(hidden_states) - 1
        if layers is None:
            layers = list(range(1, num_layers + 1))

        patch_tokens_by_layer = {}
        cls_tokens_by_layer = {}
        attentions_by_layer = {}
        for ell in layers:
            if ell < 1 or ell > num_layers:
                raise ValueError(f"Layer index out of range: {ell}, num_layers={num_layers}")
            hs = hidden_states[ell]
            patch_tokens_by_layer[ell] = hs[:, 1:, :]
            cls_tokens_by_layer[ell] = hs[:, 0, :]
            attentions_by_layer[ell] = attentions[ell - 1]

        return MultiLevelFeatures(
            patch_tokens_by_layer=patch_tokens_by_layer,
            cls_tokens_by_layer=cls_tokens_by_layer,
            attentions_by_layer=attentions_by_layer,
            final_cls=hidden_states[-1][:, 0, :],
            num_layers=num_layers,
            num_patches=hidden_states[1].shape[1] - 1,
            meta={"model_name": "openai/clip-vit-base-patch32"},
        )
class ClipB32FeatureExtractorOT(BaseFeatureExtractor):
    def __init__(self):
        super(ClipB32FeatureExtractorOT, self).__init__()
        self.model = _load_clip_model("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
        self.normalizer = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                transforms.Lambda(lambda img: torch.clamp(img, 0.0, 255.0) / 255.0),
                transforms.CenterCrop(224),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
                # CLIP imgs mean and std.
            ]
        )

    def forward(self, x):
        x = torch.clamp(x, min=0, max=1)
        inputs = dict(pixel_values=self.normalizer(x))
        inputs["pixel_values"] = inputs["pixel_values"].to(self.device)
        features = self.model.get_image_embedding(inputs["pixel_values"])
        global_feature = features[:,0,:]
        local_feature = features[:,1:,:]
        return global_feature, local_feature






