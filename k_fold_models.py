from transformers import ResNetConfig, ResNetForImageClassification
from transformers import ViTConfig, ViTForImageClassification, ViTModel, ResNetModel
from transformers import PretrainedConfig, PreTrainedModel
import torch.nn as nn
import torch
from transformers.modeling_outputs import SequenceClassifierOutput

def resnet_model(num_labels, image_size, label2id, id2label, pretrained=False, freeze_backbone=True):
    resnet_config = ResNetConfig(
        num_labels=num_labels,
        num_channels=3,
        hidden_sizes=[64, 128, 256, 512],
        depths=[3, 4, 6, 3],
        image_size=image_size,
        layer_type='bottleneck',
        hidden_act="relu",
        label2id=label2id,
        id2label=id2label
    )
    model = ResNetForImageClassification(resnet_config)
    if pretrained:
        model.from_pretrained("microsoft/resnet-50", num_labels=num_labels, ignore_mismatched_sizes=True)
        for param in model.resnet.parameters():
            param.requires_grad = not freeze_backbone #freeze backbone
        for param in model.classifier.parameters():
            param.requires_grad = True
    return model

def vit_model(num_labels, image_size, label2id, id2label, pretrained=False, freeze_backbone = True):
    vit_config = ViTConfig(
        image_size=image_size,
        patch_size=16,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        classifier_dropout=0.1
    )
    model = ViTForImageClassification(vit_config)
    if pretrained:
        model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=num_labels, ignore_mismatched_sizes=True)
        model.config.image_size = 1024
        for param in model.vit.parameters():
            param.requires_grad = not freeze_backbone #freeze backbone
        for param in model.classifier.parameters():
            param.requires_grad = True
    return model


def resnet_vit_model(num_labels, label2id, id2label):
    resvit_config = ResNetViTConfig(
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label
    )
    model = ResNetViTForImageClassification(resvit_config)
    return model

class ResNetViTConfig(PretrainedConfig):
    model_type = "resnet-vit"
    
    def __init__(self, num_labels=4, **kwargs):
        super().__init__(**kwargs)
        self.num_labels=num_labels

class ResNetViTForImageClassification(PreTrainedModel):
    config_class = ResNetViTConfig
    def __init__(self, config, image_size = 1024, **kwargs):
        super().__init__(config)
        self.config = config

        vit_config = ViTConfig(
            image_size=image_size,
            patch_size=16,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
        )
        self.vit = ViTModel(vit_config)

        resnet_config = ResNetConfig(
            num_channels=3,
            hidden_sizes=[64, 128, 256, 512],
            depths=[3, 4, 6, 3],
            image_size=image_size,
            layer_type='bottleneck',
            hidden_act="relu",
        )
        self.resnet = ResNetModel(resnet_config)

        hidden_size_resnet = self.resnet.config.hidden_sizes[-1]
        hidden_size_vit = self.vit.config.hidden_size

        self.classifier = torch.nn.Linear(hidden_size_vit*2, self.config.num_labels)

        # added for features concatenation
        self.resnet_proj = torch.nn.Linear(hidden_size_resnet, 512)
        self.vit_proj = torch.nn.Linear(hidden_size_vit, 512)
        self.classifier = torch.nn.Sequential(
            torch.nn.BatchNorm1d(1024),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(1024, self.config.num_labels)
        )

        # freeze resnet parameters
        '''for param in self.resnet.parameters():
            param.requires_grad = False
        for param in self.vit.parameters():
            param.requires_grad = False'''
    
    def encode_resnet(self, pixel_values):
        output = self.resnet(pixel_values).pooler_output
        output = output.view(output.size(0), -1)
        return output
    
    def encode_vit(self,
        pixel_values,
        head_mask=None,
        labels=None,
        interpolate_pos_encoding=None,
        **kwargs
        ):

        outputs = self.vit(
            pixel_values,
            head_mask=head_mask,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )

        sequence_output = outputs.last_hidden_state
        pooled_output = sequence_output[:, 0]
        pooled_output = pooled_output.view(pooled_output.size(0), -1)
        return pooled_output
    
    def forward(self, pixel_values, labels=None):
        resnet_outputs = self.resnet_proj(self.encode_resnet(pixel_values))
        vit_outputs = self.vit_proj(self.encode_vit(pixel_values))
        # Concatenate the pooled outputs from both models
        combined_features = torch.cat((resnet_outputs, vit_outputs), dim=-1)
        #print("Combined features shape:", combined_features.shape)
        # Pass through the classifier
        logits = self.classifier(combined_features)

        loss = None

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits
        )
