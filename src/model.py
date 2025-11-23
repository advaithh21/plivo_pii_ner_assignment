from transformers import AutoModelForTokenClassification
from labels import LABEL2ID, ID2LABEL

import torch
import torch.nn as nn
# from transformers import DistilBertModel, DistilBertConfig


class PIITokenClassifier(nn.Module):
    """
    DistilBERT-based token classification model.
    Compatible with train.py / predict.py in the starter code.
    """

    def __init__(self, label_list, model_name="distilbert-base-uncased", dropout=0.1):
        super().__init__()

        self.num_labels = len(label_list)
        self.label_list = label_list
        self.label2id = {l: i for i, l in enumerate(label_list)}

        # Load DistilBERT encoder
        self.config = DistilBertConfig.from_pretrained(
            model_name,
            num_labels=self.num_labels,
            id2label={i: l for i, l in enumerate(label_list)},
            label2id={l: i for i, l in enumerate(label_list)},
        )

        self.bert = DistilBertModel.from_pretrained(model_name, config=self.config)

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.dim, self.num_labels)

        # Loss for token classification
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids, attention_mask, labels=None):
        # DistilBERT forward
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Hidden states: [batch, seq_len, hidden_dim]
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)

        # Token logits: [batch, seq_len, num_labels]
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            # Flatten for CE loss
            loss = self.loss_fct(
                logits.view(-1, self.num_labels),
                labels.view(-1)
            )

        return {"loss": loss, "logits": logits}


def create_model(model_name: str):
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return model
