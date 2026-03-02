"""
Get the IMDB dataset, get its GPT-2 embeddings and save them as a dataset to use with AGT.

This script is based on the following notebook:
    https://github.com/gmihaila/ml_things/blob/master/notebooks/pytorch/gpt2_finetune_classification.ipynb

Before running this script, make sure you download the dataset and unzip it into the .data directory.

    `wget -q -nc http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`
    `tar -zxf aclImdb_v1.tar.gz`

"""

# %%

import io
import os
import torch
from tqdm.notebook import tqdm
import torch.utils.data
from ml_things import fix_text
from sklearn.metrics import accuracy_score
from transformers import (
    set_seed,
    GPT2Config,
    GPT2Tokenizer,
    GPT2ForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)

import script_utils

set_seed(123)
torch.manual_seed(123)

epochs = 1
batch_size = 32
max_length = 60
device = torch.device("cuda:1")  # torch.device('cuda' if torch.cuda.is_available() else 'cpu')
labels_ids = {"neg": 0, "pos": 1}
n_labels = len(labels_ids)

_, _, data_dir, _ = script_utils.make_dirs()


# %%
""" Helper classes from ml_things repo."""


class MovieReviewsDataset(torch.utils.data.Dataset):
    r"""PyTorch Dataset class for loading data. This is where the data parsing happens."""

    def __init__(self, path):
        if not os.path.isdir(path):
            raise ValueError("Invalid `path` variable! Needs to be a directory")
        self.texts = []
        self.labels = []
        # Since the labels are defined by folders with data we loop
        # through each label.
        for label in ["pos", "neg"]:
            sentiment_path = os.path.join(path, label)
            # Get all files from path.
            files_names = os.listdir(sentiment_path)
            # Go through each file and read its content.
            for file_name in tqdm(files_names, desc=f"{label} files"):
                file_path = os.path.join(sentiment_path, file_name)
                # Read content.
                content = io.open(file_path, mode="r", encoding="utf-8").read()
                # Fix any unicode issues.
                content = fix_text(content)
                # Save content.
                self.texts.append(content)
                # Save encode labels.
                self.labels.append(label)
        self.n_examples = len(self.labels)
        return

    def __len__(self):
        return self.n_examples

    def __getitem__(self, item):
        return {"text": self.texts[item], "label": self.labels[item]}


class Gpt2ClassificationCollator(object):
    r"""Data Collator used for GPT2 in a classificaiton rask. It uses a given tokenizer and label encoder to convert
    any text and labels to numbers that can go straight into a GPT2 model.

    Arguments:

      use_tokenizer (:obj:`transformers.tokenization_?`):
          Transformer type tokenizer used to process raw text into numbers.

      labels_ids (:obj:`dict`):
          Dictionary to encode any labels names into numbers. Keys map to
          labels names and Values map to number associated to those labels.

      max_sequence_len (:obj:`int`, `optional`)
          Value to indicate the maximum desired sequence to truncate or pad text
          sequences. If no value is passed it will used maximum sequence size
          supported by the tokenizer and model.

    """

    def __init__(self, use_tokenizer, labels_encoder, max_sequence_len=None):

        # Tokenizer to be used inside the class.
        self.use_tokenizer = use_tokenizer
        # Check max sequence length.
        self.max_sequence_len = use_tokenizer.model_max_length if max_sequence_len is None else max_sequence_len
        # Label encoder used inside the class.
        self.labels_encoder = labels_encoder

        return

    def __call__(self, sequences):
        r"""
        This function allowes the class objesct to be used as a function call.
        Sine the PyTorch DataLoader needs a collator function, I can use this
        class as a function.

        Arguments:

          item (:obj:`list`):
              List of texts and labels.

        Returns:
          :obj:`Dict[str, object]`: Dictionary of inputs that feed into the model.
          It holddes the statement `model(**Returned Dictionary)`.
        """

        # Get all texts from sequences list.
        texts = [sequence["text"] for sequence in sequences]
        # Get all labels from sequences list.
        labels = [sequence["label"] for sequence in sequences]
        # Encode all labels using label encoder.
        labels = [self.labels_encoder[label] for label in labels]
        # Call tokenizer on all texts to convert into tensors of numbers with
        # appropriate padding.
        inputs = self.use_tokenizer(
            text=texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_sequence_len
        )
        # Update the inputs with the associated encoded labels as tensor.
        inputs.update({"labels": torch.tensor(labels)})

        return inputs


def train(dataloader, device_):
    r"""Train pytorch model on a single pass through the data loader. It will use the global variable `model` which is
    the transformer model loaded on `_device` that we want to train on.
    """

    # Use global variable for model.
    global model

    # Tracking variables.
    predictions_labels = []
    true_labels = []
    # Total loss for this epoch.
    total_loss = 0

    # Put the model into training mode.
    model.train()
    idx = 0
    # For each batch of training data...
    for batch in tqdm(dataloader, total=len(dataloader)):

        # Add original labels - use later for evaluation.
        true_labels += batch["labels"].numpy().flatten().tolist()

        # move batch to device
        batch = {k: v.type(torch.long).to(device_) for k, v in batch.items()}
        model.zero_grad()
        outputs = model(**batch)
        loss, logits = outputs[:2]
        total_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        logits = logits.detach().cpu().numpy()
        predictions_labels += logits.argmax(axis=-1).flatten().tolist()
        idx += 1
        if idx == 150:
            break
    avg_epoch_loss = total_loss / len(dataloader)
    return true_labels, predictions_labels, avg_epoch_loss


# %%

"""Load the GPT-2 model and tokenizer."""

# Get model's tokenizer.
print("Loading tokenizer...")
tokenizer = GPT2Tokenizer.from_pretrained(pretrained_model_name_or_path="gpt2")
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token
tokenizer.add_special_tokens({"cls_token": "[CLS]"})

# Get model configuration.
print("Loading configuration...")
# used to use GPT2Config()
model_config = GPT2Config()
model_config.resid_pdrop = 0.0
model_config.embd_pdrop = 0.0
model_config.attn_pdrop = 0.0
model_config.summary_first_dropout = 0.0
model = GPT2ForSequenceClassification.from_pretrained(pretrained_model_name_or_path="gpt2", config=model_config)
model.score = torch.nn.Sequential(torch.nn.Linear(768, 100), torch.nn.ReLU(), torch.nn.Linear(100, 2))
print(model)

# resize model embedding to match new tokenizer
model.resize_token_embeddings(len(tokenizer))

# fix model padding token id
model.config.pad_token_id = model.config.eos_token_id

# Load model to defined device.
model = model.to(device)  # type: ignore
print("Model loaded to `%s`" % device)


# %%

""" Load the IMDB dataset and create the dataloaders."""

# Create data collator to encode text and labels into numbers.
gpt2_classificaiton_collator = Gpt2ClassificationCollator(
    use_tokenizer=tokenizer, labels_encoder=labels_ids, max_sequence_len=max_length
)


print("Dealing with Train...")
# Create pytorch dataset.
train_dataset = MovieReviewsDataset(path=f"{data_dir}/aclImdb/train")
print("Created `train_dataset` with %d examples!" % len(train_dataset))

# Move pytorch dataset into dataloader.
train_dataloader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, collate_fn=gpt2_classificaiton_collator
)
print("Created `train_dataloader` with %d batches!" % len(train_dataloader))

print()

print("Dealing with Validation...")
# Create pytorch dataset.
valid_dataset = MovieReviewsDataset(path=f"{data_dir}/aclImdb/test")
print("Created `valid_dataset` with %d examples!" % len(valid_dataset))

# Move pytorch dataset into dataloader.
valid_dataloader = torch.utils.data.DataLoader(
    valid_dataset, batch_size=batch_size, shuffle=False, collate_fn=gpt2_classificaiton_collator
)
print("Created `eval_dataloader` with %d batches!" % len(valid_dataloader))

# %%

""" Train the model as a classifier on the GPT-2 dataset. """
# Note: AdamW is a class from the huggingface library (as opposed to pytorch)
# I believe the 'W' stands for 'Weight Decay fix"
optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)  # default is 5e-5, our notebook had 2e-5  # default is 1e-8.

# Total number of training steps is number of batches * number of epochs.
# `train_dataloader` contains batched data so `len(train_dataloader)` gives
# us the number of batches.
total_steps = len(train_dataloader) * epochs

# Create the learning rate scheduler.
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=0, num_training_steps=total_steps  # Default value in run_glue.py
)

# Loop through each epoch.
print("Epoch")
for epoch in tqdm(range(epochs)):
    print()
    print("Training on batches...")
    # Perform one full pass over the training set.
    train_labels, train_predict, train_loss = train(train_dataloader, device)
    train_acc = accuracy_score(train_labels, train_predict)

    # Print loss and accuracy values to see how training evolves.
    print("  train_loss: %.5f - train_acc: %.5f" % (train_loss, train_acc))
    print()


# %%

""" Get the GPT-2 embeddings for the training datset"""

model.eval()
model = model.to(device)  # type: ignore

embedded_inputs = None
embedded_labels = []

for batch in tqdm(train_dataloader, total=len(train_dataloader)):
    batch = {k: v.type(torch.long).to(device) for k, v in batch.items()}
    with torch.no_grad():
        output = model(**batch, output_hidden_states=True)
        e = output["hidden_states"][-1]
        end_token = e[:, -1, :]

        embedded_labels += batch["labels"].detach().cpu().numpy().flatten().tolist()
        if embedded_inputs is None:
            embedded_inputs = end_token
        else:
            embedded_inputs = torch.cat([embedded_inputs, end_token], dim=0)

print(embedded_inputs.shape, len(embedded_labels))  # type: ignore

# %%

""" Get the GPT-2 embeddings for the test datset."""

embedded_test_inputs = None
embedded_test_labels = []

for batch in tqdm(train_dataloader, total=len(train_dataloader)):
    batch = {k: v.type(torch.long).to(device) for k, v in batch.items()}
    with torch.no_grad():
        output = model(**batch, output_hidden_states=True)

        e = output["hidden_states"][-1]
        end_token = e[:, -1, :]

        embedded_test_labels += batch["labels"].detach().cpu().numpy().flatten().tolist()
        if embedded_test_inputs is None:
            embedded_test_inputs = end_token
        else:
            embedded_test_inputs = torch.cat([embedded_test_inputs, end_token], dim=0)
print(embedded_test_inputs.shape, len(embedded_test_labels))  # type: ignore

# %%
"""Save the embedded datasets."""

# save the embedded dataset
torch.save(embedded_inputs, f"{data_dir}/GPT2_IMDB_X_train")
torch.save(torch.tensor(embedded_labels), f"{data_dir}/GPT2_IMDB_Y_train")
torch.save(embedded_test_inputs, f"{data_dir}/GPT2_IMDB_X_test")
torch.save(torch.tensor(embedded_test_labels), f"{data_dir}/GPT2_IMDB_Y_test")


# %%

"""Test that we can train a classifier on top of the GPT-2 embeddings."""

torch.manual_seed(123)
classifier_model = torch.nn.Sequential(torch.nn.Linear(768, 100), torch.nn.ReLU(), torch.nn.Linear(100, 1)).to(device)
batchsize = 20000
train_dataset = torch.utils.data.TensorDataset(embedded_inputs, torch.tensor(embedded_labels))  # type: ignore
test_dataset = torch.utils.data.TensorDataset(embedded_test_inputs, torch.tensor(embedded_test_labels))  # type: ignore
dl_train = torch.utils.data.DataLoader(train_dataset, batch_size=batchsize)
dl_test = torch.utils.data.DataLoader(test_dataset, batch_size=1000)
optimizer = torch.optim.SGD(classifier_model.parameters(), lr=1e-2)  # type: ignore
criterion = torch.nn.BCEWithLogitsLoss()

# train a classifier on top of the GPT-2 embeddings
for epoch in range(50):
    for x, y in dl_train:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        y_pred = classifier_model(x)
        loss = criterion(y_pred.squeeze(), y.float())
        loss.backward()
        optimizer.step()
    t_point, t_labels = next(iter(dl_test))
    t_point, t_labels = t_point.to(device), t_labels.to(device)
    print("Val accuracy: ", ((classifier_model(t_point).flatten() > 0) == t_labels).float().mean())
